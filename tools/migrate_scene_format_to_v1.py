#!/usr/bin/env python3
"""Offline migration tool for Gobot .jscn / .jres documents (v3/v4/v5 -> v1).

This standalone tool preserves the exact pre-v1 development migration semantics
(v3 -> v4 -> v5) and converts scene/resource documents to the canonical v1
format accepted by Gobot's scene/resource loader.

Typical usage:
    python3 tools/migrate_scene_format_to_v1.py path/to/scene.jscn
    python3 tools/migrate_scene_format_to_v1.py --dry-run examples/
    python3 tools/migrate_scene_format_to_v1.py --check path/to/project/
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

TARGET_SCENE_DOCUMENT_VERSION = 1
SUPPORTED_LEGACY_VERSIONS = (3, 4, 5)
SCENE_EXTENSIONS = {".jscn", ".jres"}

# Properties marked PropertyInfo::SetInstanceOverridable(false) in C++.
_NON_OVERRIDABLE_PROPERTIES_BY_TYPE: dict[str, frozenset[str]] = {
    "Joint3D": frozenset({"motion_reference_position"}),
    "MeshInstance3D": frozenset({"mesh_material"}),
}
_INVALID_NODE_NAME_CHARS = frozenset({".", ":", "/", "\\", " "})
_STRIPPED_NODE_NAME_CHARS = frozenset({".", ":", "/", "\\", " ", "@"})


class MigrationError(ValueError):
    """Raised when a document is invalid or cannot be migrated safely."""


@dataclass
class DocumentMigrationStats:
    source_version: int
    kind: str
    migrated: bool = False
    instance_roots_converted: int = 0
    instance_properties_moved: int = 0
    instance_properties_skipped: int = 0
    motion_references_backfilled: int = 0
    direct_instance_children_migrated: int = 0
    legacy_names_synthesized: int = 0

    @property
    def has_structural_changes(self) -> bool:
        return (
            self.instance_roots_converted > 0
            or self.motion_references_backfilled > 0
            or self.direct_instance_children_migrated > 0
        )


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _get_node_type_name(node: dict[str, Any]) -> str:
    node_type = node.get("type")
    if isinstance(node_type, str):
        return node_type
    legacy_type = node.get("__TYPE__")
    if isinstance(legacy_type, str):
        return legacy_type
    return ""


def _get_parent_index(node: dict[str, Any]) -> int:
    if "parent" in node:
        raw = node["parent"]
    elif "__PARENT__" in node:
        raw = node["__PARENT__"]
    else:
        return -1
    return raw if _is_strict_int(raw) else -1


def _is_property_instance_overridable(node_type_name: str, property_name: str) -> bool:
    if not property_name or property_name == "name":
        return False
    if not node_type_name:
        return True
    blocked = _NON_OVERRIDABLE_PROPERTIES_BY_TYPE.get(node_type_name)
    if blocked is not None and property_name in blocked:
        return False
    return True


def _normalize_legacy_name(raw: str) -> str:
    if not raw:
        return ""
    if not any(ch in _INVALID_NODE_NAME_CHARS for ch in raw):
        return raw
    return "".join(ch for ch in raw if ch not in _STRIPPED_NODE_NAME_CHARS)


def _strip_type_chars(raw: str) -> str:
    return "".join(ch for ch in raw if ch not in _STRIPPED_NODE_NAME_CHARS)


def _migrate_v3_to_v4(
    document: dict[str, Any],
    kind: str,
    source_path: str,
    stats: DocumentMigrationStats,
) -> None:
    if kind == "RESOURCE":
        return
    if "__NODES__" not in document:
        return
    nodes = document["__NODES__"]
    if not isinstance(nodes, list):
        raise MigrationError(f"__NODES__ must be an array in '{source_path}'.")

    for node in nodes:
        if not isinstance(node, dict) or "instance" not in node:
            continue
        if "properties" not in node:
            continue
        props = node["properties"]
        if not isinstance(props, dict):
            raise MigrationError(
                f"Scene instance node properties must be an object in '{source_path}'."
            )

        node_type_name = _get_node_type_name(node)

        overrides: dict[str, Any] = {}
        if "overrides" in node:
            existing_overrides = node["overrides"]
            if not isinstance(existing_overrides, dict):
                raise MigrationError(
                    f"Scene instance node overrides must be an object in '{source_path}'."
                )
            overrides = dict(existing_overrides)

        root_overrides: dict[str, Any] = {}
        if "." in overrides:
            existing_root = overrides["."]
            if not isinstance(existing_root, dict):
                raise MigrationError(
                    f"Scene instance root overrides entry '.' must be an object in '{source_path}'."
                )
            root_overrides = dict(existing_root)

        for prop_name, prop_value in props.items():
            if not _is_property_instance_overridable(node_type_name, prop_name):
                stats.instance_properties_skipped += 1
                continue
            if prop_name not in root_overrides:
                root_overrides[prop_name] = prop_value
                stats.instance_properties_moved += 1

        del node["properties"]
        stats.instance_roots_converted += 1
        if root_overrides:
            overrides["."] = root_overrides
        if overrides:
            node["overrides"] = overrides

    node_count = len(nodes)

    def has_motion_robot_ancestor(idx: int) -> bool:
        current = _get_parent_index(nodes[idx])
        hops = 0
        while 0 <= current < node_count and hops < node_count:
            ancestor = nodes[current]
            if (
                isinstance(ancestor, dict)
                and "instance" not in ancestor
                and _get_node_type_name(ancestor) == "Robot3D"
            ):
                ancestor_props = ancestor.get("properties")
                if isinstance(ancestor_props, dict):
                    mode = ancestor_props.get("mode")
                    if isinstance(mode, str) and mode == "Motion":
                        return True
                return False
            current = _get_parent_index(ancestor) if isinstance(ancestor, dict) else -1
            hops += 1
        return False

    for idx, node in enumerate(nodes):
        if (
            not isinstance(node, dict)
            or "instance" in node
            or _get_node_type_name(node) != "Joint3D"
        ):
            continue
        props = node.get("properties")
        if not isinstance(props, dict):
            continue
        if (
            "joint_position" in props
            and "motion_reference_position" not in props
            and has_motion_robot_ancestor(idx)
        ):
            props["motion_reference_position"] = copy.deepcopy(props["joint_position"])
            stats.motion_references_backfilled += 1


def _migrate_v4_to_v5(
    document: dict[str, Any],
    kind: str,
    source_path: str,
    stats: DocumentMigrationStats,
) -> None:
    if kind == "RESOURCE":
        return
    if "__NODES__" not in document:
        return
    nodes = document["__NODES__"]
    if not isinstance(nodes, list):
        raise MigrationError(f"__NODES__ must be an array in '{source_path}'.")

    node_count = len(nodes)
    is_instance_node = [False] * node_count
    for idx, node in enumerate(nodes):
        if not isinstance(node, dict):
            continue
        if "parent_subpath" in node:
            raise MigrationError(
                f"Scene v4 document must not contain 'parent_subpath' in '{source_path}'."
            )
        if "instance" in node:
            is_instance_node[idx] = True

    claimed_legacy_names_by_parent: dict[int, set[str]] = {}
    for idx, node in enumerate(nodes):
        if not isinstance(node, dict):
            continue
        if "parent" in node:
            parent_raw = node["parent"]
        elif "__PARENT__" in node:
            parent_raw = node["__PARENT__"]
        else:
            continue
        if not _is_strict_int(parent_raw):
            continue
        parent_idx = parent_raw
        if 0 <= parent_idx < node_count and is_instance_node[parent_idx]:
            node["parent_subpath"] = "."
            stats.direct_instance_children_migrated += 1

            normalized_name = ""
            if "name" in node:
                raw_name = node["name"]
                if not isinstance(raw_name, str):
                    raise MigrationError(
                        f"Scene node at index {idx} has non-string 'name' in '{source_path}'."
                    )
                normalized_name = _normalize_legacy_name(raw_name)

            claimed = claimed_legacy_names_by_parent.setdefault(parent_idx, set())
            if not normalized_name or normalized_name in claimed:
                base_part = normalized_name
                if not base_part:
                    base_part = _strip_type_chars(_get_node_type_name(node))
                    if not base_part:
                        base_part = "Node"
                candidate = f"@{base_part}@legacy_{idx}"
                suffix = 1
                while candidate in claimed:
                    candidate = f"@{base_part}@legacy_{idx}_{suffix}"
                    suffix += 1
                node["name"] = candidate
                claimed.add(candidate)
                stats.legacy_names_synthesized += 1
            else:
                claimed.add(normalized_name)


def migrate_document_to_v1(
    document: Any,
    source_path: str = "<memory>",
) -> tuple[dict[str, Any], DocumentMigrationStats]:
    """Migrate a parsed .jscn / .jres JSON object to canonical format v1.

    Returns a deep-copied migrated document alongside migration statistics.
    Already-v1 documents are validated at header level and returned unchanged
    (stats.migrated == False).
    """
    if not isinstance(document, dict):
        raise MigrationError(f"Scene/resource root JSON must be an object in '{source_path}'.")

    if "__VERSION__" not in document or not _is_strict_int(document["__VERSION__"]):
        raise MigrationError(
            f"The json in '{source_path}' must contain integer __VERSION__."
        )
    source_version: int = document["__VERSION__"]

    meta_type = document.get("__META_TYPE__")
    if not isinstance(meta_type, str) or meta_type not in ("SCENE", "RESOURCE"):
        raise MigrationError(
            f"The json in '{source_path}' must contain __META_TYPE__ 'SCENE' or 'RESOURCE'."
        )

    if source_version == TARGET_SCENE_DOCUMENT_VERSION:
        return copy.deepcopy(document), DocumentMigrationStats(
            source_version=source_version,
            kind=meta_type,
            migrated=False,
        )

    if source_version not in SUPPORTED_LEGACY_VERSIONS:
        raise MigrationError(
            f"Unsupported __VERSION__ {source_version} in '{source_path}'; "
            f"offline migrator supports legacy versions {SUPPORTED_LEGACY_VERSIONS} "
            f"and target version {TARGET_SCENE_DOCUMENT_VERSION}."
        )

    migrated_doc = copy.deepcopy(document)
    stats = DocumentMigrationStats(
        source_version=source_version,
        kind=meta_type,
        migrated=True,
    )

    if source_version <= 3:
        _migrate_v3_to_v4(migrated_doc, meta_type, source_path, stats)
    if source_version <= 4:
        _migrate_v4_to_v5(migrated_doc, meta_type, source_path, stats)

    migrated_doc["__VERSION__"] = TARGET_SCENE_DOCUMENT_VERSION
    return migrated_doc, stats


def _detect_format_style(raw_text: str) -> tuple[int | None, bool]:
    """Detect (indent, trailing_newline) from existing JSON source text."""
    trailing_newline = raw_text.endswith("\n")
    lines = raw_text.splitlines()
    if len(lines) <= 2:
        return None, trailing_newline
    for line in lines[1:]:
        stripped = line.lstrip(" ")
        if stripped and len(line) > len(stripped):
            return len(line) - len(stripped), trailing_newline
    return 4, trailing_newline


def _find_json_spans(raw_text: str) -> tuple[dict[str, tuple[int, int]], list[tuple[int, int]] | None] | None:
    """Locate value spans for root keys and element spans for root '__NODES__' array."""
    n = len(raw_text)

    def skip_ws(pos: int) -> int:
        while pos < n and raw_text[pos] in " \t\r\n":
            pos += 1
        return pos

    def skip_string(pos: int) -> int:
        assert raw_text[pos] == '"'
        pos += 1
        while pos < n:
            ch = raw_text[pos]
            if ch == "\\":
                pos += 2
                continue
            if ch == '"':
                return pos + 1
            pos += 1
        return n

    def skip_value(pos: int) -> int:
        pos = skip_ws(pos)
        if pos >= n:
            return n
        ch = raw_text[pos]
        if ch == '"':
            return skip_string(pos)
        if ch in "{[":
            depth = 1
            pos += 1
            while pos < n and depth > 0:
                c = raw_text[pos]
                if c == '"':
                    pos = skip_string(pos)
                    continue
                if c in "{[":
                    depth += 1
                elif c in "}]":
                    depth -= 1
                pos += 1
            return pos
        while pos < n and raw_text[pos] not in ",}] \t\r\n":
            pos += 1
        return pos

    def parse_array_element_spans(arr_start: int, arr_end: int) -> list[tuple[int, int]] | None:
        pos = skip_ws(arr_start)
        if pos >= arr_end or raw_text[pos] != "[":
            return None
        pos += 1
        spans: list[tuple[int, int]] = []
        while pos < arr_end:
            pos = skip_ws(pos)
            if pos >= arr_end or raw_text[pos] == "]":
                break
            elem_start = pos
            elem_end = skip_value(pos)
            spans.append((elem_start, elem_end))
            pos = skip_ws(elem_end)
            if pos < arr_end and raw_text[pos] == ",":
                pos += 1
            elif pos < arr_end and raw_text[pos] == "]":
                break
            else:
                return None
        return spans

    i = skip_ws(0)
    if i >= n or raw_text[i] != "{":
        return None
    i += 1

    root_spans: dict[str, tuple[int, int]] = {}
    node_spans: list[tuple[int, int]] | None = None
    while i < n:
        i = skip_ws(i)
        if i >= n or raw_text[i] == "}":
            break
        if raw_text[i] != '"':
            return None
        key_start = i
        key_end = skip_string(i)
        key = json.loads(raw_text[key_start:key_end])
        i = skip_ws(key_end)
        if i >= n or raw_text[i] != ":":
            return None
        i = skip_ws(i + 1)
        val_start = i
        val_end = skip_value(i)
        if key in root_spans:
            return None
        root_spans[key] = (val_start, val_end)
        if key == "__NODES__":
            node_spans = parse_array_element_spans(val_start, val_end)
        i = skip_ws(val_end)
        if i < n and raw_text[i] == ",":
            i += 1
        elif i < n and raw_text[i] == "}":
            break
        else:
            return None

    return root_spans, node_spans


def _format_node_preserving_style(
    orig_node_text: str,
    node_obj: dict[str, Any],
    base_indent: str,
    indent_step: int,
) -> str:
    if "\n" not in orig_node_text:
        return json.dumps(node_obj, ensure_ascii=False, separators=(", ", ": "))
    rendered = json.dumps(node_obj, ensure_ascii=False, indent=indent_step)
    lines = rendered.splitlines()
    if len(lines) <= 1:
        return rendered
    return lines[0] + "\n" + "\n".join(base_indent + line for line in lines[1:])


def _patch_document_in_place(
    raw_text: str,
    original_doc: dict[str, Any],
    migrated_doc: dict[str, Any],
    stats: DocumentMigrationStats,
) -> str | None:
    """Apply minimal span-level patches to __VERSION__ and modified __NODES__ entries."""
    located = _find_json_spans(raw_text)
    if located is None:
        return None
    root_spans, node_spans = located
    if "__VERSION__" not in root_spans:
        return None
    ver_start, ver_end = root_spans["__VERSION__"]
    if raw_text[ver_start:ver_end] != str(stats.source_version):
        return None

    replacements: list[tuple[int, int, str]] = [
        (ver_start, ver_end, str(TARGET_SCENE_DOCUMENT_VERSION))
    ]

    if stats.has_structural_changes:
        orig_nodes = original_doc.get("__NODES__")
        migrated_nodes = migrated_doc.get("__NODES__")
        if (
            not isinstance(orig_nodes, list)
            or not isinstance(migrated_nodes, list)
            or node_spans is None
            or len(orig_nodes) != len(migrated_nodes)
            or len(node_spans) != len(migrated_nodes)
        ):
            return None

        detected_indent, _ = _detect_format_style(raw_text)
        indent_step = detected_indent if detected_indent is not None else 2
        for orig_node, new_node, (n_start, n_end) in zip(orig_nodes, migrated_nodes, node_spans):
            if orig_node == new_node:
                continue
            line_start = raw_text.rfind("\n", 0, n_start) + 1
            prefix = raw_text[line_start:n_start]
            base_indent = prefix if prefix.strip() == "" else ""
            formatted = _format_node_preserving_style(
                raw_text[n_start:n_end],
                new_node,
                base_indent=base_indent,
                indent_step=indent_step,
            )
            replacements.append((n_start, n_end, formatted))

    replacements.sort(key=lambda item: item[0], reverse=True)
    patched = raw_text
    for start, end, text in replacements:
        patched = patched[:start] + text + patched[end:]
    return patched


def serialize_migrated_document(
    raw_text: str,
    original_doc: dict[str, Any],
    migrated_doc: dict[str, Any],
    stats: DocumentMigrationStats,
    indent_mode: str = "preserve",
) -> str:
    """Serialize a migrated document with minimal diff when preserving existing layout."""
    if indent_mode == "preserve":
        patched = _patch_document_in_place(raw_text, original_doc, migrated_doc, stats)
        if patched is not None and json.loads(patched) == migrated_doc:
            return patched

    detected_indent, trailing_newline = _detect_format_style(raw_text)
    if indent_mode == "compact":
        indent: int | None = None
    elif indent_mode == "2":
        indent = 2
    elif indent_mode == "4":
        indent = 4
    else:
        indent = detected_indent

    if indent is None:
        rendered = json.dumps(migrated_doc, ensure_ascii=False, separators=(",", ":"))
    else:
        rendered = json.dumps(migrated_doc, ensure_ascii=False, indent=indent)

    if trailing_newline:
        rendered += "\n"
    return rendered


def _atomic_write_text(path: Path, text: str) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def collect_target_files(paths: list[str]) -> list[Path]:
    collected: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"Path does not exist: {raw}")
        if path.is_file():
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                collected.append(path)
        elif path.is_dir():
            for candidate in sorted(path.rglob("*")):
                if candidate.is_file() and candidate.suffix.lower() in SCENE_EXTENSIONS:
                    resolved = candidate.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        collected.append(candidate)
        else:
            raise MigrationError(f"Unsupported path type: {raw}")
    return collected


def migrate_file(
    path: Path,
    *,
    dry_run: bool = False,
    indent_mode: str = "preserve",
) -> DocumentMigrationStats:
    raw_text = path.read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise MigrationError(f"Failed to parse JSON in '{path}': {exc}") from exc

    migrated_doc, stats = migrate_document_to_v1(parsed, source_path=str(path))
    if not stats.migrated:
        return stats

    rendered = serialize_migrated_document(
        raw_text, parsed, migrated_doc, stats, indent_mode=indent_mode
    )
    # Self-check round-trip equivalence before touching disk.
    reparsed = json.loads(rendered)
    if reparsed != migrated_doc:
        raise MigrationError(
            f"Internal serialization mismatch while migrating '{path}'."
        )

    if not dry_run:
        _atomic_write_text(path, rendered)
    return stats


def _format_stats_detail(stats: DocumentMigrationStats) -> str:
    parts = [f"v{stats.source_version} -> v{TARGET_SCENE_DOCUMENT_VERSION} ({stats.kind})"]
    if stats.instance_roots_converted:
        parts.append(
            f"instance_roots={stats.instance_roots_converted} "
            f"(moved={stats.instance_properties_moved}, skipped={stats.instance_properties_skipped})"
        )
    if stats.motion_references_backfilled:
        parts.append(f"motion_ref_backfilled={stats.motion_references_backfilled}")
    if stats.direct_instance_children_migrated:
        parts.append(
            f"direct_children={stats.direct_instance_children_migrated} "
            f"(renamed={stats.legacy_names_synthesized})"
        )
    return ", ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Migrate legacy Gobot .jscn / .jres documents (v3/v4/v5) to format v1."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Scene/resource files or directories (directories are scanned recursively for .jscn/.jres).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report planned migrations without modifying files.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if any file requires migration or fails validation (implies --dry-run).",
    )
    parser.add_argument(
        "--indent",
        choices=("preserve", "2", "4", "compact"),
        default="preserve",
        help="Output indentation mode for structurally modified files (default: preserve).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-file details including already-v1 skipped files.",
    )
    args = parser.parse_args(argv)

    dry_run = args.dry_run or args.check
    try:
        files = collect_target_files(args.paths)
    except (FileNotFoundError, MigrationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if not files:
        print("No .jscn or .jres files found.")
        return 0

    migrated_count = 0
    already_v1_count = 0
    error_count = 0

    for path in files:
        try:
            stats = migrate_file(path, dry_run=dry_run, indent_mode=args.indent)
        except (OSError, MigrationError) as exc:
            error_count += 1
            print(f"ERROR   {path}: {exc}", file=sys.stderr)
            continue

        if stats.migrated:
            migrated_count += 1
            tag = "WOULD  " if dry_run else "MIGRATE"
            print(f"{tag} {path}: {_format_stats_detail(stats)}")
        else:
            already_v1_count += 1
            if args.verbose:
                print(f"OK(v1)  {path}")

    print(
        f"Summary: total={len(files)}, migrated={migrated_count}, "
        f"already_v1={already_v1_count}, errors={error_count}"
    )

    if error_count > 0:
        return 1
    if args.check and migrated_count > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
