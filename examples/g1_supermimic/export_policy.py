"""Strip a full Gobot SuperMimic training checkpoint down to an inference-only policy."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch

FORMAT = "gobot_supermimic_official_v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_policy(source: Path, output: Path, *, force: bool = False) -> dict:
    """Write a policy-only SuperMimic checkpoint with exact actor tensor parity."""
    source = Path(source).resolve()
    output = Path(output).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists() and not force:
        raise FileExistsError(f"{output} already exists; pass --force to overwrite")

    source_sha256 = _sha256_file(source)
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != FORMAT:
        raise ValueError(f"Unsupported SuperMimic checkpoint format: {checkpoint.get('format')!r}")
    if "actor" not in checkpoint or "config" not in checkpoint or "identity" not in checkpoint:
        raise ValueError("SuperMimic checkpoint is missing required actor/config/identity fields")

    actor = {}
    for name, tensor in checkpoint["actor"].items():
        clean = tensor.detach().cpu().contiguous()
        if clean.is_floating_point() and not torch.isfinite(clean).all():
            raise ValueError(f"Non-finite actor tensor in checkpoint: {name}")
        actor[name] = clean

    stripped = {
        "format": checkpoint["format"],
        "policy_only": True,
        "source_checkpoint_sha256": source_sha256,
        "config": checkpoint["config"],
        "identity": checkpoint["identity"],
        "counters": checkpoint.get("counters", {}),
        "actor": actor,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".policy-export-", suffix=".pt", dir=output.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(stripped, tmp_path)
        reloaded = torch.load(tmp_path, map_location="cpu", weights_only=True)
        if reloaded.get("format") != FORMAT or reloaded.get("policy_only") is not True:
            raise RuntimeError("Reloaded policy checkpoint failed metadata verification")
        if "signature" in reloaded:
            raise RuntimeError("Policy-only export must not contain training resume signature")
        if set(reloaded["actor"].keys()) != set(actor.keys()):
            raise RuntimeError("Reloaded actor state dict keys differ from source")
        for name, expected in actor.items():
            if not torch.equal(reloaded["actor"][name], expected):
                raise RuntimeError(f"Reloaded actor tensor mismatch: {name}")
        tmp_path.replace(output)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return {
        "source": str(source),
        "source_bytes": source.stat().st_size,
        "source_checkpoint_sha256": source_sha256,
        "output": str(output),
        "output_bytes": output.stat().st_size,
        "policy_sha256": _sha256_file(output),
        "actor_tensors": len(actor),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Full SuperMimic training checkpoint (latest.pt).")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Destination policy-only .pt path.")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing output file.")
    args = parser.parse_args(argv)
    summary = export_policy(args.checkpoint, args.output, force=args.force)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
