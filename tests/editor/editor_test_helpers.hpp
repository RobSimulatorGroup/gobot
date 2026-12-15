/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include <gobot/core/config/project_setting.hpp>
#include <gobot/core/events/event.hpp>
#include <gobot/core/events/key_event.hpp>
#include <gobot/core/events/mouse_event.hpp>
#include <gobot/core/os/input.hpp>
#include <gobot/core/registration.hpp>
#include <gobot/core/io/python_script.hpp>
#include <gobot/core/io/resource.hpp>
#include <gobot/core/io/resource_format_mesh.hpp>
#include <gobot/core/io/resource_format_scene.hpp>
#include <gobot/core/io/resource_loader.hpp>
#include <gobot/core/io/resource_saver.hpp>
#include <gobot/editor/edited_scene.hpp>
#include <gobot/editor/editor.hpp>
#include <gobot/editor/editor_viewport_renderer.hpp>
#include <gobot/editor/node3d_editor.hpp>
#include <gobot/editor/imgui/inspector_panel.hpp>
#include <gobot/editor/imgui/physics_panel.hpp>
#include <gobot/editor/imgui/python_panel.hpp>
#include <gobot/editor/imgui/resource_panel.hpp>
#include <gobot/editor/imgui/scene_editor_panel.hpp>
#include <gobot/editor/imgui/scene_view_3d_panel.hpp>
#include <gobot/editor/property_inspector/editor_inspector.hpp>
#include <gobot/editor/property_inspector/editor_property_builtin.hpp>
#include <gobot/editor/property_inspector/editor_property_container.hpp>
#include <gobot/editor/property_inspector/editor_property_math.hpp>
#include <gobot/editor/property_inspector/editor_property_resource.hpp>
#include <gobot/editor/property_inspector/variant_data_model.hpp>
#include <gobot/main/engine_context.hpp>
#include <gobot/rendering/render_server.hpp>
#include <gobot/simulation/simulation_server.hpp>
#include <gobot/scene/camera_3d.hpp>
#include <gobot/scene/joint_3d.hpp>
#include <gobot/scene/light_3d.hpp>
#include <gobot/scene/link_3d.hpp>
#include <gobot/scene/mesh_instance_3d.hpp>
#include <gobot/scene/node_3d.hpp>
#include <gobot/scene/robot_3d.hpp>
#include <gobot/scene/sensor_3d.hpp>
#include <gobot/scene/terrain_3d.hpp>
#include <gobot/scene/resources/array_mesh.hpp>
#include <gobot/scene/resources/box_shape_3d.hpp>
#include <gobot/scene/resources/joint_actuator_config.hpp>
#include <gobot/scene/resources/material.hpp>
#include <gobot/scene/resources/packed_scene.hpp>
#include <gobot/scene/resources/physics_material_3d.hpp>
#include <gobot/scene/resources/primitive_mesh.hpp>
#include <gobot/scene/resources/sphere_shape_3d.hpp>
#include <gobot/scene/resources/texture.hpp>
#include <gobot/scene/scene_command.hpp>
#include <gobot/scene/scene_tree.hpp>
#include <gobot/scene/window.hpp>
#include "imgui.h"
#include "imgui_extension/icon_fonts/icons_material_design_icons.h"

namespace gobot::test_editor {

inline bool ContainsName(const std::vector<std::string>& names, const std::string& target) {
    return std::find(names.begin(), names.end(), target) != names.end();
}

inline gobot::EditorBuiltInProperty* FindInspectorPropertyEditor(gobot::Node* node,
                                                                 const std::string& property_name) {
    if (node == nullptr) {
        return nullptr;
    }
    if (auto* prop = dynamic_cast<gobot::EditorBuiltInProperty*>(node);
        prop != nullptr && prop->GetPropertyName() == property_name) {
        return prop;
    }
    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (auto* found = FindInspectorPropertyEditor(node->GetChild(static_cast<int>(i)), property_name)) {
            return found;
        }
    }
    return nullptr;
}

} // namespace gobot::test_editor

namespace gobot {

class SharingScanContainerProbeNode : public Node3D {
    GOBCLASS(SharingScanContainerProbeNode, Node3D)
public:
    static inline int non_resource_getter_calls = 0;
    static inline int resource_container_getter_calls = 0;

    void SetHeavyPatches(const std::vector<TerrainMeshPatch>& patches) { heavy_patches_ = patches; }
    [[nodiscard]] const std::vector<TerrainMeshPatch>& GetHeavyPatches() const {
        ++non_resource_getter_calls;
        return heavy_patches_;
    }

    void SetMaterialList(const std::vector<Ref<Material>>& materials) { material_list_ = materials; }
    [[nodiscard]] const std::vector<Ref<Material>>& GetMaterialList() const {
        ++resource_container_getter_calls;
        return material_list_;
    }

private:
    std::vector<TerrainMeshPatch> heavy_patches_;
    std::vector<Ref<Material>> material_list_;
};

class P14BContainerTestNode : public Node3D {
    GOBCLASS(P14BContainerTestNode, Node3D)
public:
    P14BContainerTestNode() = default;

    void SetFixedWeights(const std::array<double, 3>& weights) { fixed_weights_ = weights; }
    const std::array<double, 3>& GetFixedWeights() const { return fixed_weights_; }

    void SetMaterialSlots(const std::vector<Ref<Material>>& slots) { material_slots_ = slots; }
    const std::vector<Ref<Material>>& GetMaterialSlots() const { return material_slots_; }

    void SetNamedGains(const std::map<std::string, double>& gains) { named_gains_ = gains; }
    const std::map<std::string, double>& GetNamedGains() const {
        ++named_gains_getter_calls_;
        return named_gains_;
    }
    void ResetNamedGainsGetterCalls() const { named_gains_getter_calls_ = 0; }
    [[nodiscard]] int GetNamedGainsGetterCalls() const { return named_gains_getter_calls_; }

    void SetUnorderedCounts(const std::unordered_map<std::string, int>& counts) { unordered_counts_ = counts; }
    const std::unordered_map<std::string, int>& GetUnorderedCounts() const { return unordered_counts_; }

    void SetTagSet(const std::set<std::string>& tags) { tag_set_ = tags; }
    const std::set<std::string>& GetTagSet() const { return tag_set_; }

    void SetBulkIndices(const std::vector<std::uint32_t>& indices) { bulk_indices_ = indices; }
    const std::vector<std::uint32_t>& GetBulkIndices() const {
        ++bulk_indices_getter_calls_;
        return bulk_indices_;
    }
    void ResetBulkIndicesGetterCalls() const { bulk_indices_getter_calls_ = 0; }
    [[nodiscard]] int GetBulkIndicesGetterCalls() const { return bulk_indices_getter_calls_; }

    void SetNamedOffsets(const std::map<std::string, Vector3>& offsets) { named_offsets_ = offsets; }
    const std::map<std::string, Vector3>& GetNamedOffsets() const { return named_offsets_; }

    void SetVecItems(const std::vector<Vector3>& items) { vec_items_ = items; }
    const std::vector<Vector3>& GetVecItems() const { return vec_items_; }

    void SetLockEdits(bool locked) { lock_edits_ = locked; }
    [[nodiscard]] bool GetLockEdits() const { return lock_edits_; }

    bool CanEditProperty(const std::string& property_name,
                         std::string* out_reason = nullptr) const override {
        if (lock_edits_) {
            if (out_reason != nullptr) {
                *out_reason = "Locked by test read-only guard.";
            }
            return false;
        }
        return Node3D::CanEditProperty(property_name, out_reason);
    }

private:
    std::array<double, 3> fixed_weights_{1.0, 2.0, 3.0};
    std::vector<Ref<Material>> material_slots_;
    std::map<std::string, double> named_gains_{{"alpha", 1.5}, {"beta", 2.5}};
    mutable int named_gains_getter_calls_{0};
    std::unordered_map<std::string, int> unordered_counts_{{"zeta", 3}, {"alpha", 1}, {"mid", 2}};
    std::set<std::string> tag_set_{"arm", "left"};
    std::vector<std::uint32_t> bulk_indices_;
    mutable int bulk_indices_getter_calls_{0};
    std::map<std::string, Vector3> named_offsets_{{"p0", Vector3(1.0, 2.0, 3.0)}};
    std::vector<Vector3> vec_items_{Vector3(1.0, 2.0, 3.0)};
    bool lock_edits_{false};
};

class P14CSilentRejectCoupledNode : public Node3D {
    GOBCLASS(P14CSilentRejectCoupledNode, Node3D)
public:
    P14CSilentRejectCoupledNode() = default;

    void SetOuterValue(RealType value) {
        if (reject_below_twenty_ && value < static_cast<RealType>(20.0)) {
            return;
        }
        outer_value_ = value;
        inner_value_ = std::min(inner_value_, outer_value_);
    }
    RealType GetOuterValue() const { return outer_value_; }

    void SetInnerValue(RealType value) {
        inner_value_ = std::min(value, outer_value_);
    }
    RealType GetInnerValue() const { return inner_value_; }

    void SetRejectBelowTwenty(bool reject) { reject_below_twenty_ = reject; }
    bool GetRejectBelowTwenty() const { return reject_below_twenty_; }

private:
    RealType outer_value_{static_cast<RealType>(40.0)};
    RealType inner_value_{static_cast<RealType>(25.0)};
    bool reject_below_twenty_{false};
};

class P14SilentRejectSpotLight3D : public SpotLight3D {
    GOBCLASS(P14SilentRejectSpotLight3D, SpotLight3D)
public:
    P14SilentRejectSpotLight3D() = default;

    RealType GetOuterAngleChecked() const {
        return SpotLight3D::GetOuterAngle();
    }

    void SetOuterAngleChecked(RealType angle) {
        if (reject_all_writes_ || (reject_below_twenty_ && angle < static_cast<RealType>(20.0))) {
            return;
        }
        SpotLight3D::SetOuterAngle(angle);
    }

    void SetRejectBelowTwenty(bool reject) { reject_below_twenty_ = reject; }
    [[nodiscard]] bool GetRejectBelowTwenty() const { return reject_below_twenty_; }

    void SetRejectAllWrites(bool reject) { reject_all_writes_ = reject; }
    [[nodiscard]] bool GetRejectAllWrites() const { return reject_all_writes_; }

    void SetAllowCanEditChecks(int count) { remaining_can_edit_allows_ = count; }

    bool CanEditProperty(const std::string& property_name,
                         std::string* out_reason = nullptr) const override {
        if (remaining_can_edit_allows_ >= 0) {
            if (remaining_can_edit_allows_ == 0) {
                if (out_reason != nullptr) {
                    *out_reason = "Blocked by test edit lock.";
                }
                return false;
            }
            --remaining_can_edit_allows_;
        }
        return SpotLight3D::CanEditProperty(property_name, out_reason);
    }

private:
    bool reject_below_twenty_{false};
    bool reject_all_writes_{false};
    mutable int remaining_can_edit_allows_{-1};
};

class P14R5AssocEdgeTestNode : public Node3D {
    GOBCLASS(P14R5AssocEdgeTestNode, Node3D)
public:
    P14R5AssocEdgeTestNode() = default;

    void SetMultiValues(const std::multimap<int, int>& values) { multi_values_ = values; }
    const std::multimap<int, int>& GetMultiValues() const { return multi_values_; }

    void SetUnorderedMultiValues(const std::unordered_multimap<int, int>& values) {
        unordered_multi_values_ = values;
    }
    const std::unordered_multimap<int, int>& GetUnorderedMultiValues() const {
        return unordered_multi_values_;
    }

    void SetMultiTags(const std::multiset<int>& tags) { multi_tags_ = tags; }
    const std::multiset<int>& GetMultiTags() const { return multi_tags_; }

    void SetU64Keys(const std::map<std::uint64_t, int>& keys) { u64_keys_ = keys; }
    const std::map<std::uint64_t, int>& GetU64Keys() const { return u64_keys_; }

    void SetI64Keys(const std::map<std::int64_t, int>& keys) { i64_keys_ = keys; }
    const std::map<std::int64_t, int>& GetI64Keys() const { return i64_keys_; }

    void SetU8Keys(const std::map<std::uint8_t, int>& keys) { u8_keys_ = keys; }
    const std::map<std::uint8_t, int>& GetU8Keys() const { return u8_keys_; }

    void SetI8Keys(const std::map<std::int8_t, int>& keys) { i8_keys_ = keys; }
    const std::map<std::int8_t, int>& GetI8Keys() const { return i8_keys_; }

private:
    std::multimap<int, int> multi_values_;
    std::unordered_multimap<int, int> unordered_multi_values_;
    std::multiset<int> multi_tags_;
    std::map<std::uint64_t, int> u64_keys_;
    std::map<std::int64_t, int> i64_keys_;
    std::map<std::uint8_t, int> u8_keys_;
    std::map<std::int8_t, int> i8_keys_;
};

} // namespace gobot
