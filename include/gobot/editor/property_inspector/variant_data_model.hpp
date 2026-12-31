/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-31
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "gobot/core/types.hpp"
#include "gobot/core/object.hpp"
#include "gobot/log.hpp"
#include "gobot/editor/property_inspector/variant_cache.hpp"

namespace gobot {

enum class DataModelType {
    Property,
    SequenceContainer,
    AssociativeContainer,
    Function
};

enum class PropertyTargetApplyDecision {
    Write,
    Skip,
    Abort
};


class VariantDataModel {
public:
    explicit VariantDataModel(VariantCache& variant_cache)
            : variant_cache_(variant_cache)
    {
    }

    virtual ~VariantDataModel() {}

    [[nodiscard]] virtual DataModelType GetDataModelType() const = 0;

    [[nodiscard]] virtual const Type& GetValueType() const = 0;

    [[nodiscard]] const Type& GetHolderType() const { return variant_cache_.type; }

    FORCE_INLINE VariantCache& GetVariantCache() { return variant_cache_; }
    FORCE_INLINE const VariantCache& GetVariantCache() const { return variant_cache_; }

protected:

    VariantCache& variant_cache_;
};

enum class PropertyProvenance {
    ClassDefault,
    ModifiedFromDefault,
    InheritedValue,
    AuthoredOverride,
    RejectedOverride
};

struct PropertyDisplayUnit {
    std::string unit;
    bool radians_as_degrees{false};
    bool has_conflict{false};
    std::string conflict_reason;

    bool operator==(const PropertyDisplayUnit&) const = default;
};

struct PropertyProvenanceInfo {
    PropertyProvenance provenance{PropertyProvenance::ClassDefault};
    bool is_scene_instance_property{false};
    bool is_runtime_node{false};
    bool is_mixed_value{false};
    bool has_default_value{false};
    bool has_inherited_value{false};
    bool can_revert_to_source{false};
    bool can_reset_to_default{false};
    std::size_t total_target_count{1};
    std::size_t writable_target_count{1};
    std::size_t readonly_target_count{0};
    Variant default_value;
    Variant inherited_value;
    Variant rejected_value;
    std::string rejected_value_preview;
    std::string disabled_reason;
    std::string multi_edit_summary;
};

class GOBOT_EXPORT PropertyDataModel : public VariantDataModel {
public:
    PropertyDataModel(VariantCache& variant,
                      const Property& property,
                      const std::unordered_map<std::string, Variant>* default_values = nullptr,
                      bool force_read_only = false,
                      std::string force_read_only_reason = {},
                      bool is_runtime_object = false);

    PropertyDataModel(std::vector<VariantCache*> targets,
                      const Property& primary_property,
                      const std::unordered_map<Type, std::unordered_map<std::string, Variant>>* default_values_by_type = nullptr);

    [[nodiscard]] DataModelType GetDataModelType() const override { return DataModelType::Property; };

    [[nodiscard]] const Type& GetValueType() const override;

    [[nodiscard]] const std::string& GetPropertyName() const;

    [[nodiscard]] const std::string& GetPropertyNameStr() const;

    [[nodiscard]] bool IsMultiTarget() const { return targets_.size() > 1; }

    [[nodiscard]] std::size_t GetTargetCount() const { return targets_.size(); }

    [[nodiscard]] std::size_t GetWritableTargetCount() const;

    [[nodiscard]] std::size_t GetEditableBaselineTargetIndex() const;

    [[nodiscard]] Object* GetTargetObject(std::size_t index) const;

    [[nodiscard]] bool IsTargetReadOnly(std::size_t index, std::string* out_reason = nullptr) const;

    [[nodiscard]] bool IsTargetRuntime(std::size_t index) const;

    [[nodiscard]] Variant GetValueForTarget(std::size_t index) const;

    [[nodiscard]] bool HasMixedValues() const;

    [[nodiscard]] bool HasMixedVectorComponent(int axis) const;

    [[nodiscard]] bool HasMixedMatrixCell(int row, int col) const;

    [[nodiscard]] bool HasIncompatibleDynamicMathDimensions() const;

    [[nodiscard]] bool IsPropertyReadOnly() const;

    [[nodiscard]] bool IsForceReadOnly() const { return force_read_only_; }

    [[nodiscard]] bool IsRuntimeTarget() const;

    [[nodiscard]] const std::string& GetForceReadOnlyReason() const { return force_read_only_reason_; }

    [[nodiscard]] const PropertyInfo& GetPropertyInfo() const;

    [[nodiscard]] const std::string& GetPropertyToolTipStr() const;

    [[nodiscard]] const std::string& GetPropertyGroup() const;

    [[nodiscard]] bool IsPropertyGroupDefaultOpen() const;

    [[nodiscard]] bool IsConditionallyVisible() const;

    [[nodiscard]] PropertyDisplayUnit GetDisplayUnit() const;

    [[nodiscard]] double ToDisplayScalar(double stored_value) const;

    [[nodiscard]] bool FromDisplayScalar(double display_value, double* out_stored) const;

    [[nodiscard]] PropertyProvenanceInfo GetProvenanceInfo() const;

    bool SetValue(Variant value, bool allow_merge = true, std::uint64_t merge_group_id = 0);

    bool SetVectorComponent(int axis,
                            double component_value,
                            bool allow_merge = true,
                            std::uint64_t merge_group_id = 0);

    bool SetMatrixCell(int row,
                       int col,
                       double cell_value,
                       bool allow_merge = true,
                       std::uint64_t merge_group_id = 0);

    bool ApplyPerTargetValues(
            const std::function<PropertyTargetApplyDecision(std::size_t, Variant*)>& value_builder,
            const std::string& transaction_name,
            bool allow_merge = false,
            std::uint64_t merge_group_id = 0);

    Variant GetValue() const;

    [[nodiscard]] Variant GetEditableBaselineValue() const;

    bool RevertToSource();

    bool ResetToDefault();

    static std::uint64_t AllocateEditGestureId();

    static bool EvaluateCondition(const Instance& instance, const PropertyCondition& condition);

    static bool EvaluateVisibleWhen(const Instance& instance, const PropertyInfo& info);

    static PropertyDisplayUnit ResolveDisplayUnit(const Instance& instance, const PropertyInfo& info);

    static bool ValidatePropertyValueForObject(Object* object,
                                               const std::string& property_name,
                                               const Variant& input_value,
                                               Variant* out_accepted = nullptr);

    static Variant CreateDefaultVariantForType(const Type& type);

    static bool AreVariantsEquivalent(const Variant& left, const Variant& right);

    static std::unordered_map<std::string, Variant> CollectDefaultPropertyValues(const Type& type);

    static std::string FormatVariantPreview(const Variant& value, std::size_t max_chars = 64);

private:
    struct TargetBinding {
        VariantCache* cache{nullptr};
        Property property;
        const std::unordered_map<std::string, Variant>* default_values{nullptr};
    };

    bool TryGetDefaultValueForTarget(std::size_t index, Variant* out_value) const;

    bool TryGetDefaultValue(Variant* out_value) const;

    [[nodiscard]] bool IsRuntimePropertyBlockedForTarget(std::size_t index,
                                                         std::string* out_reason = nullptr) const;

    [[nodiscard]] bool IsRuntimePropertyBlocked(std::string* out_reason = nullptr) const;

    [[nodiscard]] PropertyProvenanceInfo GetProvenanceInfoForTarget(std::size_t index) const;

    struct PropertyCache {
        Type property_type;
        std::string property_name;
        bool property_readonly;
        PropertyInfo property_info;
        std::string property_name_str; // cache
        std::string tool_tip_str; // cache
        PropertyCache(const Type& type, std::string string, bool readonly, const Variant& info)
                : property_type(type),
                  property_name(std::move(string)),
                  property_readonly(readonly),
                  property_info(info.is_valid() ? info.get_value<PropertyInfo>() : PropertyInfo()),
                  property_name_str(property_info.name.empty() ? property_name : property_info.name),
                  tool_tip_str(property_info.tool_tip)
        {
        }
    };

    Property property_;
    PropertyCache property_cache_;
    std::vector<TargetBinding> targets_;
    const std::unordered_map<std::string, Variant>* default_values_{nullptr};
    bool force_read_only_{false};
    std::string force_read_only_reason_;
    bool is_runtime_object_{false};
    mutable bool computed_fallback_default_{false};
    mutable Variant fallback_default_value_;
};


class GOBOT_EXPORT SequenceContainerDataModel : public VariantDataModel {
public:
    class GOBOT_EXPORT ScopedReadSnapshot {
    public:
        explicit ScopedReadSnapshot(SequenceContainerDataModel* model);
        ~ScopedReadSnapshot();
        ScopedReadSnapshot(const ScopedReadSnapshot&) = delete;
        ScopedReadSnapshot& operator=(const ScopedReadSnapshot&) = delete;

    private:
        SequenceContainerDataModel* model_{nullptr};
    };

    explicit SequenceContainerDataModel(VariantCache& variant);

    explicit SequenceContainerDataModel(PropertyDataModel* property_model);

    [[nodiscard]] DataModelType GetDataModelType() const override { return DataModelType::SequenceContainer; };

    [[nodiscard]] const Type& GetValueType() const override;

    [[nodiscard]] PropertyDataModel* GetPropertyDataModel() const { return property_model_; }

    [[nodiscard]] bool IsCommandBacked() const { return property_model_ != nullptr; }

    [[nodiscard]] bool IsReadOnly() const;

    [[nodiscard]] bool IsDynamic() const;

    [[nodiscard]] bool CanResize() const;

    [[nodiscard]] bool CanAddElement() const;

    [[nodiscard]] bool CanRemoveElement() const;

    [[nodiscard]] bool CanReorderElements() const;

    [[nodiscard]] bool CanClear() const;

    [[nodiscard]] bool CanSetElement(std::size_t index) const;

    [[nodiscard]] bool CanRemoveElementAt(std::size_t index) const;

    [[nodiscard]] bool CanMoveElement(std::size_t from_index, std::size_t to_index) const;

    [[nodiscard]] bool HasMixedSizes() const;

    [[nodiscard]] bool HasMixedElement(std::size_t index) const;

    [[nodiscard]] std::size_t GetSize() const;

    [[nodiscard]] std::string GetElementLabel(std::size_t index) const;

    [[nodiscard]] Variant GetValue(std::size_t index) const;

    bool SetElementValue(std::size_t index,
                         Variant value,
                         bool allow_merge = false,
                         std::uint64_t merge_group_id = 0);

    bool SetElementComponents(std::size_t index,
                              Variant value,
                              std::uint32_t component_mask,
                              bool allow_merge = false,
                              std::uint64_t merge_group_id = 0);

    bool AppendDefaultElement();

    bool InsertElement(std::size_t index, Variant value);

    bool RemoveElement(std::size_t index);

    bool MoveElement(std::size_t from_index, std::size_t to_index);

    bool Resize(std::size_t new_size);

    bool Clear();

    void SetValue(std::size_t index, Argument argument);

private:
    [[nodiscard]] std::size_t GetBaselineTargetIndex() const;
    [[nodiscard]] Variant FetchContainerSnapshot() const;
    void BeginReadSnapshot();
    void EndReadSnapshot();
    void InvalidateReadSnapshot();
    void EnsureReadSnapshot() const;
    [[nodiscard]] const Variant* GetReadSnapshotForTarget(std::size_t target_index) const;
    [[nodiscard]] std::size_t GetReadSnapshotSizeForTarget(std::size_t target_index) const;

    struct SequenceContainerCache {
        VariantListView variant_list_view;
        Type value_type;
        explicit SequenceContainerCache(const VariantListView& view)
                : variant_list_view(view),
                  value_type(variant_list_view.get_value_type()) {}
    };

    PropertyDataModel* property_model_{nullptr};
    bool has_direct_view_{false};
    Type value_type_{Type::get<void>()};
    bool is_dynamic_{false};
    SequenceContainerCache sc_cache_;
    mutable std::size_t read_snapshot_depth_{0};
    mutable bool read_snapshot_valid_{false};
    mutable std::vector<Variant> read_snapshot_targets_;
    mutable std::vector<std::size_t> read_snapshot_sizes_;
};


class GOBOT_EXPORT AssociativeContainerDataModel : public VariantDataModel {
public:
    class GOBOT_EXPORT ScopedReadSnapshot {
    public:
        explicit ScopedReadSnapshot(AssociativeContainerDataModel* model);
        ~ScopedReadSnapshot();
        ScopedReadSnapshot(const ScopedReadSnapshot&) = delete;
        ScopedReadSnapshot& operator=(const ScopedReadSnapshot&) = delete;

    private:
        AssociativeContainerDataModel* model_{nullptr};
    };

    struct Entry {
        Variant key;
        Variant value;
        std::string sort_key;
    };

    explicit AssociativeContainerDataModel(VariantCache& variant);

    explicit AssociativeContainerDataModel(PropertyDataModel* property_model);

    [[nodiscard]] DataModelType GetDataModelType() const override { return DataModelType::AssociativeContainer; };

    [[nodiscard]] const Type& GetValueType() const override;

    [[nodiscard]] bool IsKeyOnlyType() const;

    [[nodiscard]] const Type& GetKeyType() const;

    [[nodiscard]] PropertyDataModel* GetPropertyDataModel() const { return property_model_; }

    [[nodiscard]] bool IsCommandBacked() const { return property_model_ != nullptr; }

    [[nodiscard]] bool IsReadOnly() const;

    [[nodiscard]] bool CanResize() const;

    [[nodiscard]] bool CanAddEntry() const;

    [[nodiscard]] bool CanRemoveEntry() const;

    [[nodiscard]] bool CanClear() const;

    [[nodiscard]] std::size_t GetSize() const;

    [[nodiscard]] std::vector<Entry> GetSortedEntries() const;

    [[nodiscard]] std::vector<Entry> GetSortedEntriesPage(
            std::size_t offset,
            std::size_t limit,
            std::size_t* out_total_count = nullptr) const;

    [[nodiscard]] bool ContainsKey(const Variant& key) const;

    [[nodiscard]] bool HasDuplicateKey(const Variant& key) const;

    [[nodiscard]] bool TryGetValue(const Variant& key, Variant* out_value) const;

    bool InsertKey(Variant key);

    bool InsertEntry(Variant key, Variant value);

    bool InsertDefaultEntry(Variant key);

    [[nodiscard]] bool CanSetEntryValue(const Variant& key) const;

    [[nodiscard]] bool CanRenameKey(const Variant& key) const;

    [[nodiscard]] bool CanRemoveKey(const Variant& key) const;

    bool SetEntryValue(const Variant& key,
                       Variant value,
                       bool allow_merge = false,
                       std::uint64_t merge_group_id = 0);

    bool SetEntryValueComponents(const Variant& key,
                                 Variant value,
                                 std::uint32_t component_mask,
                                 bool allow_merge = false,
                                 std::uint64_t merge_group_id = 0);

    bool RenameKey(const Variant& old_key, Variant new_key);

    bool RemoveKey(const Variant& key);

    bool Clear();

private:
    [[nodiscard]] std::size_t GetBaselineTargetIndex() const;
    [[nodiscard]] Variant FetchContainerSnapshot() const;
    [[nodiscard]] bool HasUniqueKeyAcrossWritableTargets(const Variant& converted_key) const;
    void BeginReadSnapshot();
    void EndReadSnapshot();
    void InvalidateReadSnapshot();
    void EnsureReadSnapshot() const;
    [[nodiscard]] const Variant* GetReadSnapshotForTarget(std::size_t target_index) const;
    [[nodiscard]] std::size_t GetReadSnapshotSizeForTarget(std::size_t target_index) const;

    struct AssociativeContainerCache {
        VariantMapView variant_map_view;
        bool is_key_only_type;
        Type key_type;
        Type value_type;
        explicit AssociativeContainerCache(const VariantMapView& view)
                : variant_map_view(view),
                  is_key_only_type(variant_map_view.is_key_only_type()),
                  key_type(variant_map_view.get_key_type()),
                  value_type(variant_map_view.get_value_type())
        {
        }
    };

    PropertyDataModel* property_model_{nullptr};
    bool has_direct_view_{false};
    bool is_key_only_type_{false};
    Type key_type_{Type::get<void>()};
    Type value_type_{Type::get<void>()};
    AssociativeContainerCache ac_cache_;
    mutable std::size_t read_snapshot_depth_{0};
    mutable bool read_snapshot_valid_{false};
    mutable std::vector<Variant> read_snapshot_targets_;
    mutable std::vector<std::size_t> read_snapshot_sizes_;
};


class FunctionDataModel : public VariantDataModel {
public:
    FunctionDataModel(VariantCache& variant, const Method& method);

    [[nodiscard]] DataModelType GetDataModelType() const override { return DataModelType::Function; };

    [[nodiscard]] const Type& GetValueType() const override;

    [[nodiscard]] const std::string& GetMethodName() const;

    void DoMethodCall();

private:
    struct MethodCache {
        std::string method_name;
        Type declaring_type;
        Type return_type;
    };

    Method method_;
    MethodCache method_cache_;
};



}
