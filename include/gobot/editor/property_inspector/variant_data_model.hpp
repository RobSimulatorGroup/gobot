/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-3-31
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <unordered_map>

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

struct PropertyProvenanceInfo {
    PropertyProvenance provenance{PropertyProvenance::ClassDefault};
    bool is_scene_instance_property{false};
    bool is_runtime_node{false};
    bool has_default_value{false};
    bool has_inherited_value{false};
    bool can_revert_to_source{false};
    bool can_reset_to_default{false};
    Variant default_value;
    Variant inherited_value;
    Variant rejected_value;
    std::string rejected_value_preview;
    std::string disabled_reason;
};

class GOBOT_EXPORT PropertyDataModel : public VariantDataModel {
public:
    PropertyDataModel(VariantCache& variant,
                      const Property& property,
                      const std::unordered_map<std::string, Variant>* default_values = nullptr,
                      bool force_read_only = false,
                      std::string force_read_only_reason = {},
                      bool is_runtime_object = false);

    [[nodiscard]] DataModelType GetDataModelType() const override { return DataModelType::Property; };

    [[nodiscard]] const Type& GetValueType() const override;

    [[nodiscard]] const std::string& GetPropertyName() const;

    [[nodiscard]] const std::string& GetPropertyNameStr() const;

    [[nodiscard]] bool IsPropertyReadOnly() const;

    [[nodiscard]] bool IsForceReadOnly() const { return force_read_only_; }

    [[nodiscard]] bool IsRuntimeTarget() const;

    [[nodiscard]] const std::string& GetForceReadOnlyReason() const { return force_read_only_reason_; }

    [[nodiscard]] const PropertyInfo& GetPropertyInfo() const;

    [[nodiscard]] const std::string& GetPropertyToolTipStr() const;

    [[nodiscard]] PropertyProvenanceInfo GetProvenanceInfo() const;

    bool SetValue(Variant value, bool allow_merge = true);

    Variant GetValue() const;

    bool RevertToSource();

    bool ResetToDefault();

    static std::unordered_map<std::string, Variant> CollectDefaultPropertyValues(const Type& type);

    static std::string FormatVariantPreview(const Variant& value, std::size_t max_chars = 64);

private:
    bool TryGetDefaultValue(Variant* out_value) const;

    [[nodiscard]] bool IsRuntimePropertyBlocked(std::string* out_reason = nullptr) const;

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
    const std::unordered_map<std::string, Variant>* default_values_{nullptr};
    bool force_read_only_{false};
    std::string force_read_only_reason_;
    bool is_runtime_object_{false};
    mutable bool computed_fallback_default_{false};
    mutable Variant fallback_default_value_;
};


class SequenceContainerDataModel : public VariantDataModel {
public:
    explicit SequenceContainerDataModel(VariantCache& variant);

    [[nodiscard]] DataModelType GetDataModelType() const override { return DataModelType::SequenceContainer; };

    [[nodiscard]] const Type& GetValueType() const override;

    [[nodiscard]] std::size_t GetSize() const;

    [[nodiscard]] Variant GetValue(std::size_t index) const;

    void SetValue(std::size_t index, Argument argument);

private:
    struct SequenceContainerCache {
        VariantListView variant_list_view;
        Type value_type;
        explicit SequenceContainerCache(const VariantListView& view)
                : variant_list_view(view),
                  value_type(variant_list_view.get_value_type()) {}
    };

    SequenceContainerCache sc_cache_;
};


class AssociativeContainerDataModel : public VariantDataModel {
public:
    explicit AssociativeContainerDataModel(VariantCache& variant);

    [[nodiscard]] DataModelType GetDataModelType() const override { return DataModelType::AssociativeContainer; };

    [[nodiscard]] const Type& GetValueType() const override;

    [[nodiscard]] bool IsKeyOnlyType() const;

    [[nodiscard]] const Type& GetKeyType() const;

private:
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

    AssociativeContainerCache ac_cache_;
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
