/*
 * Copyright(c) 2020-2022, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/core/io/variant_serializer.hpp"

#include <cmath>
#include <limits>
#include <type_traits>

#include "gobot/core/math/math_defs.hpp"
#include "gobot/core/object.hpp"
#include "gobot/log.hpp"
#include "gobot/core/io/resource_format_scene.hpp"
#include "rttr/enumeration.h"

namespace gobot {

const char* CLASS_TAG = "__CLASS__";

namespace {

template<typename Target, typename Source>
bool IntegerInRange(Source value) {
    using TargetLimits = std::numeric_limits<Target>;

    if constexpr (std::is_signed_v<Source> == std::is_signed_v<Target>) {
        return value >= static_cast<Source>(TargetLimits::min()) &&
               value <= static_cast<Source>(TargetLimits::max());
    } else if constexpr (std::is_signed_v<Source>) {
        if (value < 0) {
            return false;
        }
        using UnsignedSource = std::make_unsigned_t<Source>;
        return static_cast<UnsignedSource>(value) <= static_cast<UnsignedSource>(TargetLimits::max());
    } else {
        if constexpr (std::is_signed_v<Target>) {
            using UnsignedTarget = std::make_unsigned_t<Target>;
            return value <= static_cast<UnsignedTarget>(TargetLimits::max());
        } else {
            return value <= static_cast<Source>(TargetLimits::max());
        }
    }
}

template<typename Target, typename Source>
Variant ExtractCheckedInteger(Source value, const Type& type, const Json& json_value) {
    if (!IntegerInRange<Target>(value)) {
        LOG_ERROR("json_value:{} is out of range for type: {}", json_value, type.get_name().data());
        return {};
    }

    return static_cast<Target>(value);
}

Variant ExtractCheckedFloat(double value, const Type& type, const Json& json_value) {
    if (!std::isfinite(value)) {
        LOG_ERROR("json_value:{} is non-finite for type: {}", json_value, type.get_name().data());
        return {};
    }
    if (type == Type::get<float>()) {
        // IEEE-754 binary32 max is 2^128 - 2^104 (~3.4028234663852886e+38);
        // round-to-nearest-even overflows to +/-inf at 2^128 - 2^103 (~3.4028235677973366e+38).
        // Accepting values strictly below that threshold preserves legacy JSON values such as
        // 3.4028235e38 that round to finite FLT_MAX while rejecting overflows such as 1e60.
        const double overflow_threshold = std::ldexp(1.0, 128) - std::ldexp(1.0, 103);
        if (value <= -overflow_threshold || value >= overflow_threshold) {
            LOG_ERROR("json_value:{} is out of range for type: {}", json_value, type.get_name().data());
            return {};
        }
        const double max_float = static_cast<double>(std::numeric_limits<float>::max());
        float narrowed = 0.0f;
        if (value > max_float) {
            narrowed = std::numeric_limits<float>::max();
        } else if (value < -max_float) {
            narrowed = -std::numeric_limits<float>::max();
        } else {
            narrowed = static_cast<float>(value);
        }
        if (!std::isfinite(narrowed)) {
            LOG_ERROR("json_value:{} is out of range for type: {}", json_value, type.get_name().data());
            return {};
        }
        return narrowed;
    }
    if (type == Type::get<double>()) {
        return value;
    }
    LOG_ERROR("json_value:{} and type: {} is unmatched.", json_value, type.get_name().data());
    return {};
}

bool IsRefWrapper(const Type& type) {
    if (type.is_wrapper() && type.get_wrapper_holder_type() == WrapperHolderType::Ref) {
        return true;
    }
    const Type raw_type = type.get_raw_type();
    return raw_type.is_wrapper() && raw_type.get_wrapper_holder_type() == WrapperHolderType::Ref;
}

Variant UnwrapContainerElement(const Variant& item) {
    if (!item.is_valid()) {
        return item;
    }
    const Type item_type = item.get_type();
    if (item_type.is_wrapper() && !IsRefWrapper(item_type)) {
        return item.extract_wrapped_value();
    }
    return item;
}

template <typename Scalar>
bool IsValidMatrixDataDimensions(const MatrixData<Scalar>& data) {
    if (data.rows < 0 || data.cols < 0) {
        return false;
    }
    const std::size_t rows = static_cast<std::size_t>(data.rows);
    const std::size_t cols = static_cast<std::size_t>(data.cols);
    if (rows == 0 || cols == 0) {
        return data.storage.empty();
    }
    return data.storage.size() % cols == 0 && data.storage.size() / cols == rows;
}

template <typename Scalar>
bool MatrixDataEquals(const MatrixData<Scalar>& lhs, const MatrixData<Scalar>& rhs) {
    return lhs.rows == rhs.rows && lhs.cols == rhs.cols && lhs.storage == rhs.storage;
}

bool IsMatrixDataType(const Type& type) {
    return type == Type::get<MatrixData<int>>() ||
           type == Type::get<MatrixData<float>>() ||
           type == Type::get<MatrixData<double>>();
}

bool ValidateMatrixDataInstance(const Type& derived_type, const Instance& obj) {
    if (derived_type == Type::get<MatrixData<int>>()) {
        const auto* data = obj.try_convert<MatrixData<int>>();
        return data != nullptr && IsValidMatrixDataDimensions(*data);
    }
    if (derived_type == Type::get<MatrixData<float>>()) {
        const auto* data = obj.try_convert<MatrixData<float>>();
        return data != nullptr && IsValidMatrixDataDimensions(*data);
    }
    if (derived_type == Type::get<MatrixData<double>>()) {
        const auto* data = obj.try_convert<MatrixData<double>>();
        return data != nullptr && IsValidMatrixDataDimensions(*data);
    }
    return true;
}

bool VerifyMatrixDataPropertyReadback(const Type& prop_type,
                                      const Variant& written,
                                      const Variant& readback) {
    if (!readback.is_valid() || written.get_type() != prop_type || readback.get_type() != prop_type) {
        return false;
    }
    if (prop_type == Type::get<MatrixData<int>>()) {
        return MatrixDataEquals(written.get_value<MatrixData<int>>(),
                                readback.get_value<MatrixData<int>>());
    }
    if (prop_type == Type::get<MatrixData<float>>()) {
        return MatrixDataEquals(written.get_value<MatrixData<float>>(),
                                readback.get_value<MatrixData<float>>());
    }
    if (prop_type == Type::get<MatrixData<double>>()) {
        return MatrixDataEquals(written.get_value<MatrixData<double>>(),
                                readback.get_value<MatrixData<double>>());
    }
    if (prop_type == Type::get<std::vector<float>>()) {
        return written.get_value<std::vector<float>>() ==
               readback.get_value<std::vector<float>>();
    }
    if (prop_type == Type::get<std::vector<double>>()) {
        return written.get_value<std::vector<double>>() ==
               readback.get_value<std::vector<double>>();
    }
    return true;
}

} // namespace

bool VariantSerializer::WriteAtomicTypesToJson(const Type& t, const Variant& var, Json& writer)
{
    if (t.is_arithmetic()) {
        if (t == Type::get<bool>())
            writer = var.to_bool();
        else if (t == Type::get<int8_t>())
            writer = var.to_int8();
        else if (t == Type::get<int16_t>())
            writer = var.to_int16();
        else if (t == Type::get<int32_t>())
            writer = var.to_int32();
        else if (t == Type::get<int64_t>())
            writer = var.to_int64();
        else if (t == Type::get<uint8_t>())
            writer = var.to_uint8();
        else if (t == Type::get<uint16_t>())
            writer = var.to_uint16();
        else if (t == Type::get<uint32_t>())
            writer = var.to_uint32();
        else if (t == Type::get<uint64_t>())
            writer = var.to_uint64();
        else if (t == Type::get<float>())
            writer = var.to_float();
        else if (t == Type::get<double>())
            writer = var.to_double();
        return true;
    } else if (t.is_enumeration()) {
        bool ok = false;
        auto result = var.to_string(&ok);
        if (ok) {
            writer = var.to_string();
            return true;
        } else {
            return false;
        }
    } else if (t == Type::get<std::string>()) {
        writer = var.to_string();
        return true;
    }

    return false;
}


void VariantSerializer::WriteArray(const VariantListView& view,
                                   Json& writer,
                                   ResourceFormatSaverSceneInstance* resource_format_saver)
{
    writer = Json::array();
    for (const auto& item : view) {
        Json value;
        if (item.is_sequential_container()) {
            WriteArray(item.create_sequential_view(), value, resource_format_saver);
        } else {
            const Variant elem_var = UnwrapContainerElement(item);
            WriteVariant(elem_var, value, resource_format_saver);
        }
        writer.emplace_back(value);
    }
}

void VariantSerializer::WriteAssociativeContainer(const VariantMapView& view,
                                                  Json& writer,
                                                  ResourceFormatSaverSceneInstance* resource_format_saver)
{
    writer = Json::array();
    if (view.is_key_only_type()) {
        for (auto& item : view) {
            Json value;
            WriteVariant(UnwrapContainerElement(item.first), value, resource_format_saver);
            writer.emplace_back(value);
        }
    } else {
        for (auto& item : view) {
            Json node;
            WriteVariant(UnwrapContainerElement(item.first), node["key"], resource_format_saver);
            WriteVariant(UnwrapContainerElement(item.second), node["value"], resource_format_saver);
            writer.emplace_back(node);
        }
    }
}

bool VariantSerializer::WriteVariant(const Variant& var,
                                     Json& writer,
                                     ResourceFormatSaverSceneInstance* resource_format_saver)
{
    auto value_type = var.get_type();
    if (IsRefWrapper(value_type)) {
        return SaveResource(var, value_type, writer, resource_format_saver);
    }
    auto wrapped_type = value_type.is_wrapper() ? value_type.get_wrapped_type() : value_type;
    bool is_wrapper = wrapped_type != value_type;

    if (wrapped_type.is_arithmetic() || wrapped_type.is_enumeration() || wrapped_type == Type::get<std::string>()) {
        return WriteAtomicTypesToJson(is_wrapper ? wrapped_type : value_type,
                                      is_wrapper ? var.extract_wrapped_value() : var, writer);
    } else if (var.is_sequential_container()) {
        WriteArray(var.create_sequential_view(), writer, resource_format_saver);
    } else if (var.is_associative_container()) {
        WriteAssociativeContainer(var.create_associative_view(), writer, resource_format_saver);
    } else {
        auto child_props = is_wrapper ? Instance(var.extract_wrapped_value())
                                                 .get_derived_type().get_properties() : value_type.get_properties();
        if (!child_props.empty()) {
            ToJsonRecursively(var, writer, resource_format_saver);
        } else {
            bool ok = false;
            auto text = var.to_string(&ok);
            if (ok) {
                writer = text;
                return true;
            } else {
                return false;
            }
        }
    }

    return true;
}


bool VariantSerializer::SaveResource(const Variant& variant,
                                     const Type& type,
                                     Json& writer,
                                     ResourceFormatSaverSceneInstance* resource_format_saver) {
    if (resource_format_saver) {
        bool success{false};
        auto res = variant.convert<Ref<Resource>>(&success);
        if (!success) {
            LOG_ERROR("Cannot convert object to Resource {}", type.get_name().data());
            return false;
        }
        if (resource_format_saver->external_resources_.contains(res)) {
            writer = fmt::format("ExtResource({})", resource_format_saver->external_resources_[res]);
        } else if (const auto it = resource_format_saver->internal_resources_.find(res);
                   it != resource_format_saver->internal_resources_.end()) {
            writer = fmt::format("SubResource({})", it->second);
        } else if (!res.IsValid()) {
            writer = nullptr;
        } else {
            LOG_ERROR("Resource reference was not collected for serialization. type: {}, path: '{}', built_in: {}",
                      res->GetClassStringName(),
                      res->GetPath(),
                      res->IsBuiltIn());
            return false;
        }
    } else {
        LOG_ERROR("Unsupported wrapper type: {}", type.get_name().data());
        return false;
    }

    return true;
}

void VariantSerializer::ToJsonRecursively(const Variant& variant,
                                          Json& writer,
                                          ResourceFormatSaverSceneInstance* resource_format_saver)
{
    Instance object(variant);
    auto raw_type = object.get_type().get_raw_type();
    Instance obj = raw_type.is_wrapper() ? object.get_wrapped_instance() : object;
    if (raw_type.is_wrapper() && raw_type.get_wrapper_holder_type() == WrapperHolderType::Ref) {
        SaveResource(variant, raw_type, writer, resource_format_saver);
        return;
    }

    auto prop_list = obj.get_derived_type().get_properties();

    for (auto prop : prop_list) {
        if (prop.is_readonly()) {
            // Not load readonly key
            continue;
        }
        PropertyInfo property_info;
        auto meta_data = prop.get_metadata(PROPERTY_INFO_KEY);
        if (meta_data.is_valid()) {
            property_info = meta_data.get_value<PropertyInfo>();
        }
        USING_ENUM_BITWISE_OPERATORS;
        if (static_cast<bool>(property_info.usage & PropertyUsageFlags::Storage)) {
            Variant prop_value = prop.get_value(obj);
            if (!prop_value)
                continue; // cannot serialize, because we cannot retrieve the value

            Json prop_json;
            const auto prop_name = prop.get_name();
            if (!WriteVariant(prop_value, prop_json, resource_format_saver)) {
                LOG_ERROR("Cannot serialize property: {}", prop_name.data());
            } else {
                writer[prop_name.data()] = prop_json;
            }
        }
    }

}

Json VariantSerializer::VariantToJson(const Variant& variant,
                                      ResourceFormatSaverSceneInstance* resource_format_saver) {
    if (!variant.is_valid()) {
        return {};
    }

    Json json;

    auto type = variant.get_type();
    if (type.is_arithmetic() || type.is_enumeration() || type == Type::get<std::string>()) {
        WriteAtomicTypesToJson(type, variant, json);
    } else if (type.is_sequential_container()) {
        WriteArray(variant.create_sequential_view(), json, resource_format_saver);
    } else if (type.is_associative_container()) {
        WriteAssociativeContainer(variant.create_associative_view(), json, resource_format_saver);
    } else {
        ToJsonRecursively(variant, json, resource_format_saver);
    }

    return json;
}


Variant VariantSerializer::ExtractPrimitiveTypes(const Type& type, const Json& json_value)
{
    if (json_value.is_boolean()) {
        if (type == Type::get<bool>()){
            return json_value.get<bool>();
        } else {
            LOG_ERROR("json_value:{} and type: {} is unmatched.", json_value, type.get_name().data());
        }
    } else if (json_value.is_number_unsigned()) {
        auto value = json_value.get<uint64_t>();
        if (type == Type::get<uint8_t>()) {
            return ExtractCheckedInteger<uint8_t>(value, type, json_value);
        } else if (type == Type::get<uint16_t>()) {
            return ExtractCheckedInteger<uint16_t>(value, type, json_value);
        } else if (type == Type::get<uint32_t>()) {
            return ExtractCheckedInteger<uint32_t>(value, type, json_value);
        } else if (type == Type::get<uint64_t>()) {
            return value;
        } else if (type == Type::get<float>()) {
            return static_cast<float>(value);
        } else if (type == Type::get<double>()) {
            return static_cast<double>(value);
        } else if (type == Type::get<int8_t>()) {
            return ExtractCheckedInteger<int8_t>(value, type, json_value);
        } else if (type == Type::get<int16_t>()) {
            return ExtractCheckedInteger<int16_t>(value, type, json_value);
        } else if (type == Type::get<int32_t>()) {
            return ExtractCheckedInteger<int32_t>(value, type, json_value);
        } else if (type == Type::get<int64_t>()) {
            return ExtractCheckedInteger<int64_t>(value, type, json_value);
        } else {
            LOG_ERROR("json_value:{} and type: {} is unmatched.", json_value, type.get_name().data());
        }
    } else if (json_value.is_number_integer()) {
        auto value = json_value.get<int64_t>();
        if (type == Type::get<int8_t>()) {
            return ExtractCheckedInteger<int8_t>(value, type, json_value);
        } else if (type == Type::get<int16_t>()) {
            return ExtractCheckedInteger<int16_t>(value, type, json_value);
        } else if (type == Type::get<int32_t>()) {
            return ExtractCheckedInteger<int32_t>(value, type, json_value);
        } else if (type == Type::get<int64_t>()) {
            return value;
        } else if (type == Type::get<uint8_t>()) {
            return ExtractCheckedInteger<uint8_t>(value, type, json_value);
        } else if (type == Type::get<uint16_t>()) {
            return ExtractCheckedInteger<uint16_t>(value, type, json_value);
        } else if (type == Type::get<uint32_t>()) {
            return ExtractCheckedInteger<uint32_t>(value, type, json_value);
        } else if (type == Type::get<uint64_t>()) {
            return ExtractCheckedInteger<uint64_t>(value, type, json_value);
        } else if (type == Type::get<float>()) {
            return static_cast<float>(value);
        } else if (type == Type::get<double>()) {
            return static_cast<double>(value);
        } else {
            LOG_ERROR("json_value:{} and type: {} is unmatched.", json_value, type.get_name().data());
        }
    } else if (json_value.is_number_float()) {
        return ExtractCheckedFloat(json_value.get<double>(), type, json_value);
    } else if (json_value.is_string()) {
        if (type == Type::get<std::string>()) {
            return json_value.get<std::string>();
        } else if (type.is_enumeration()) {
            auto enum_class = type.get_enumeration();
            return enum_class.name_to_value(json_value.get<std::string>());
        }
        else {
            LOG_ERROR("json_value:{} and type: {} is unmatched.", json_value, type.get_name().data());
        }
    }

    return {};
}


bool VariantSerializer::WriteArrayRecursively(VariantListView& view,
                                              const Json& json_array_value,
                                              ResourceFormatLoaderSceneInstance* resource_format_loader)
{
    if (!view.is_valid() || !json_array_value.is_array()) {
        return false;
    }
    if (view.get_size() != json_array_value.size() && !view.set_size(json_array_value.size())) {
        return false;
    }

    const Type element_type = view.get_value_type();
    for (std::size_t i = 0; i < json_array_value.size(); ++i) {
        const Json& item = json_array_value[i];
        Variant element = view.get_value(i);
        if (element_type.is_sequential_container()) {
            Variant nested_value = element.get_type() != element_type && element.get_type().is_wrapper()
                    ? element.extract_wrapped_value()
                    : element;
            auto nested = nested_value.create_sequential_view();
            if (!WriteArrayRecursively(nested, item, resource_format_loader) ||
                !view.set_value(i, nested_value)) {
                return false;
            }
            continue;
        }
        Variant value = element.get_type() != element_type && element.get_type().is_wrapper()
                ? element.extract_wrapped_value()
                : element;
        if (!JsonToVariant(value, item, resource_format_loader) ||
            !value.convert(element_type) || !view.set_value(i, value)) {
            return false;
        }
    }
    return true;
}

Variant VariantSerializer::ExtractValue(const Type& type,
                                        const Json& json,
                                        ResourceFormatLoaderSceneInstance* resource_format_loader)
{
    if (type.is_arithmetic() || type.is_enumeration() || type == Type::get<std::string>()) {
        return ExtractPrimitiveTypes(type, json);
    }

    Variant value;
    if (IsRefWrapper(type)) {
        // Ref<T> registers conversions but has no reflected constructor.
        value = Ref<Resource>{};
    } else {
        rttr::constructor ctor = type.get_constructor();
        for (const auto& candidate : type.get_constructors()) {
            if (candidate.get_instantiated_type() == type) {
                ctor = candidate;
                break;
            }
        }
        value = ctor.invoke();
    }
    if (!JsonToVariant(value, json, resource_format_loader) || !value.convert(type)) {
        return {};
    }
    return value;
}

bool VariantSerializer::WriteAssociativeViewRecursively(VariantMapView& view,
                                                        const Json& json_array_value,
                                                        ResourceFormatLoaderSceneInstance* resource_format_loader)
{
    if (!view.is_valid() || !json_array_value.is_array()) {
        return false;
    }
    view.clear();
    for (const Json& entry : json_array_value) {
        if (view.is_key_only_type()) {
            Variant key = ExtractValue(view.get_key_type(), entry, resource_format_loader);
            if (!key.is_valid() || !view.insert(key).second) {
                return false;
            }
        } else {
            if (!entry.is_object()) {
                return false;
            }
            // Older writers omitted null reference fields. Other types reject null.
            const Json null_field = nullptr;
            const auto key_it = entry.find("key");
            const auto value_it = entry.find("value");
            Variant key = ExtractValue(view.get_key_type(), key_it == entry.end() ? null_field : *key_it,
                                       resource_format_loader);
            Variant value = ExtractValue(view.get_value_type(), value_it == entry.end() ? null_field : *value_it,
                                         resource_format_loader);
            if (!key.is_valid() || !value.is_valid() || !view.insert(key, value).second) {
                return false;
            }
        }
    }
    return true;
}


bool VariantSerializer::LoadSubResource(Variant& variant,
                                        const std::string& id,
                                        ResourceFormatLoaderSceneInstance* resource_format_loader) {
    if (resource_format_loader) {
        auto it = resource_format_loader->sub_resources_.find(id);
        if (it == resource_format_loader->sub_resources_.end()) {
            LOG_ERROR("Cannot find sub-resource of id: {}", id);
            return false;
        }
        variant = it->second;
        return true;
    }
    return false;
}

bool VariantSerializer::LoadExtResource(Variant& variant,
                                        const std::string& id,
                                        ResourceFormatLoaderSceneInstance* resource_format_loader) {
    if (resource_format_loader) {
        auto it = resource_format_loader->ext_resources_.find(id);
        if (it == resource_format_loader->ext_resources_.end()) {
            LOG_ERROR("Cannot find ext-resource of id: {}", id);
            return false;
        }
        variant = it->second;
        return true;
    }
    return false;
}

bool VariantSerializer::LoadResource(Variant& variant,
                                     const Json& json,
                                     ResourceFormatLoaderSceneInstance* resource_format_loader) {
    if (json.is_string()) {
        auto str = json.get<std::string>();
        auto left_bracket = str.find('(');
        auto right_bracket = str.rfind(')');
        if (str.empty() || left_bracket == std::string::npos || right_bracket == std::string::npos ||
            right_bracket <= left_bracket + 1) {
            LOG_ERROR("Cannot load Resource of type: {}, malformed resource reference: {}",
                      variant.get_type().get_name().data(), json.dump(4));
            return false;
        }

        auto key_word = str.substr(0, left_bracket);
        auto id = str.substr(left_bracket + 1, right_bracket - left_bracket - 1);
        if (key_word == "SubResource") {
            return LoadSubResource(variant, id, resource_format_loader);
        } else if (key_word == "ExtResource") {
            return LoadExtResource(variant, id, resource_format_loader);
        } else {
            LOG_ERROR("Cannot load Resource of type: {}, from json: {}", variant.get_type().get_name().data(), json.dump(4));
            return false;
        }
    }

    return false;
}

bool VariantSerializer::FromJsonRecursively(Variant& variant,
                                            const Json& json,
                                            ResourceFormatLoaderSceneInstance* resource_format_loader) {
    Instance instance(variant);
    auto raw_type = instance.get_type().get_raw_type();
    Instance obj = instance.get_type().get_raw_type().is_wrapper() ? instance.get_wrapped_instance() : instance;
    if (raw_type.is_wrapper() && raw_type.get_wrapper_holder_type() == WrapperHolderType::Ref) {
        return LoadResource(variant, json, resource_format_loader);
    }

    if (!json.is_object() || !obj.is_valid()) {
        return false;
    }
    const Type derived_type = obj.get_derived_type();
    if (IsMatrixDataType(derived_type)) {
        if (json.size() != 3 || !json.contains("rows") || !json.contains("cols") || !json.contains("storage")) {
            LOG_ERROR("Invalid MatrixData JSON payload for type '{}': must contain exactly rows, cols, and storage.",
                      derived_type.get_name().data());
            return false;
        }
    }
    const auto prop_list = derived_type.get_properties();

    for (auto prop : prop_list) {
        if (prop.is_readonly()) {
            continue;
        }

        PropertyInfo property_info;
        auto meta_data = prop.get_metadata(PROPERTY_INFO_KEY);
        if (meta_data.is_valid()) {
            property_info = meta_data.get_value<PropertyInfo>();
        }
        USING_ENUM_BITWISE_OPERATORS;
        if (static_cast<bool>(property_info.usage & PropertyUsageFlags::Storage)) {
            const auto prop_name = prop.get_name();
            if (!json.contains(prop_name.data())) {
                if (prop_name == "matrix_data") {
                    LOG_ERROR("Missing required 'matrix_data' field for type '{}'.",
                              derived_type.get_name().data());
                    return false;
                }
                // Added storage properties must retain their defaults when loading older resources.
                continue;
            }
            const auto& child_json = json[prop_name.data()];
            const auto& prop_type = prop.get_type();
            Variant value = prop.get_value(obj);
            // Older writers stored an empty reflected map or set as null.
            if (child_json.is_null() && prop_type.is_associative_container()) {
                value.create_associative_view().clear();
            } else if (!JsonToVariant(value, child_json, resource_format_loader)) {
                return false;
            }
            if (!value.convert(prop_type) || !prop.set_value(obj, value)) {
                return false;
            }
            if (prop_name == "matrix_data" &&
                !VerifyMatrixDataPropertyReadback(prop_type, value, prop.get_value(obj))) {
                LOG_ERROR("Rejected invalid 'matrix_data' payload for type '{}'.",
                          derived_type.get_name().data());
                return false;
            }
        }
    }
    if (IsMatrixDataType(derived_type) && !ValidateMatrixDataInstance(derived_type, obj)) {
        LOG_ERROR("Invalid MatrixData dimensions or storage size for type '{}'.",
                  derived_type.get_name().data());
        return false;
    }
    return true;
}


bool VariantSerializer::JsonToVariant(Variant& variant,
                                      const Json& json,
                                      ResourceFormatLoaderSceneInstance* resource_format_loader) {
    if (!variant.is_valid()) {
        return false;
    }
    if (json.is_null()) {
        const Type var_type = variant.get_type();
        if (!IsRefWrapper(var_type)) {
            return false;
        }
        Variant null_ref{Ref<Resource>()};
        if (null_ref.get_type() != var_type && !null_ref.convert(var_type)) {
            return false;
        }
        variant = std::move(null_ref);
        return true;
    }

    auto type = variant.get_type();
    if (type.is_enumeration() || type.is_arithmetic() || type == Type::get<std::string>()) {
        auto var = ExtractPrimitiveTypes(type, json);
        if (var.is_valid()) {
            variant = var;
            return true;
        }
    } else if (type.is_sequential_container()) {
        auto view = variant.create_sequential_view();
        return WriteArrayRecursively(view, json, resource_format_loader);
    } else if (type.is_associative_container()) {
        auto view = variant.create_associative_view();
        return WriteAssociativeViewRecursively(view, json, resource_format_loader);
    } else {
        return FromJsonRecursively(variant, json, resource_format_loader);
    }

    return false;
}

}
