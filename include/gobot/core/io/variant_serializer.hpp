/*
 * Copyright(c) 2020-2022, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/types.hpp"
#include "gobot/core/macros.hpp"

namespace gobot {

class ResourceFormatSaverSceneInstance;
class ResourceFormatLoaderSceneInstance;

class GOBOT_EXPORT VariantSerializer {
public:
    static Json VariantToJson(const Variant& variant,
                              ResourceFormatSaverSceneInstance* resource_format_saver = nullptr);

    static bool JsonToVariant(Variant& variant,
                              const Json& json,
                              ResourceFormatLoaderSceneInstance* resource_format_loader = nullptr);

private:
    //////////////////////////////////////////
    static void ToJsonRecursively(const Variant& variant,
                                  Json& writer,
                                  ResourceFormatSaverSceneInstance* resource_format_saver);

    // return is continue or not
    static bool SaveResource(const Variant& variant,
                             const Type& t,
                             Json& writer,
                             ResourceFormatSaverSceneInstance* resource_format_saver);

    static bool WriteVariant(const Variant& var,
                             Json& writer,
                             ResourceFormatSaverSceneInstance* resource_format_saver);

    static bool WriteAtomicTypesToJson(const Type& t, const Variant& var, Json& writer);

    static void WriteAssociativeContainer(const VariantMapView& view,
                                          Json& writer,
                                          ResourceFormatSaverSceneInstance* resource_format_saver);

    static void WriteArray(const VariantListView& view,
                           Json& writer,
                           ResourceFormatSaverSceneInstance* resource_format_saver);

    ///////////////////////////////////////////

    static bool LoadSubResource(Variant& variant,
                                const std::string& id,
                                ResourceFormatLoaderSceneInstance* resource_format_loader);

    static bool LoadExtResource(Variant& variant,
                                const std::string& id,
                                ResourceFormatLoaderSceneInstance* resource_format_loader);

    static bool FromJsonRecursively(Variant& variant,
                                    const Json& json,
                                    ResourceFormatLoaderSceneInstance* resource_format_loader);

    static Variant ExtractPrimitiveTypes(const Type& type, const Json& json_value);

    static bool WriteArrayRecursively(VariantListView& view,
                                      const Json& json_array_value,
                                      ResourceFormatLoaderSceneInstance* resource_format_loader);

    static bool WriteAssociativeViewRecursively(VariantMapView& view,
                                                const Json& json_array_value,
                                                ResourceFormatLoaderSceneInstance* resource_format_loader);

    static Variant ExtractValue(const Type& type,
                                const Json& json,
                                ResourceFormatLoaderSceneInstance* resource_format_loader);

    static bool LoadResource(Variant& variant,
                             const Json& json,
                             ResourceFormatLoaderSceneInstance* resource_format_loader);

};



}