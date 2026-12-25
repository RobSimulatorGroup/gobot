/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/io/resource_loader.hpp"

namespace gobot {

class GOBOT_EXPORT ResourceFormatLoaderMJCF : public ResourceFormatImporter {
    GOBCLASS(ResourceFormatLoaderMJCF, ResourceFormatLoader)

public:
    Ref<Resource> Load(const std::string& path,
                       const std::string& original_path = "",
                       CacheMode cache_mode = CacheMode::Reuse) override;
    Ref<Resource> LoadForImport(const std::string& path, ResourceImportFiles& files) override;

    [[nodiscard]] bool RecognizePath(const std::string& path,
                                     const std::string& type_hint = "") const override;

    void GetRecognizedExtensionsForType(const std::string& type,
                                        std::vector<std::string>* extensions) const override;

    void GetRecognizedExtensions(std::vector<std::string>* extensions) const override;

    [[nodiscard]] bool HandlesType(const std::string& type) const override;

    void SetImportPhysicsSettings(bool import_physics_settings) {
        import_physics_settings_ = import_physics_settings;
    }

    [[nodiscard]] bool GetImportPhysicsSettings() const { return import_physics_settings_; }

    [[nodiscard]] const std::string& GetLastError() const { return last_error_; }

    [[nodiscard]] const std::vector<std::string>& GetLastWarnings() const { return last_warnings_; }

    [[nodiscard]] static bool IsMuJoCoAvailable();

private:
    bool import_physics_settings_{false};
    std::string last_error_;
    std::vector<std::string> last_warnings_;
};

}
