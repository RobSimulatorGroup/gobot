/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-11-20
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/core/io/resource.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/config/project_setting.hpp"
#include "gobot/log.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/error_macros.hpp"


#include <mutex>
#include <random>

namespace gobot {

Resource::Resource() {

}

void Resource::RegisterOwner(Object *p_owner) {
    owners_.insert(p_owner->GetInstanceId());
}

void Resource::UnregisterOwner(Object *p_owner) {
    owners_.erase(p_owner->GetInstanceId());
}

Ref<Resource> Resource::CloneForLocalScene(Node* for_scene) {
    auto type = GetType();
    auto new_resource = type.create();
    ERR_FAIL_COND_V_MSG(!new_resource.is_valid() && new_resource.can_convert<Resource*>(),
                        nullptr, fmt::format("Failed to Create new Resource: {}", GetClassStringName()));

    Ref<Resource> r(new_resource.convert<Resource*>());

    r->local_scene_ = for_scene;

    for (const auto& prop : type.get_properties()) {
        if (prop.is_readonly()) {
            continue;
        }
        PropertyInfo property_info;
        auto meta_data = prop.get_metadata(PROPERTY_INFO_KEY);
        if (meta_data.is_valid()) {
            property_info = meta_data.get_value<PropertyInfo>();
        }
        USING_ENUM_BITWISE_OPERATORS;
        if (!(bool)(property_info.usage & PropertyUsageFlags::Storage)) {
            continue;
        }
        auto prop_value = Get(prop.get_name().data());
        if (prop.get_type().get_wrapper_holder_type() == WrapperHolderType::Ref) {
            if (!prop_value.can_convert<Ref<Resource>>()) {
                LOG_ERROR("prop:{} cannot convert to Ref<Resource>", prop.get_name().data());
            } else {
                auto re = prop_value.convert<Ref<Resource>>();
                if (re->local_to_scene_) {
                    Ref<Resource> prop_copy = re->CloneForLocalScene(for_scene);
                    re = prop_copy;
                }
            }
        }
        r->Set(prop.get_name().data(), prop_value);
    }

    return r;
}

Ref<Resource> Resource::Clone(bool copy_subresource) const {
    auto type = GetType();
    auto new_resource = type.create();
    ERR_FAIL_COND_V_MSG(!new_resource.is_valid() && new_resource.can_convert<Resource*>(),
                        nullptr, fmt::format("Failed to Create new Resource: {}", GetClassStringName()));


    Ref<Resource> r(new_resource.convert<Resource*>());

    for (const auto& prop : type.get_properties()) {
        if (prop.is_readonly()) {
            continue;
        }
        PropertyInfo property_info;
        auto meta_data = prop.get_metadata(PROPERTY_INFO_KEY);
        if (meta_data.is_valid()) {
            property_info = meta_data.get_value<PropertyInfo>();
        }
        USING_ENUM_BITWISE_OPERATORS;
        if (!(bool)(property_info.usage & PropertyUsageFlags::Storage)) {
            continue;
        }
        auto prop_name = prop.get_name().data();
        Variant p = Get(prop_name);
        if (p.get_type().get_wrapper_holder_type() == WrapperHolderType::Ref &&
                  (copy_subresource || (bool)(property_info.usage & PropertyUsageFlags::NotSharedOnClone))) {
            if (!p.can_convert<Ref<Resource>>()) {
                LOG_ERROR("prop:{} cannot convert to Ref<Resource>", prop.get_name().data());
            } else {
                auto sr = p.convert<Ref<Resource>>();
                r->Set(prop_name, sr->Clone(copy_subresource));
            }
        } else {
            r->Set(prop_name, p);
        }
    }

    return r;
}

Resource::~Resource() {
    if (path_cache_registered_) {
        ResourceCache::s_lock.lock();
        ResourceCache::s_resources.erase(resolved_cache_key_);
        ResourceCache::s_lock.unlock();
    }
    if (!owners_.empty()) {
        LOG_WARN("Resource is still owned.");
    }
}

void Resource::SetPathNotTakeOver(const std::string &path) {
    SetPath(path, false);
}

void Resource::SetPathTakeOver(const std::string &path) {
    SetPath(path, true);
}

void Resource::SetPath(const std::string &path, bool take_over) {
    const std::string key = ResourceCache::ResolveKey(path);
    if (path_cache_ == path && resolved_cache_key_ == key && path_cache_registered_) {
        return;
    }

    if (path.empty()) {
        take_over = false; // Can't take over an empty path
    }

    ResourceCache::s_lock.lock();

    if (path_cache_registered_) {
        ResourceCache::s_resources.erase(resolved_cache_key_);
    }

    path_cache_.clear();
    resolved_cache_key_.clear();
    path_cache_registered_ = false;

    Ref<Resource> existing = ResourceCache::GetRef(path);

    if (existing.UseCount()) {
        if (take_over) {
            existing->path_cache_ = "";
            existing->resolved_cache_key_.clear();
            existing->path_cache_registered_ = false;
            ResourceCache::s_resources.erase(key);
        } else {
            ResourceCache::s_lock.unlock();
            LOG_ERROR("Another resource is loaded from path {} (possible cyclic resource inclusion).", path);
            return;
        }
    }

    path_cache_ = path;
    resolved_cache_key_ = key;

    if (!path_cache_.empty()) {
        ResourceCache::s_resources[resolved_cache_key_] = this;
        path_cache_registered_ = true;
    }
    ResourceCache::s_lock.unlock();
    MarkChanged();

}

std::string Resource::GetPath() const {
    return path_cache_;
}

void Resource::SetPathWithoutCache(const std::string& path) {
    if (path_cache_ == path && !path_cache_registered_) {
        return;
    }

    if (path_cache_registered_) {
        ResourceCache::s_lock.lock();
        ResourceCache::s_resources.erase(resolved_cache_key_);
        ResourceCache::s_lock.unlock();
    }

    path_cache_ = path;
    resolved_cache_key_.clear();
    path_cache_registered_ = false;
    MarkChanged();
}

void Resource::SetName(const std::string &name) {
    if (name_ == name) {
        return;
    }
    name_ = name;
    MarkChanged();
}

std::string Resource::GetName() const {
    return name_;
}

void Resource::SetUniqueId(const std::string &unique_id) {
    if (unique_id_ == unique_id) {
        return;
    }
    unique_id_ = unique_id;
    MarkChanged();
}

std::string Resource::GetUniqueId() const {
    return unique_id_;
}

std::string Resource::GenerateResourceUniqueId() {
    int length = 5;

    static constexpr const char* chrs = "0123456789"
                                        "abcdefghijklmnopqrstuvwxyz"
                                        "ABCDEFGHIJKLMNOPQRSTUVWXYZ";

    static std::mutex random_mutex;
    static std::mt19937 generator{std::random_device{}()};
    static std::uniform_int_distribution<int> pick(0, 61);

    std::string s;
    s.reserve(length);

    std::lock_guard<std::mutex> lock(random_mutex);
    while (length--) {
        s += chrs[pick(generator)];
    }
    return s;
}


bool Resource::IsResourceFile(std::string_view path) {
    // "::" means property name
    return path.starts_with("res://") && path.find("::") == std::string_view::npos;
}

void Resource::ReloadFromFile() {
    const auto path = resolved_cache_key_.empty() ? GetPath() : resolved_cache_key_;

    ERR_FAIL_COND(!IsResourceFile(path));

    Ref<Resource> resource = ResourceLoader::Load(path, GetClassStringName().data(), ResourceFormatLoader::CacheMode::Ignore);

    ERR_FAIL_COND(!resource.IsValid());

    CopyFrom(resource);
}

void Resource::ResetState() {

}

bool Resource::CopyFrom(const Ref<Resource> &resource) {
    ERR_FAIL_COND_V_MSG(!resource.IsValid(), false, "Input resource is invalid");
    ERR_FAIL_COND_V_MSG(GetClassStringName() != resource->GetClassStringName(), false,
                        fmt::format("Input resource's type:{} is not same as this type: {}", resource->GetClassStringName(),
                        GetClassStringName()));

    ResetState(); //may want to reset state

    for (const auto& prop : resource->get_type().get_properties()) {
        if (prop.is_readonly()) {
            continue;
        }
        PropertyInfo property_info;
        auto meta_data = prop.get_metadata(PROPERTY_INFO_KEY);
        if (meta_data.is_valid()) {
            property_info = meta_data.get_value<PropertyInfo>();
        }
        USING_ENUM_BITWISE_OPERATORS;
        if (!(bool)(property_info.usage & PropertyUsageFlags::Storage)) {
            continue;
        }
        std::string prop_name = prop.get_name().data();
        if (prop_name == "resource_path") {
            continue; //do not change path
        }
        Set(prop_name, resource->Get(prop_name));
    }
    MarkChanged();
    return true;
}

RID Resource::GetRid() const {
    return {};
}

std::uint64_t Resource::GetRevision() const noexcept {
    return revision_.load(std::memory_order_relaxed);
}

void Resource::MarkChanged() noexcept {
    revision_.fetch_add(1, std::memory_order_relaxed);
}


std::unordered_map<std::string, Resource*> ResourceCache::s_resources;
std::recursive_mutex ResourceCache::s_lock;

std::string ResourceCache::ResolveKey(const std::string& path) {
    if (path.empty()) {
        return {};
    }
    std::string resolved = path;
    if (ProjectSettings::HasInstance()) {
        const auto* settings = ProjectSettings::GetInstance();
        resolved = settings->GlobalizePath(settings->LocalizePath(path));
    }
    // Preserve non-file schemes, but canonicalize real file identities (including
    // aliases through symlinks). Subresource suffixes remain part of the key.
    if (resolved.find("://") != std::string::npos) {
        return resolved;
    }
    const auto separator = resolved.find("::");
    const auto filename = resolved.substr(0, separator);
    std::error_code error;
    const auto canonical = std::filesystem::weakly_canonical(
        std::filesystem::absolute(filename, error), error);
    if (error) {
        return resolved;
    }
    return canonical.string() + (separator == std::string::npos ? "" : resolved.substr(separator));
}

bool ResourceCache::Has(const std::string &path) {
    return GetRef(path).IsValid();
}

Ref<Resource> ResourceCache::GetRef(const std::string &path) {
    const std::string key = ResolveKey(path);
    std::lock_guard lock(s_lock);
    auto it = s_resources.find(key);
    if (it == s_resources.end()) {
        return {};
    }
    if (it->second->GetReferenceCount() == 0) {
        // Destruction removes the entry using the identity captured on load,
        // regardless of whichever project happens to be active at destruction.
        it->second->path_cache_registered_ = false;
        s_resources.erase(it);
        return {};
    }
    return Ref<Resource>(it->second);
}

void ResourceCache::RemapPathPrefix(const std::string& from_path, const std::string& to_path) {
    if (from_path.empty() || to_path.empty() || from_path == to_path) {
        return;
    }

    auto trim_trailing_slash = [](std::string value) {
        while (value.size() > 1 && value.back() == '/' && value != "res://") {
            value.pop_back();
        }
        return value;
    };

    const std::string from_key = trim_trailing_slash(ResolveKey(from_path));
    const std::string to_base = trim_trailing_slash(to_path);
    if (from_key.empty()) {
        return;
    }

    std::vector<std::pair<Ref<Resource>, std::string>> updates;
    {
        std::lock_guard lock(s_lock);
        for (auto it = s_resources.begin(); it != s_resources.end();) {
            Resource* resource = it->second;
            if (resource == nullptr || resource->GetReferenceCount() == 0) {
                if (resource != nullptr) {
                    resource->path_cache_registered_ = false;
                }
                it = s_resources.erase(it);
                continue;
            }
            const std::string& key = it->first;
            if (key == from_key) {
                updates.emplace_back(Ref<Resource>(resource), to_base);
            } else if (key.size() > from_key.size() + 1 &&
                       key.compare(0, from_key.size(), from_key) == 0 &&
                       key[from_key.size()] == ':' && key[from_key.size() + 1] == ':') {
                updates.emplace_back(Ref<Resource>(resource), to_base + key.substr(from_key.size()));
            } else if (key.size() > from_key.size() &&
                       key.compare(0, from_key.size(), from_key) == 0 &&
                       key[from_key.size()] == '/') {
                updates.emplace_back(Ref<Resource>(resource), to_base + key.substr(from_key.size()));
            }
            ++it;
        }
    }

    for (auto& [resource, new_path] : updates) {
        if (resource.IsValid()) {
            resource->SetPath(new_path, true);
        }
    }
}

void ResourceCache::Clear() {
    if (!s_resources.empty()) {
        LOG_ERROR("Resources still in use at exit");
#ifdef NDEBUG
#else
        for (const auto& [path, resource]: s_resources) {
            LOG_TRACE("Resource:{} with path:{} is still in use", path, resource->GetClassStringName());
        }
#endif
    }

    s_resources.clear();
}


}

GOBOT_REGISTRATION {
    Class_<Resource>("Resource")
        .constructor()(CtorAsRawPtr)
        .property("resource_name", &Resource::GetName, &Resource::SetName)
        .property("resource_path", &Resource::GetPath, &Resource::SetPathNotTakeOver);

    gobot::Type::register_wrapper_converter_for_base_classes<Ref<Resource>, Ref<RefCounted>>();

};
