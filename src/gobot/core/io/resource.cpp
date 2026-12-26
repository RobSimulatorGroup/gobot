/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-11-20
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/core/io/resource.hpp"
#include "gobot/core/io/resource_loader.hpp"
#include "gobot/core/color.hpp"
#include "gobot/core/config/project_setting.hpp"
#include "gobot/core/math/matrix.hpp"
#include "gobot/log.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/error_macros.hpp"


#include <algorithm>
#include <mutex>
#include <random>

namespace gobot {

namespace {

constexpr auto kRuntimeOwnedPropertySetters = "RUNTIME_OWNED_PROPERTY_SETTERS";

thread_local Resource::ResourceCloneContext* s_active_clone_context = nullptr;

class ScopedActiveCloneContext {
public:
    explicit ScopedActiveCloneContext(Resource::ResourceCloneContext* context)
        : previous_(s_active_clone_context) {
        s_active_clone_context = context;
    }

    ~ScopedActiveCloneContext() {
        s_active_clone_context = previous_;
    }

private:
    Resource::ResourceCloneContext* previous_{nullptr};
};

class ScopedCloneActiveResource {
public:
    ScopedCloneActiveResource(Resource::ResourceCloneContext& context, const Resource* resource)
        : context_(context),
          resource_(resource),
          inserted_(resource != nullptr && context.active_stack.insert(resource).second) {}

    ~ScopedCloneActiveResource() {
        if (inserted_) {
            context_.active_stack.erase(resource_);
        }
    }

private:
    Resource::ResourceCloneContext& context_;
    const Resource* resource_{nullptr};
    bool inserted_{false};
};

class ScopedCloneDispatchTarget {
public:
    ScopedCloneDispatchTarget(Resource::ResourceCloneContext& context, const Resource* target)
        : context_(context),
          previous_(context.dispatching_clone_for) {
        context_.dispatching_clone_for = target;
    }

    ~ScopedCloneDispatchTarget() {
        context_.dispatching_clone_for = previous_;
    }

private:
    Resource::ResourceCloneContext& context_;
    const Resource* previous_{nullptr};
};

struct RuntimeIsolationBaseCloneDispatch {
    const Resource* target{nullptr};
    Resource::ResourceCloneMap* visited{nullptr};
    std::unordered_set<ObjectID>* out_created_ids{nullptr};
    bool handled{false};
};

struct RuntimeIsolationState {
    std::unordered_set<const Resource*> active_stack;
    bool cycle_detected{false};
    RuntimeIsolationBaseCloneDispatch* base_clone_dispatch{nullptr};
};

thread_local RuntimeIsolationState* s_active_runtime_isolation = nullptr;

class ScopedRuntimeIsolationBaseCloneDispatch {
public:
    ScopedRuntimeIsolationBaseCloneDispatch(RuntimeIsolationState* state,
                                            RuntimeIsolationBaseCloneDispatch* dispatch)
        : state_(state),
          previous_(state != nullptr ? state->base_clone_dispatch : nullptr) {
        if (state_ != nullptr) {
            state_->base_clone_dispatch = dispatch;
        }
    }

    ~ScopedRuntimeIsolationBaseCloneDispatch() {
        if (state_ != nullptr) {
            state_->base_clone_dispatch = previous_;
        }
    }

private:
    RuntimeIsolationState* state_{nullptr};
    RuntimeIsolationBaseCloneDispatch* previous_{nullptr};
};

class ScopedRuntimeIsolationState {
public:
    explicit ScopedRuntimeIsolationState(RuntimeIsolationState* state)
        : previous_(s_active_runtime_isolation) {
        s_active_runtime_isolation = state;
    }

    ~ScopedRuntimeIsolationState() {
        s_active_runtime_isolation = previous_;
    }

private:
    RuntimeIsolationState* previous_{nullptr};
};

class ScopedRuntimeIsolationResource {
public:
    ScopedRuntimeIsolationResource(RuntimeIsolationState* state, const Resource* resource)
        : state_(state),
          resource_(resource),
          inserted_(state != nullptr && resource != nullptr && state->active_stack.insert(resource).second) {}

    ~ScopedRuntimeIsolationResource() {
        if (inserted_) {
            state_->active_stack.erase(resource_);
        }
    }

private:
    RuntimeIsolationState* state_{nullptr};
    const Resource* resource_{nullptr};
    bool inserted_{false};
};

const Resource* ExtractResourcePointer(const Variant& value) {
    if (!value.is_valid()) {
        return nullptr;
    }
    const Type type = value.get_type();
    if (!type.is_valid() || type.get_wrapper_holder_type() != WrapperHolderType::Ref) {
        return nullptr;
    }
    bool ok = false;
    const Ref<Resource> res = value.convert<Ref<Resource>>(&ok);
    return (ok && res.IsValid()) ? res.Get() : nullptr;
}

bool VariantRuntimeValueEqual(const Variant& lhs, const Variant& rhs) {
    if (!lhs.is_valid() || !rhs.is_valid()) {
        return false;
    }
    const Type type = lhs.get_type();
    if (!type.is_valid() || type != rhs.get_type()) {
        return false;
    }
    if (type.is_arithmetic() || type.is_enumeration() || type == Type::get<std::string>()) {
        return lhs == rhs;
    }
    if (type == Type::get<Color>()) {
        const Color a = lhs.get_value<Color>();
        const Color b = rhs.get_value<Color>();
        return a.red() == b.red() &&
               a.green() == b.green() &&
               a.blue() == b.blue() &&
               a.alpha() == b.alpha();
    }
    if (type == Type::get<Vector2>()) {
        return lhs.get_value<Vector2>() == rhs.get_value<Vector2>();
    }
    if (type == Type::get<Vector3>()) {
        return lhs.get_value<Vector3>() == rhs.get_value<Vector3>();
    }
    if (type == Type::get<Vector4>()) {
        return lhs.get_value<Vector4>() == rhs.get_value<Vector4>();
    }
    if constexpr (!std::is_same_v<RealType, float>) {
        if (type == Type::get<Vector2f>()) {
            return lhs.get_value<Vector2f>() == rhs.get_value<Vector2f>();
        }
        if (type == Type::get<Vector3f>()) {
            return lhs.get_value<Vector3f>() == rhs.get_value<Vector3f>();
        }
        if (type == Type::get<Vector4f>()) {
            return lhs.get_value<Vector4f>() == rhs.get_value<Vector4f>();
        }
    }
    return false;
}

Ref<Resource> CloneSubResourceDispatch(const Resource* source,
                                       bool copy_subresource,
                                       Resource::ResourceCloneContext& context) {
    if (source == nullptr) {
        return {};
    }
    if (context.active_stack.contains(source)) {
        LOG_ERROR("Cyclic Ref<Resource> ownership detected while cloning '{}'.",
                  source->GetClassStringName());
        return {};
    }
    if (const auto existing = context.visited.find(source); existing != context.visited.end()) {
        return existing->second;
    }

    Ref<Resource> cloned;
    {
        ScopedCloneActiveResource active_entry(context, source);
        ScopedCloneDispatchTarget dispatch_target(context, source);
        cloned = source->Clone(copy_subresource);
    }
    if (!cloned.IsValid()) {
        context.visited.erase(source);
        return {};
    }
    context.visited.insert_or_assign(source, cloned);
    return cloned;
}

} // namespace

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
    if (s_active_clone_context != nullptr) {
        ResourceCloneContext& context = *s_active_clone_context;
        if (context.dispatching_clone_for == this) {
            // Re-entered via CloneSubResourceDispatch -> source->Clone() (either directly or
            // through a subclass Clone() calling Resource::Clone()). Clear dispatching_clone_for
            // so any nested self-clone inside CloneWithVisited is caught as a cycle.
            ScopedCloneDispatchTarget clear_dispatch(context, nullptr);
            return CloneWithVisited(copy_subresource, context);
        }

        // Direct nested call (e.g. a custom Clone() calling child->Clone() directly).
        if (context.active_stack.contains(this)) {
            LOG_ERROR("Cyclic Ref<Resource> ownership detected while cloning '{}'.",
                      GetClassStringName());
            return {};
        }
        if (const auto existing = context.visited.find(this); existing != context.visited.end()) {
            return existing->second;
        }
        Ref<Resource> cloned;
        {
            ScopedCloneActiveResource active_entry(context, this);
            ScopedCloneDispatchTarget clear_dispatch(context, nullptr);
            cloned = CloneWithVisited(copy_subresource, context);
        }
        if (!cloned.IsValid()) {
            context.visited.erase(this);
            return {};
        }
        context.visited.insert_or_assign(this, cloned);
        return cloned;
    }

    // Top-level Clone() entry (directly on Resource or as a base call from a subclass Clone()).
    ResourceCloneContext context;
    Ref<Resource> cloned;
    {
        ScopedActiveCloneContext active_scope(&context);
        ScopedCloneActiveResource active_entry(context, this);
        cloned = CloneWithVisited(copy_subresource, context);
    }
    if (!cloned.IsValid()) {
        context.visited.clear();
        return {};
    }
    return cloned;
}

Ref<Resource> Resource::CloneCollectingCreatedIds(
        bool copy_subresource,
        std::unordered_set<ObjectID>* out_created_ids) const {
    if (s_active_clone_context != nullptr) {
        Ref<Resource> cloned = CloneSubResourceDispatch(this, copy_subresource, *s_active_clone_context);
        if (cloned.IsValid() && out_created_ids != nullptr && cloned.Get() != this) {
            out_created_ids->insert(cloned->GetInstanceId());
        }
        return cloned;
    }

    ResourceCloneContext context;
    Ref<Resource> cloned;
    {
        ScopedActiveCloneContext active_scope(&context);
        cloned = CloneSubResourceDispatch(this, copy_subresource, context);
    }
    if (!cloned.IsValid()) {
        context.visited.clear();
        return {};
    }
    // Prune any unreachable entries from context.visited (e.g. sub-resources cloned for a skipped
    // proxy alias property) so out_created_ids only records live resources owned by `cloned`.
    bool pruned = true;
    while (pruned) {
        pruned = false;
        for (auto it = context.visited.begin(); it != context.visited.end(); ) {
            if (!it->second.IsValid() ||
                (it->second.Get() != cloned.Get() && it->second.UseCount() <= 1)) {
                it = context.visited.erase(it);
                pruned = true;
            } else {
                ++it;
            }
        }
    }
    if (out_created_ids != nullptr) {
        for (const auto& [src, dst] : context.visited) {
            if (dst.IsValid() && dst.Get() != src) {
                out_created_ids->insert(dst->GetInstanceId());
            }
        }
    }
    return cloned;
}

bool Resource::IsRuntimePropertyReadOnly(const std::string& property_name) const {
    return runtime_readonly_properties_.contains(property_name);
}

MetaData RuntimeOwnedPropertySetters() {
    return rttr::metadata(kRuntimeOwnedPropertySetters, true);
}

bool Resource::CanWriteRuntimeProperty(const Property& property) const {
    if (!property.is_valid() || property.is_readonly() ||
        IsRuntimePropertyReadOnly(property.get_name().to_string())) {
        return false;
    }
    const auto declares_owned_setters = [](const auto& reflected) {
        const Variant metadata = reflected.get_metadata(kRuntimeOwnedPropertySetters);
        return metadata.template is_type<bool>() && metadata.template get_value<bool>();
    };
    return declares_owned_setters(property) || declares_owned_setters(property.get_declaring_type());
}

void Resource::MarkRuntimePropertyReadOnly(std::string property_name) {
    if (!property_name.empty()) {
        runtime_readonly_properties_.insert(std::move(property_name));
    }
}

bool Resource::IsRuntimeIsolationAborted() {
    return s_active_runtime_isolation != nullptr && s_active_runtime_isolation->cycle_detected;
}

Ref<Resource> Resource::IsolateForRuntimeScene(std::unordered_set<ObjectID>* out_created_ids) const {
    ResourceCloneMap visited;
    std::unordered_set<ObjectID> local_created_ids;
    std::unordered_set<ObjectID>* target_ids = out_created_ids != nullptr ? &local_created_ids : nullptr;

    RuntimeIsolationState state;
    Ref<Resource> isolated;
    {
        ScopedRuntimeIsolationState scope(&state);
        ScopedRuntimeIsolationResource active_entry(&state, this);
        isolated = IsolateForRuntimeSceneWithVisited(visited, target_ids);
    }
    if (state.cycle_detected || !isolated.IsValid()) {
        return {};
    }
    // Prune unreachable entries from visited (e.g. sub-resources speculatively isolated for a
    // skipped proxy alias property) and drop their IDs from local_created_ids so out_created_ids
    // only records live runtime-owned resources attached to `isolated`.
    bool pruned = true;
    while (pruned) {
        pruned = false;
        for (auto it = visited.begin(); it != visited.end(); ) {
            if (!it->second.IsValid() ||
                (it->second.Get() != isolated.Get() && it->second.UseCount() <= 1)) {
                if (it->second.IsValid()) {
                    local_created_ids.erase(it->second->GetInstanceId());
                }
                it = visited.erase(it);
                pruned = true;
            } else {
                ++it;
            }
        }
    }
    if (out_created_ids != nullptr) {
        out_created_ids->insert(local_created_ids.begin(), local_created_ids.end());
    }
    return isolated;
}

Ref<Resource> Resource::IsolateSubResourceForRuntimeScene(
        const Ref<Resource>& sub_resource,
        ResourceCloneMap& visited,
        std::unordered_set<ObjectID>* out_created_ids) {
    if (!sub_resource.IsValid()) {
        return {};
    }
    if (s_active_runtime_isolation != nullptr) {
        if (s_active_runtime_isolation->cycle_detected) {
            return {};
        }
        if (s_active_runtime_isolation->active_stack.contains(sub_resource.Get())) {
            s_active_runtime_isolation->cycle_detected = true;
            LOG_ERROR("Cyclic Ref<Resource> ownership detected while isolating '{}' for runtime scene.",
                      sub_resource->GetClassStringName());
            return {};
        }
    }
    if (const auto existing = visited.find(sub_resource.Get()); existing != visited.end()) {
        return existing->second;
    }
    ScopedRuntimeIsolationResource active_entry(s_active_runtime_isolation, sub_resource.Get());
    Ref<Resource> isolated = sub_resource->IsolateForRuntimeSceneWithVisited(visited, out_created_ids);
    if (IsRuntimeIsolationAborted()) {
        return {};
    }
    return isolated;
}

Ref<Resource> Resource::IsolateForRuntimeSceneWithVisited(
        ResourceCloneMap& visited,
        std::unordered_set<ObjectID>* out_created_ids) const {
    if (IsRuntimeIsolationAborted()) {
        return {};
    }
    if (const auto existing = visited.find(this); existing != visited.end()) {
        return existing->second;
    }
    if (!ShouldCloneForRuntimeScene()) {
        return {};
    }

    RuntimeIsolationBaseCloneDispatch dispatch{this, &visited, out_created_ids, false};
    Ref<Resource> cloned;
    {
        ScopedRuntimeIsolationBaseCloneDispatch dispatch_scope(s_active_runtime_isolation, &dispatch);
        cloned = Clone(false);
    }
    if (IsRuntimeIsolationAborted() || !cloned.IsValid()) {
        return {};
    }

    // When Clone(false) delegated to Resource::Clone(false) (dispatch.handled == true),
    // CopyStoragePropertiesForRuntimeIsolation() already populated a fresh clone, isolated
    // every reflected sub-resource known to be owned by that clone, and marked any proxy
    // properties aliasing uncloned shared holders as runtime-read-only.
    // When a subclass implements Clone(false) independently (!dispatch.handled), we cannot prove
    // whether a reflected property is owned by `cloned` or proxies a hidden shared holder, so we
    // never trial-write setters onto `cloned` and conservatively mark its reflected properties
    // runtime-read-only. Subclasses with independent Clone(false) or hidden holders must override
    // IsolateForRuntimeSceneWithVisited() explicitly.
    if (!dispatch.handled && cloned.Get() != this) {
        const Type cloned_type = cloned->GetType();
        for (const auto& prop : cloned_type.get_properties()) {
            if (prop.is_readonly()) {
                continue;
            }
            const std::string prop_name = prop.get_name().to_string();
            if (prop_name == "resource_path" || prop_name == "resource_name" ||
                prop_name == "script" || prop_name == "scene_instance") {
                continue;
            }
            cloned->MarkRuntimePropertyReadOnly(prop_name);
        }
    }
    visited.emplace(this, cloned);
    if (out_created_ids != nullptr && cloned.Get() != this) {
        out_created_ids->insert(cloned->GetInstanceId());
    }
    return cloned;
}

Ref<Resource> Resource::CloneSubResource(const Ref<Resource>& sub_resource,
                                         bool copy_subresource,
                                         ResourceCloneContext& context) {
    return CloneSubResourceDispatch(sub_resource.Get(), copy_subresource, context);
}

bool Resource::CopyStoragePropertiesForClone(
        Resource* target,
        bool copy_subresource,
        ResourceCloneContext& context,
        const std::unordered_set<std::string>& skip_properties) const {
    if (target == nullptr) {
        return false;
    }

    struct PreparedProperty {
        std::string name;
        Variant value;
        Variant initial_value;
        bool is_ref{false};
        bool was_cloned{false};
        bool require_set_success{false};
        bool attempted_pass1_set{false};
        bool skip_proxy_write{false};
        const Resource* source_ptr{nullptr};
        const Resource* target_ptr{nullptr};
        const Resource* initial_ptr{nullptr};
        const Resource* after_pass1_set_ptr{nullptr};
    };

    std::vector<PreparedProperty> prepared;
    const Type type = GetType();
    for (const auto& prop : type.get_properties()) {
        if (prop.is_readonly()) {
            continue;
        }
        PropertyInfo property_info;
        if (const Variant meta_data = prop.get_metadata(PROPERTY_INFO_KEY); meta_data.is_valid()) {
            property_info = meta_data.get_value<PropertyInfo>();
        }
        USING_ENUM_BITWISE_OPERATORS;
        if (!static_cast<bool>(property_info.usage & PropertyUsageFlags::Storage)) {
            continue;
        }
        const std::string prop_name = prop.get_name().to_string();
        if (prop_name == "resource_path" || prop_name == "resource_name" ||
            skip_properties.contains(prop_name)) {
            continue;
        }
        Variant p = Get(prop_name);
        if (p.is_valid() && p.get_type().get_wrapper_holder_type() == WrapperHolderType::Ref) {
            const bool not_shared = static_cast<bool>(property_info.usage & PropertyUsageFlags::NotSharedOnClone);
            if (!p.can_convert<Ref<Resource>>()) {
                LOG_ERROR("prop:{} cannot convert to Ref<Resource>", prop_name);
                continue;
            }
            Ref<Resource> sr = p.convert<Ref<Resource>>();
            const Resource* source_ptr = sr.Get();
            const Resource* initial_ptr = ExtractResourcePointer(target->Get(prop_name));
            if (!sr.IsValid()) {
                prepared.push_back({
                        prop_name,
                        std::move(p),
                        {},
                        true,
                        false,
                        false,
                        false,
                        false,
                        nullptr,
                        nullptr,
                        initial_ptr,
                        nullptr});
            } else if (copy_subresource || not_shared) {
                const bool clone_child = not_shared || sr->IsBuiltIn() || sr->ShouldCloneForRuntimeScene();
                if (clone_child) {
                    Ref<Resource> cloned_sr = CloneSubResource(sr, copy_subresource, context);
                    if (!cloned_sr.IsValid()) {
                        LOG_ERROR("Failed to clone sub-resource '{}' (type '{}') while cloning '{}'.",
                                  prop_name,
                                  sr->GetClassStringName(),
                                  GetClassStringName());
                        return false;
                    }
                    Variant cloned_var(cloned_sr);
                    const Type prop_type = prop.get_type();
                    if (cloned_var.get_type() != prop_type && !cloned_var.convert(prop_type)) {
                        LOG_ERROR("Failed to convert cloned sub-resource '{}' to type '{}' while cloning '{}'.",
                                  prop_name,
                                  prop_type.get_name().data(),
                                  GetClassStringName());
                        return false;
                    }
                    bool dst_ok = false;
                    const Ref<Resource> converted_res = cloned_var.convert<Ref<Resource>>(&dst_ok);
                    if (!dst_ok || !converted_res.IsValid()) {
                        LOG_ERROR("Cloned sub-resource '{}' is incompatible with property type '{}' while cloning '{}'.",
                                  prop_name,
                                  prop_type.get_name().data(),
                                  GetClassStringName());
                        return false;
                    }
                    prepared.push_back({
                            prop_name,
                            std::move(cloned_var),
                            {},
                            true,
                            converted_res.Get() != source_ptr,
                            true,
                            false,
                            false,
                            source_ptr,
                            converted_res.Get(),
                            initial_ptr,
                            nullptr});
                } else {
                    prepared.push_back({
                            prop_name,
                            std::move(p),
                            {},
                            true,
                            false,
                            false,
                            false,
                            false,
                            source_ptr,
                            source_ptr,
                            initial_ptr,
                            nullptr});
                }
            } else {
                prepared.push_back({
                        prop_name,
                        std::move(p),
                        {},
                        true,
                        false,
                        false,
                        false,
                        false,
                        source_ptr,
                        source_ptr,
                        initial_ptr,
                        nullptr});
            }
        } else {
            prepared.push_back({
                    prop_name,
                    std::move(p),
                    target->Get(prop_name),
                    false,
                    false,
                    false,
                    false,
                    false,
                    nullptr,
                    nullptr,
                    nullptr,
                    nullptr});
        }
    }

    // Local Phase 2: all child clones succeeded (and cycles were rejected via active_stack).
    // Apply uncloned Ref<Resource> properties first so any proxy property aliasing an uncloned
    // shared holder observes the populated holder regardless of RTTR registration order.
    for (auto& entry : prepared) {
        if (!entry.is_ref || entry.was_cloned) {
            continue;
        }
        const Resource* current_ptr = ExtractResourcePointer(target->Get(entry.name));
        if (current_ptr == entry.target_ptr) {
            if (entry.source_ptr != nullptr && current_ptr != entry.initial_ptr) {
                target->MarkRuntimePropertyReadOnly(entry.name);
            }
            continue;
        }
        const bool set_ok = target->Set(entry.name, entry.value);
        if (entry.require_set_success && !set_ok) {
            return false;
        }
        entry.attempted_pass1_set = true;
        entry.after_pass1_set_ptr = ExtractResourcePointer(target->Get(entry.name));
    }

    // Immediately after Pass 1 (before Pass 2 writes any owned/cloned properties), identify
    // every property whose value changed solely due to assigning uncloned shared holders.
    for (auto& entry : prepared) {
        if (entry.is_ref && !entry.was_cloned) {
            if (entry.attempted_pass1_set &&
                entry.source_ptr != nullptr &&
                entry.after_pass1_set_ptr != entry.target_ptr) {
                const Resource* now_ptr = ExtractResourcePointer(target->Get(entry.name));
                if (now_ptr == entry.target_ptr && now_ptr != entry.after_pass1_set_ptr) {
                    target->MarkRuntimePropertyReadOnly(entry.name);
                }
            }
            continue;
        }
        if (entry.is_ref) {
            const Resource* current_ptr = ExtractResourcePointer(target->Get(entry.name));
            if (entry.source_ptr != nullptr &&
                current_ptr == entry.source_ptr &&
                current_ptr != entry.initial_ptr) {
                entry.skip_proxy_write = true;
                target->MarkRuntimePropertyReadOnly(entry.name);
            }
        } else {
            const Variant current_val = target->Get(entry.name);
            if (VariantRuntimeValueEqual(current_val, entry.value) &&
                !VariantRuntimeValueEqual(current_val, entry.initial_value)) {
                entry.skip_proxy_write = true;
                target->MarkRuntimePropertyReadOnly(entry.name);
            }
        }
    }

    for (auto& entry : prepared) {
        if (entry.is_ref && !entry.was_cloned) {
            continue;
        }
        if (entry.skip_proxy_write) {
            if (entry.is_ref) {
                LOG_WARN("Skipping cloned sub-resource write to proxy property '{}' on '{}' to avoid mutating an uncloned shared sub-resource.",
                         entry.name,
                         GetClassStringName());
            }
            continue;
        }
        if (entry.is_ref) {
            const Resource* current_ptr = ExtractResourcePointer(target->Get(entry.name));
            if (current_ptr == entry.target_ptr) {
                continue;
            }
            if (entry.was_cloned &&
                entry.source_ptr != nullptr &&
                current_ptr == entry.source_ptr &&
                current_ptr != entry.initial_ptr) {
                target->MarkRuntimePropertyReadOnly(entry.name);
                LOG_WARN("Skipping cloned sub-resource write to proxy property '{}' on '{}' to avoid mutating an uncloned shared sub-resource.",
                         entry.name,
                         GetClassStringName());
                continue;
            }
            const bool set_ok = target->Set(entry.name, entry.value);
            if (entry.require_set_success && !set_ok) {
                return false;
            }
        } else {
            const Variant current_val = target->Get(entry.name);
            if (VariantRuntimeValueEqual(current_val, entry.value)) {
                continue;
            }
            target->Set(entry.name, entry.value);
        }
    }

    return true;
}

void Resource::CopyStoragePropertiesForRuntimeIsolation(
        Resource* target,
        ResourceCloneMap& visited,
        std::unordered_set<ObjectID>* out_created_ids,
        const std::unordered_set<std::string>& skip_properties) const {
    if (target == nullptr) {
        return;
    }

    struct PreparedRuntimeProperty {
        std::string name;
        Variant value;
        Variant initial_value;
        bool is_ref{false};
        bool was_isolated{false};
        bool attempted_pass1_set{false};
        bool skip_proxy_write{false};
        const Resource* source_ptr{nullptr};
        const Resource* target_ptr{nullptr};
        const Resource* initial_ptr{nullptr};
        const Resource* after_pass1_set_ptr{nullptr};
    };

    std::vector<PreparedRuntimeProperty> prepared;
    const Type type = GetType();
    for (const auto& prop : type.get_properties()) {
        if (prop.is_readonly()) {
            continue;
        }
        PropertyInfo property_info;
        if (const Variant meta = prop.get_metadata(PROPERTY_INFO_KEY); meta.is_valid()) {
            property_info = meta.get_value<PropertyInfo>();
        }
        USING_ENUM_BITWISE_OPERATORS;
        if (!static_cast<bool>(property_info.usage & PropertyUsageFlags::Storage)) {
            continue;
        }
        const std::string prop_name = prop.get_name().to_string();
        if (prop_name == "resource_path" || prop_name == "resource_name" ||
            prop_name == "script" || prop_name == "scene_instance" ||
            skip_properties.contains(prop_name)) {
            continue;
        }
        Variant current = Get(prop_name);
        const Type prop_type = prop.get_type();
        if (current.is_valid() &&
            prop_type.is_valid() &&
            prop_type.get_wrapper_holder_type() == WrapperHolderType::Ref &&
            current.can_convert<Ref<Resource>>()) {
            const Ref<Resource> sub_res = current.convert<Ref<Resource>>();
            const Resource* source_ptr = sub_res.Get();
            const Resource* initial_ptr = ExtractResourcePointer(target->Get(prop_name));
            if (sub_res.IsValid()) {
                Ref<Resource> isolated_sub =
                        IsolateSubResourceForRuntimeScene(sub_res, visited, out_created_ids);
                if (IsRuntimeIsolationAborted()) {
                    return;
                }
                if (isolated_sub.IsValid()) {
                    Variant isolated_var(isolated_sub);
                    if (isolated_var.get_type() == prop_type || isolated_var.convert(prop_type)) {
                        bool dst_ok = false;
                        const Ref<Resource> converted_res = isolated_var.convert<Ref<Resource>>(&dst_ok);
                        if (dst_ok && converted_res.IsValid()) {
                            prepared.push_back({
                                    prop_name,
                                    std::move(isolated_var),
                                    {},
                                    true,
                                    converted_res.Get() != source_ptr,
                                    false,
                                    false,
                                    source_ptr,
                                    converted_res.Get(),
                                    initial_ptr,
                                    nullptr});
                            continue;
                        }
                    }
                }
            }
            prepared.push_back({
                    prop_name,
                    std::move(current),
                    {},
                    true,
                    false,
                    false,
                    false,
                    source_ptr,
                    source_ptr,
                    initial_ptr,
                    nullptr});
            continue;
        }
        prepared.push_back({
                prop_name,
                std::move(current),
                target->Get(prop_name),
                false,
                false,
                false,
                false,
                nullptr,
                nullptr,
                nullptr,
                nullptr});
    }

    // Apply uncloned Ref<Resource> properties first so any proxy property aliasing an uncloned
    // shared holder observes the populated holder regardless of RTTR registration order.
    for (auto& entry : prepared) {
        if (!entry.is_ref || entry.was_isolated) {
            continue;
        }
        const Resource* current_ptr = ExtractResourcePointer(target->Get(entry.name));
        if (current_ptr == entry.target_ptr) {
            if (entry.source_ptr != nullptr && current_ptr != entry.initial_ptr) {
                target->MarkRuntimePropertyReadOnly(entry.name);
            }
            continue;
        }
        target->Set(entry.name, std::move(entry.value));
        entry.attempted_pass1_set = true;
        entry.after_pass1_set_ptr = ExtractResourcePointer(target->Get(entry.name));
    }

    // Immediately after Pass 1 (before Pass 2 writes any owned/isolated properties), mark every
    // property whose value changed solely due to assigning uncloned shared holders as
    // runtime-read-only so Play Inspector cannot mutate the shared holder through the proxy slot.
    for (auto& entry : prepared) {
        if (entry.is_ref && !entry.was_isolated) {
            if (entry.attempted_pass1_set &&
                entry.source_ptr != nullptr &&
                entry.after_pass1_set_ptr != entry.target_ptr) {
                const Resource* now_ptr = ExtractResourcePointer(target->Get(entry.name));
                if (now_ptr == entry.target_ptr && now_ptr != entry.after_pass1_set_ptr) {
                    target->MarkRuntimePropertyReadOnly(entry.name);
                }
            }
            continue;
        }
        if (entry.is_ref) {
            const Resource* current_ptr = ExtractResourcePointer(target->Get(entry.name));
            if (entry.source_ptr != nullptr &&
                current_ptr == entry.source_ptr &&
                current_ptr != entry.initial_ptr) {
                entry.skip_proxy_write = true;
                target->MarkRuntimePropertyReadOnly(entry.name);
            }
        } else {
            const Variant current_val = target->Get(entry.name);
            if (VariantRuntimeValueEqual(current_val, entry.value) &&
                !VariantRuntimeValueEqual(current_val, entry.initial_value)) {
                entry.skip_proxy_write = true;
                target->MarkRuntimePropertyReadOnly(entry.name);
            }
        }
    }

    for (auto& entry : prepared) {
        if (entry.is_ref && !entry.was_isolated) {
            continue;
        }
        if (entry.skip_proxy_write) {
            if (entry.is_ref) {
                LOG_WARN("Skipping isolated sub-resource write to proxy property '{}' on '{}' to avoid mutating an uncloned shared sub-resource.",
                         entry.name,
                         GetClassStringName());
            }
            continue;
        }
        if (entry.is_ref) {
            const Resource* current_ptr = ExtractResourcePointer(target->Get(entry.name));
            if (current_ptr == entry.target_ptr) {
                continue;
            }
            if (entry.was_isolated &&
                entry.source_ptr != nullptr &&
                current_ptr == entry.source_ptr &&
                current_ptr != entry.initial_ptr) {
                target->MarkRuntimePropertyReadOnly(entry.name);
                LOG_WARN("Skipping isolated sub-resource write to proxy property '{}' on '{}' to avoid mutating an uncloned shared sub-resource.",
                         entry.name,
                         GetClassStringName());
                continue;
            }
            target->Set(entry.name, std::move(entry.value));
        } else {
            const Variant current_val = target->Get(entry.name);
            if (VariantRuntimeValueEqual(current_val, entry.value)) {
                continue;
            }
            target->Set(entry.name, std::move(entry.value));
        }
    }
}

Ref<Resource> Resource::CloneWithVisited(bool copy_subresource, ResourceCloneContext& context) const {
    if (const auto existing = context.visited.find(this); existing != context.visited.end()) {
        return existing->second;
    }

    auto type = GetType();
    auto new_resource = type.create();
    ERR_FAIL_COND_V_MSG(!new_resource.is_valid() || !new_resource.can_convert<Resource*>(),
                        nullptr, fmt::format("Failed to Create new Resource: {}", GetClassStringName()));

    Ref<Resource> r(new_resource.convert<Resource*>());
    ERR_FAIL_COND_V_MSG(!r.IsValid(),
                        nullptr, fmt::format("Failed to construct cloned Resource: {}", GetClassStringName()));

    r->SetName(name_);
    r->SetUniqueId(GenerateResourceUniqueId());

    if (!copy_subresource &&
        s_active_runtime_isolation != nullptr &&
        s_active_runtime_isolation->base_clone_dispatch != nullptr &&
        s_active_runtime_isolation->base_clone_dispatch->target == this) {
        RuntimeIsolationBaseCloneDispatch* dispatch = s_active_runtime_isolation->base_clone_dispatch;
        dispatch->handled = true;
        ScopedRuntimeIsolationBaseCloneDispatch clear_dispatch(s_active_runtime_isolation, nullptr);
        ScopedActiveCloneContext suspend_clone_context(nullptr);
        CopyStoragePropertiesForRuntimeIsolation(
                r.Get(), *dispatch->visited, dispatch->out_created_ids);
        if (IsRuntimeIsolationAborted()) {
            return {};
        }
        context.visited.emplace(this, r);
        return r;
    }

    if (!CopyStoragePropertiesForClone(r.Get(), copy_subresource, context)) {
        return {};
    }

    context.visited.emplace(this, r);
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
    if (ResourceCache::IsBypassedOnCurrentThread()) {
        SetPathWithoutCache(path);
        return;
    }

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

namespace {
thread_local bool s_thread_bypass_resource_cache = false;
} // namespace

ResourceCache::ScopedBypass::ScopedBypass() noexcept
        : previous_(s_thread_bypass_resource_cache) {
    s_thread_bypass_resource_cache = true;
}

ResourceCache::ScopedBypass::~ScopedBypass() noexcept {
    s_thread_bypass_resource_cache = previous_;
}

bool ResourceCache::IsBypassedOnCurrentThread() noexcept {
    return s_thread_bypass_resource_cache;
}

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
    if (s_thread_bypass_resource_cache) {
        return {};
    }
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
        .property("resource_name", &Resource::GetName, &Resource::SetName)(RuntimeOwnedPropertySetters())
        .property("resource_path", &Resource::GetPath, &Resource::SetPathNotTakeOver);

    gobot::Type::register_wrapper_converter_for_base_classes<Ref<Resource>, Ref<RefCounted>>();

};
