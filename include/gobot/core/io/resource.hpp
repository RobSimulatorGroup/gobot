/*
 * Copyright(c) 2020-2022, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "gobot/core/ref_counted.hpp"
#include "gobot/core/object_id.hpp"
#include "gobot/core/rid.hpp"

namespace gobot {

class Node;

// Attach to a reflected property whose setter modifies only runtime-owned state,
// or to a resource type when this applies to all properties declared by that type.
GOBOT_EXPORT MetaData RuntimeOwnedPropertySetters();

class GOBOT_EXPORT Resource: public RefCounted {
    GOBCLASS(Resource, RefCounted)
public:
    Resource();

    ~Resource();

    // Take over will delete old resource cache, further attempts to load an overridden resource by path will instead return this resource
    // If the take_over is false and same path resource cache already existed, this operation will fail.
    virtual void SetPath(const std::string &path, bool take_over = false);

    std::string GetPath() const;

    [[nodiscard]] const std::string& GetResolvedPath() const { return resolved_cache_key_; }

    [[nodiscard]] bool IsCachedInResourceCache() const { return path_cache_registered_; }

    void SetPathWithoutCache(const std::string& path);

    void SetName(const std::string &p_name);

    std::string GetName() const;

    // Generate 5 characters string made up with 0-9|a-z|A-Z
    static std::string GenerateResourceUniqueId();

    void SetUniqueId(const std::string &unique_id);

    std::string GetUniqueId() const;

    virtual void ReloadFromFile();

    static bool IsResourceFile(std::string_view path);

    // for resources that use various amount of properties, either via _validate_property or _get_property_list, this function needs to be implemented to correctly clear state
    virtual void ResetState();

    bool CopyFrom(const Ref<Resource> &resource);

    void RegisterOwner(Object *owner);

    void UnregisterOwner(Object *owner);

    FORCE_INLINE bool IsBuiltIn() const { return path_cache_.empty() || path_cache_.find("::") != std::string::npos; }

    Ref<Resource> CloneForLocalScene(Node* for_scene);

    using ResourceCloneMap = std::unordered_map<const Resource*, Ref<Resource>>;

    struct ResourceCloneContext {
        ResourceCloneMap visited;
        std::unordered_set<const Resource*> active_stack;
        const Resource* dispatching_clone_for{nullptr};
    };

    // By default, sub-resources are shared between resource copies for efficiency.
    // If copy_subresource is false, a shallow copy is returned. Nested resources within subresources
    // are not duplicated unless marked PropertyUsageFlags::NotSharedOnClone.
    //
    // Cloning contract:
    // - Strong Ref<Resource> cycles (back-edges) are rejected because Ref<T> is reference-counted
    //   without a cycle collector; acyclic DAG sharing is preserved.
    // - Each resource completes its own child cloning and reflected storage property writes before
    //   returning from Resource::Clone() / CloneWithVisited(), so subclass Clone() overrides observe
    //   a fully populated clone and any subsequent mutations (reflected or non-reflected) are
    //   preserved identically across direct, nested, and ID-tracked cloning.
    // - Preferred subclass hook for custom state or non-reflected sub-resources: override
    //   CloneWithVisited(bool, ResourceCloneContext&), clone children via CloneSubResource(),
    //   and copy reflected storage via CopyStoragePropertiesForClone().
    // - Subclasses overriding Clone(bool) directly are also dispatched during nested cloning and
    //   CloneCollectingCreatedIds(); delegating to Resource::Clone(copy_subresource) participates
    //   in the active ResourceCloneContext (cycle rejection and acyclic DAG sharing).
    virtual Ref<Resource> Clone(bool copy_subresource = false) const;

    // Clones this resource (and optionally sub-resources) while recording every newly created
    // clone's ObjectID into out_created_ids. Uncloned shared/external sub-resources are omitted.
    [[nodiscard]] Ref<Resource> CloneCollectingCreatedIds(
            bool copy_subresource,
            std::unordered_set<ObjectID>* out_created_ids) const;

    // Lightweight mutable runtime resources (actuator configs, materials, physics materials,
    // primitive shapes, sensor noise models) opt into per-node cloning during Play Mode.
    [[nodiscard]] virtual bool ShouldCloneForRuntimeScene() const { return false; }

    // Creates a runtime-isolated copy for Play Mode when this resource itself is mutable or
    // owns mutable sub-resources (such as Mesh surface materials or collision shape meshes).
    // Returns null when the resource can remain shared as-is.
    //
    // Runtime isolation contract:
    // - Default Resource::IsolateForRuntimeSceneWithVisited() delegates through Clone(false).
    //   When Clone(false) uses Resource::Clone(false), owned reflected mutable sub-resources
    //   are isolated on a fresh instance via CopyStoragePropertiesForRuntimeIsolation() while
    //   proxy properties aliasing uncloned shared holders are skipped without calling their setters
    //   and marked runtime-read-only so Play Inspector cannot mutate the shared holder through them.
    // - When a subclass overrides Clone(bool) independently without delegating to Resource::Clone(),
    //   Resource never trial-writes reflected setters onto the clone to guess ownership, and marks
    //   unverified reflected properties on that clone runtime-read-only. Subclasses with independent
    //   Clone(false) or hidden non-reflected mutable holders must override
    //   IsolateForRuntimeSceneWithVisited() and isolate their owned sub-resources explicitly.
    [[nodiscard]] Ref<Resource> IsolateForRuntimeScene(
            std::unordered_set<ObjectID>* out_created_ids = nullptr) const;

    // Returns true when runtime isolation or cloning identified a slot as shared or unverified.
    [[nodiscard]] bool IsRuntimePropertyReadOnly(const std::string& property_name) const;

    // Requires declared setter ownership as well as a writable slot on the runtime clone.
    [[nodiscard]] bool CanWriteRuntimeProperty(const Property& property) const;

    virtual RID GetRid() const; // some resources may offer conversion to RID

    [[nodiscard]] std::uint64_t GetRevision() const noexcept;

protected:
    [[nodiscard]] virtual Ref<Resource> IsolateForRuntimeSceneWithVisited(
            ResourceCloneMap& visited,
            std::unordered_set<ObjectID>* out_created_ids) const;

    static Ref<Resource> IsolateSubResourceForRuntimeScene(
            const Ref<Resource>& sub_resource,
            ResourceCloneMap& visited,
            std::unordered_set<ObjectID>* out_created_ids);

    [[nodiscard]] static bool IsRuntimeIsolationAborted();

    virtual Ref<Resource> CloneWithVisited(bool copy_subresource, ResourceCloneContext& context) const;

    static Ref<Resource> CloneSubResource(const Ref<Resource>& sub_resource,
                                          bool copy_subresource,
                                          ResourceCloneContext& context);

    [[nodiscard]] bool CopyStoragePropertiesForClone(
            Resource* target,
            bool copy_subresource,
            ResourceCloneContext& context,
            const std::unordered_set<std::string>& skip_properties = {}) const;

    void CopyStoragePropertiesForRuntimeIsolation(
            Resource* target,
            ResourceCloneMap& visited,
            std::unordered_set<ObjectID>* out_created_ids,
            const std::unordered_set<std::string>& skip_properties = {}) const;

    void MarkRuntimePropertyReadOnly(std::string property_name);

    void MarkChanged() noexcept;

    void SetPathNotTakeOver(const std::string &path);

    void SetPathTakeOver(const std::string &path);

private:
    friend class ResourceCache;

    std::unordered_set<ObjectID> owners_;

    std::string name_;
    std::string path_cache_;
    std::string resolved_cache_key_;
    bool path_cache_registered_{false};
    Node *local_scene_ = nullptr;
    bool local_to_scene_{false};
    std::string unique_id_;
    std::atomic<std::uint64_t> revision_{1};
    std::unordered_set<std::string> runtime_readonly_properties_;

    GOBOT_REGISTRATION_FRIEND
};


class GOBOT_EXPORT ResourceCache {
public:
    // Thread-local RAII guard isolating off-thread asset preparation from ResourceCache reads and writes
    // so background loads never share mutable cached resources with the main thread or leak into cache.
    class GOBOT_EXPORT ScopedBypass {
    public:
        ScopedBypass() noexcept;
        ~ScopedBypass() noexcept;
        ScopedBypass(const ScopedBypass&) = delete;
        ScopedBypass& operator=(const ScopedBypass&) = delete;

    private:
        bool previous_{false};
    };

    static bool IsBypassedOnCurrentThread() noexcept;

    static std::string ResolveKey(const std::string& path);
    static bool Has(const std::string &path);

    static Ref<Resource> GetRef(const std::string &path);

    static void RemapPathPrefix(const std::string& from_path, const std::string& to_path);

private:
    friend class Resource;
    friend class ResourceLoader;

    static std::recursive_mutex s_lock;

    // [path, resource]
    static std::unordered_map<std::string, Resource*> s_resources;

    static std::unordered_map<std::string, std::unordered_map<std::string, std::string>> s_resource_path_cache;

    static void Clear();


};

}
