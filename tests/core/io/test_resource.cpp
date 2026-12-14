/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-12-11
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <unordered_set>

#include "gobot/core/ref_counted.hpp"
#include "gobot/core/io/python_script.hpp"
#include "gobot/core/io/resource.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/core/types.hpp"
#include "gobot/scene/resources/array_mesh.hpp"
#include "gobot/scene/resources/box_shape_3d.hpp"
#include "gobot/scene/resources/joint_actuator_config.hpp"
#include "gobot/scene/resources/material.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/scene/resources/physics_material_3d.hpp"
#include "gobot/scene/resources/primitive_mesh.hpp"
#include "gobot/scene/resources/sensor_noise_model.hpp"
#include "gobot/scene/resources/texture.hpp"
#include "gobot/rendering/render_server.hpp"
#include "gobot/log.hpp"

TEST(TestResource, test_cast) {
    auto render_server = std::make_unique<gobot::RenderServer>();

    gobot::Ref<gobot::Resource> res(gobot::MakeRef<gobot::Resource>());
    gobot::Instance instance(res);
    gobot::Variant var(res);
    gobot::Instance instance2(var);

    ASSERT_TRUE(instance.get_wrapped_instance().try_convert<gobot::Resource>() != nullptr);
    ASSERT_TRUE(instance2.get_wrapped_instance().try_convert<gobot::Resource>() != nullptr);

    gobot::Ref<gobot::BoxMesh> box_mesh(gobot::MakeRef<gobot::BoxMesh>());
    gobot::Instance instance_box(box_mesh);
    ASSERT_TRUE(instance_box.get_wrapped_instance().try_convert<gobot::Resource>() != nullptr);
}

TEST(TestResource, test_clone) {
    auto render_server = std::make_unique<gobot::RenderServer>();
    auto box_mesh = gobot::MakeRef<gobot::BoxMesh>();
    box_mesh->SetSize({1.0, 2.0, 10.0});
    auto copy_box = gobot::dynamic_pointer_cast<gobot::BoxMesh>(box_mesh->Clone());
    ASSERT_TRUE(copy_box->GetSize() == box_mesh->GetSize());
}

TEST(TestResource, test_resource_cache) {
    auto render_server = std::make_unique<gobot::RenderServer>();
    auto box_mesh = gobot::MakeRef<gobot::BoxMesh>();
    box_mesh->SetPath("res://box_mesh.jres");
    ASSERT_TRUE(gobot::ResourceCache::GetRef("res://box_mesh.jres").Get() == box_mesh.Get());
}

TEST(TestResource, test_copy_from) {
    auto render_server = std::make_unique<gobot::RenderServer>();
    auto box_mesh = gobot::MakeRef<gobot::BoxMesh>();
    auto box_mesh2 = gobot::MakeRef<gobot::BoxMesh>();
    box_mesh2->SetSize({1.0, 2.0, 10.0});

    box_mesh->CopyFrom(box_mesh2);
    ASSERT_TRUE(box_mesh->GetSize() == box_mesh2->GetSize());
}

TEST(TestResource, test_generate_unique_id) {
    std::unordered_set<std::string> ids;
    for (int i = 0; i < 32; i++) {
        std::string id = gobot::Resource::GenerateResourceUniqueId();
        EXPECT_FALSE(id.empty());
        EXPECT_TRUE(ids.insert(id).second);
    }
}

TEST(TestResource, p13c_clone_null_subresources_builtin_identity_and_multisurface_array_mesh) {
    using namespace gobot;
    auto render_server = std::make_unique<RenderServer>();

    // 1. PBRMaterial3D with null texture slots and an external path clones cleanly into a built-in unique copy.
    auto ext_mat = MakeRef<PBRMaterial3D>();
    ext_mat->SetName("Metal");
    ext_mat->SetPath("res://test_clone_metal.jres", true);
    ext_mat->SetAlbedo(Color(0.8f, 0.2f, 0.1f, 1.0f));
    ext_mat->SetMetallic(0.75);
    ext_mat->SetRoughness(0.35);

    auto ext_tex = MakeRef<Texture2D>();
    ext_tex->SetPath("res://test_clone_albedo.png", true);
    ext_mat->SetAlbedoTexture(ext_tex);

    auto cloned_mat = dynamic_pointer_cast<PBRMaterial3D>(ext_mat->Clone(true));
    ASSERT_TRUE(cloned_mat.IsValid());
    EXPECT_NE(cloned_mat.Get(), ext_mat.Get());
    EXPECT_TRUE(cloned_mat->IsBuiltIn());
    EXPECT_TRUE(cloned_mat->GetPath().empty());
    EXPECT_FALSE(cloned_mat->GetUniqueId().empty());
    EXPECT_EQ(cloned_mat->GetName(), "Metal");
    EXPECT_FLOAT_EQ(cloned_mat->GetAlbedo().red(), 0.8f);
    EXPECT_NEAR(cloned_mat->GetMetallic(), 0.75, 1.0e-5);
    EXPECT_NEAR(cloned_mat->GetRoughness(), 0.35, 1.0e-5);
    // External read-only texture stays referenced without stripping its file path.
    EXPECT_EQ(cloned_mat->GetAlbedoTexture().Get(), ext_tex.Get());
    EXPECT_EQ(ResourceCache::GetRef("res://test_clone_metal.jres").Get(), ext_mat.Get());

    cloned_mat->SetAlbedo(Color(0.1f, 0.9f, 0.2f, 1.0f));
    EXPECT_FLOAT_EQ(ext_mat->GetAlbedo().red(), 0.8f);

    // 2. Multi-surface ArrayMesh preserves per-surface material differences on both shallow and deep clone.
    auto mat_red = MakeRef<PBRMaterial3D>();
    mat_red->SetAlbedo(Color(1.0f, 0.0f, 0.0f, 1.0f));
    auto mat_blue = MakeRef<PBRMaterial3D>();
    mat_blue->SetAlbedo(Color(0.0f, 0.0f, 1.0f, 1.0f));

    auto multi_mesh = MakeRef<ArrayMesh>();
    multi_mesh->SetPath("res://test_clone_multi_mesh.jres", true);
    MeshSurfaceData s0;
    s0.vertices = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
    s0.indices = {0, 1, 2};
    s0.material = mat_red;
    MeshSurfaceData s1;
    s1.vertices = {{0.0, 0.0, 1.0}, {1.0, 0.0, 1.0}, {0.0, 1.0, 1.0}};
    s1.indices = {0, 1, 2};
    s1.material = mat_blue;
    MeshSurfaceData s2 = s0; // shares mat_red with s0
    multi_mesh->SetSurfaces({s0, s1, s2});

    auto shallow_mesh = dynamic_pointer_cast<ArrayMesh>(multi_mesh->Clone(false));
    ASSERT_TRUE(shallow_mesh.IsValid());
    EXPECT_TRUE(shallow_mesh->IsBuiltIn());
    EXPECT_EQ(shallow_mesh->GetGeometry(), multi_mesh->GetGeometry());
    EXPECT_EQ(shallow_mesh->GetGeometryCacheId(), multi_mesh->GetGeometryCacheId());
    const auto shallow_surfaces = shallow_mesh->GetSurfaces();
    ASSERT_EQ(shallow_surfaces.size(), 3u);
    EXPECT_EQ(shallow_surfaces[0].material.Get(), mat_red.Get());
    EXPECT_EQ(shallow_surfaces[1].material.Get(), mat_blue.Get());
    EXPECT_EQ(shallow_surfaces[2].material.Get(), mat_red.Get());

    auto deep_mesh = dynamic_pointer_cast<ArrayMesh>(multi_mesh->Clone(true));
    ASSERT_TRUE(deep_mesh.IsValid());
    EXPECT_TRUE(deep_mesh->IsBuiltIn());
    EXPECT_EQ(deep_mesh->GetGeometry(), multi_mesh->GetGeometry());
    EXPECT_EQ(deep_mesh->GetGeometryCacheId(), multi_mesh->GetGeometryCacheId());
    const auto deep_surfaces = deep_mesh->GetSurfaces();
    ASSERT_EQ(deep_surfaces.size(), 3u);
    ASSERT_TRUE(deep_surfaces[0].material.IsValid());
    ASSERT_TRUE(deep_surfaces[1].material.IsValid());
    EXPECT_NE(deep_surfaces[0].material.Get(), mat_red.Get());
    EXPECT_NE(deep_surfaces[1].material.Get(), mat_blue.Get());
    EXPECT_NE(deep_surfaces[0].material.Get(), deep_surfaces[1].material.Get());
    // Intra-mesh shared material stays shared within the cloned mesh.
    EXPECT_EQ(deep_surfaces[0].material.Get(), deep_surfaces[2].material.Get());

    auto deep_s0_mat = dynamic_pointer_cast<PBRMaterial3D>(deep_surfaces[0].material);
    auto deep_s1_mat = dynamic_pointer_cast<PBRMaterial3D>(deep_surfaces[1].material);
    ASSERT_TRUE(deep_s0_mat.IsValid());
    ASSERT_TRUE(deep_s1_mat.IsValid());
    EXPECT_FLOAT_EQ(deep_s0_mat->GetAlbedo().red(), 1.0f);
    EXPECT_FLOAT_EQ(deep_s1_mat->GetAlbedo().blue(), 1.0f);

    deep_s0_mat->SetAlbedo(Color(0.0f, 1.0f, 0.0f, 1.0f));
    EXPECT_FLOAT_EQ(mat_red->GetAlbedo().red(), 1.0f);
    EXPECT_FLOAT_EQ(mat_blue->GetAlbedo().blue(), 1.0f);
    EXPECT_FLOAT_EQ(deep_s1_mat->GetAlbedo().blue(), 1.0f);
    // Material edits keep immutable geometry shared; geometry edits detach cleanly.
    EXPECT_EQ(deep_mesh->GetGeometry(), multi_mesh->GetGeometry());
    auto edited_deep_surfaces = deep_mesh->GetSurfaces();
    edited_deep_surfaces[0].vertices[0].z() = 3.0;
    deep_mesh->SetSurfaces(edited_deep_surfaces);
    EXPECT_NE(deep_mesh->GetGeometry(), multi_mesh->GetGeometry());
    EXPECT_NE(deep_mesh->GetGeometryCacheId(), multi_mesh->GetGeometryCacheId());
    EXPECT_FLOAT_EQ(multi_mesh->GetGeometry()->surfaces[0].vertices[0].z(), 0.0f);

    // 3. Runtime-clonable classification separates lightweight mutable resources from heavy read-only assets.
    EXPECT_TRUE(MakeRef<JointActuatorConfig>()->ShouldCloneForRuntimeScene());
    EXPECT_TRUE(MakeRef<PhysicsMaterial3D>()->ShouldCloneForRuntimeScene());
    EXPECT_TRUE(MakeRef<SensorNoiseModel>()->ShouldCloneForRuntimeScene());
    EXPECT_TRUE(MakeRef<PBRMaterial3D>()->ShouldCloneForRuntimeScene());
    EXPECT_TRUE(MakeRef<BoxShape3D>()->ShouldCloneForRuntimeScene());
    EXPECT_FALSE(MakeRef<ArrayMesh>()->ShouldCloneForRuntimeScene());
    EXPECT_FALSE(MakeRef<PackedScene>()->ShouldCloneForRuntimeScene());
    EXPECT_FALSE(MakeRef<PythonScript>()->ShouldCloneForRuntimeScene());
}

namespace gobot {

class TaggedTestArrayMesh : public ArrayMesh {
    GOBCLASS(TaggedTestArrayMesh, ArrayMesh)
public:
    void SetCustomTag(const std::string& tag) { custom_tag_ = tag; }
    [[nodiscard]] const std::string& GetCustomTag() const { return custom_tag_; }

    void SetActiveSurfaceCount(int count) {
        active_surface_count_ = std::clamp(count, 0, static_cast<int>(GetSurfaceCount()));
    }
    [[nodiscard]] int GetActiveSurfaceCount() const { return active_surface_count_; }

private:
    std::string custom_tag_;
    int active_surface_count_{0};
};

class CyclicCloneTestResource : public Resource {
    GOBCLASS(CyclicCloneTestResource, Resource)
public:
    static inline std::atomic<int> live_count{0};

    CyclicCloneTestResource() { live_count.fetch_add(1, std::memory_order_relaxed); }
    ~CyclicCloneTestResource() override { live_count.fetch_sub(1, std::memory_order_relaxed); }

    void SetPeer(const Ref<Resource>& peer) { peer_ = peer; }
    [[nodiscard]] const Ref<Resource>& GetPeer() const { return peer_; }

    void SetBad(const Ref<Resource>& bad) { bad_ = bad; }
    [[nodiscard]] const Ref<Resource>& GetBad() const { return bad_; }

private:
    Ref<Resource> peer_;
    Ref<Resource> bad_;
};

class NonNullCyclicCloneTestResource : public Resource {
    GOBCLASS(NonNullCyclicCloneTestResource, Resource)
public:
    static inline std::atomic<int> live_count{0};

    NonNullCyclicCloneTestResource() { live_count.fetch_add(1, std::memory_order_relaxed); }
    ~NonNullCyclicCloneTestResource() override { live_count.fetch_sub(1, std::memory_order_relaxed); }

    void SetPeer(const Ref<Resource>& peer) {
        if (!peer.IsValid()) {
            return; // Reject null assignment like non-nullable domain setters.
        }
        peer_ = peer;
    }
    [[nodiscard]] const Ref<Resource>& GetPeer() const { return peer_; }

    void SetBad(const Ref<Resource>& bad) { bad_ = bad; }
    [[nodiscard]] const Ref<Resource>& GetBad() const { return bad_; }

    void ForceClearPeerForTest() { peer_.Reset(); }

private:
    Ref<Resource> peer_;
    Ref<Resource> bad_;
};

class SharedTextureHolderTestResource : public Resource {
    GOBCLASS(SharedTextureHolderTestResource, Resource)
public:
    void SetTexture(const Ref<Texture2D>& texture) { texture_ = texture; }
    [[nodiscard]] const Ref<Texture2D>& GetTexture() const { return texture_; }

private:
    Ref<Texture2D> texture_;
};

class ProxyTextureCloneTestResource : public Resource {
    GOBCLASS(ProxyTextureCloneTestResource, Resource)
public:
    static inline std::atomic<int> proxy_setter_calls{0};

    void SetProxyTexture(const Ref<Texture2D>& texture) {
        proxy_setter_calls.fetch_add(1, std::memory_order_relaxed);
        if (shared_holder_.IsValid()) {
            shared_holder_->SetTexture(texture);
        }
    }
    [[nodiscard]] Ref<Texture2D> GetProxyTexture() const {
        return shared_holder_.IsValid() ? shared_holder_->GetTexture() : Ref<Texture2D>{};
    }

    void SetSharedHolder(const Ref<SharedTextureHolderTestResource>& holder) { shared_holder_ = holder; }
    [[nodiscard]] const Ref<SharedTextureHolderTestResource>& GetSharedHolder() const { return shared_holder_; }

    void SetBad(const Ref<Resource>& bad) { bad_ = bad; }
    [[nodiscard]] const Ref<Resource>& GetBad() const { return bad_; }

private:
    Ref<SharedTextureHolderTestResource> shared_holder_;
    Ref<Resource> bad_;
};

class CustomNonReflectedCloneTestResource : public Resource {
    GOBCLASS(CustomNonReflectedCloneTestResource, Resource)
public:
    static inline std::atomic<int> live_count{0};
    static inline std::atomic<int> custom_clone_calls{0};

    CustomNonReflectedCloneTestResource() { live_count.fetch_add(1, std::memory_order_relaxed); }
    ~CustomNonReflectedCloneTestResource() override { live_count.fetch_sub(1, std::memory_order_relaxed); }

    void SetLabel(const std::string& label) { label_ = label; }
    [[nodiscard]] const std::string& GetLabel() const { return label_; }

    void SetChild(const Ref<Resource>& child) { child_ = child; }
    [[nodiscard]] const Ref<Resource>& GetChild() const { return child_; }

    void SetHiddenState(int state) { hidden_state_ = state; }
    [[nodiscard]] int GetHiddenState() const { return hidden_state_; }

    Ref<Resource> Clone(bool copy_subresource = false) const override {
        custom_clone_calls.fetch_add(1, std::memory_order_relaxed);
        auto cloned = dynamic_pointer_cast<CustomNonReflectedCloneTestResource>(
                Resource::Clone(copy_subresource));
        if (!cloned.IsValid()) {
            return {};
        }
        cloned->hidden_state_ = hidden_state_;
        return cloned;
    }

private:
    std::string label_;
    Ref<Resource> child_;
    int hidden_state_{0}; // Intentionally NOT reflected.
};

class CustomCloneHolderTestResource : public Resource {
    GOBCLASS(CustomCloneHolderTestResource, Resource)
public:
    static inline std::atomic<int> live_count{0};

    CustomCloneHolderTestResource() { live_count.fetch_add(1, std::memory_order_relaxed); }
    ~CustomCloneHolderTestResource() override { live_count.fetch_sub(1, std::memory_order_relaxed); }

    void SetFirst(const Ref<Resource>& first) { first_ = first; }
    [[nodiscard]] const Ref<Resource>& GetFirst() const { return first_; }

    void SetSecond(const Ref<Resource>& second) { second_ = second; }
    [[nodiscard]] const Ref<Resource>& GetSecond() const { return second_; }

private:
    Ref<Resource> first_;
    Ref<Resource> second_;
};

class RuntimeCyclicTestResource : public Resource {
    GOBCLASS(RuntimeCyclicTestResource, Resource)
public:
    static inline std::atomic<int> live_count{0};

    RuntimeCyclicTestResource() { live_count.fetch_add(1, std::memory_order_relaxed); }
    ~RuntimeCyclicTestResource() override { live_count.fetch_sub(1, std::memory_order_relaxed); }

    [[nodiscard]] bool ShouldCloneForRuntimeScene() const override { return true; }

    void SetPeer(const Ref<Resource>& peer) { peer_ = peer; }
    [[nodiscard]] const Ref<Resource>& GetPeer() const { return peer_; }

private:
    Ref<Resource> peer_;
};

class ReflectedMutatingCloneTestResource : public Resource {
    GOBCLASS(ReflectedMutatingCloneTestResource, Resource)
public:
    void SetLabel(const std::string& label) { label_ = label; }
    [[nodiscard]] const std::string& GetLabel() const { return label_; }

    Ref<Resource> Clone(bool copy_subresource = false) const override {
        auto cloned = dynamic_pointer_cast<ReflectedMutatingCloneTestResource>(
                Resource::Clone(copy_subresource));
        if (!cloned.IsValid()) {
            return {};
        }
        // Must observe already-copied reflected field and keep custom mutation in all clone modes.
        cloned->SetLabel(cloned->GetLabel() + "_cloned");
        return cloned;
    }

private:
    std::string label_;
};

class HolderFirstProxyTextureTestResource : public Resource {
    GOBCLASS(HolderFirstProxyTextureTestResource, Resource)
public:
    static inline std::atomic<int> proxy_setter_calls{0};
    static inline std::atomic<int> filter_setter_calls{0};

    void SetSharedHolder(const Ref<SharedTextureHolderTestResource>& holder) { shared_holder_ = holder; }
    [[nodiscard]] const Ref<SharedTextureHolderTestResource>& GetSharedHolder() const { return shared_holder_; }

    void SetProxyTexture(const Ref<Texture2D>& texture) {
        proxy_setter_calls.fetch_add(1, std::memory_order_relaxed);
        if (shared_holder_.IsValid()) {
            shared_holder_->SetTexture(texture);
        }
    }
    [[nodiscard]] Ref<Texture2D> GetProxyTexture() const {
        return shared_holder_.IsValid() ? shared_holder_->GetTexture() : Ref<Texture2D>{};
    }

    void SetProxyMinFilter(TextureFilter filter) {
        filter_setter_calls.fetch_add(1, std::memory_order_relaxed);
        if (shared_holder_.IsValid() && shared_holder_->GetTexture().IsValid()) {
            shared_holder_->GetTexture()->SetMinFilter(filter);
        }
    }
    [[nodiscard]] TextureFilter GetProxyMinFilter() const {
        return (shared_holder_.IsValid() && shared_holder_->GetTexture().IsValid())
                       ? shared_holder_->GetTexture()->GetMinFilter()
                       : TextureFilter::Linear;
    }

private:
    Ref<SharedTextureHolderTestResource> shared_holder_;
};

class RuntimeProxyMaterialHolderTestResource : public Resource {
    GOBCLASS(RuntimeProxyMaterialHolderTestResource, Resource)
public:
    void SetMaterial(const Ref<Resource>& value) { material_ = value; }
    [[nodiscard]] Ref<Resource> GetMaterial() const { return material_; }

private:
    Ref<Resource> material_;
};

class RuntimeProxyMaterialOwnerTestResource : public Resource {
    GOBCLASS(RuntimeProxyMaterialOwnerTestResource, Resource)
public:
    static inline std::atomic<int> proxy_setter_calls{0};

    [[nodiscard]] bool ShouldCloneForRuntimeScene() const override { return true; }

    void SetHolder(const Ref<Resource>& value) {
        holder_ = dynamic_pointer_cast<RuntimeProxyMaterialHolderTestResource>(value);
    }
    [[nodiscard]] Ref<Resource> GetHolder() const { return holder_; }

    void SetProxyMaterial(const Ref<Resource>& value) {
        proxy_setter_calls.fetch_add(1, std::memory_order_relaxed);
        if (holder_.IsValid()) {
            holder_->SetMaterial(value);
        }
    }
    [[nodiscard]] Ref<Resource> GetProxyMaterial() const {
        return holder_.IsValid() ? holder_->GetMaterial() : Ref<Resource>{};
    }

    void SetDirectMaterial(const Ref<Resource>& value) { direct_material_ = value; }
    [[nodiscard]] Ref<Resource> GetDirectMaterial() const { return direct_material_; }

private:
    Ref<RuntimeProxyMaterialHolderTestResource> holder_;
    Ref<Resource> direct_material_;
};

class CustomRuntimeProxyMaterialOwnerTestResource : public RuntimeProxyMaterialOwnerTestResource {
    GOBCLASS(CustomRuntimeProxyMaterialOwnerTestResource, RuntimeProxyMaterialOwnerTestResource)
public:
    void SetHiddenTag(int tag) { hidden_tag_ = tag; }
    [[nodiscard]] int GetHiddenTag() const { return hidden_tag_; }

    Ref<Resource> Clone(bool copy_subresource = false) const override {
        auto cloned = dynamic_pointer_cast<CustomRuntimeProxyMaterialOwnerTestResource>(
                Resource::Clone(copy_subresource));
        if (!cloned.IsValid()) {
            return {};
        }
        cloned->hidden_tag_ = hidden_tag_;
        return cloned;
    }

private:
    int hidden_tag_{0};
};

class IndependentShallowProxyMaterialOwnerTestResource : public RuntimeProxyMaterialOwnerTestResource {
    GOBCLASS(IndependentShallowProxyMaterialOwnerTestResource, RuntimeProxyMaterialOwnerTestResource)
public:
    void SetHiddenTag(int tag) { hidden_tag_ = tag; }
    [[nodiscard]] int GetHiddenTag() const { return hidden_tag_; }

    Ref<Resource> Clone(bool copy_subresource = false) const override {
        if (copy_subresource) {
            return Resource::Clone(true);
        }
        auto copy = MakeRef<IndependentShallowProxyMaterialOwnerTestResource>();
        copy->SetHolder(GetHolder());
        copy->SetDirectMaterial(GetDirectMaterial());
        copy->hidden_tag_ = hidden_tag_;
        return copy;
    }

private:
    int hidden_tag_{0};
};

class ReverseOrderDelegatingProxyMaterialOwnerTestResource : public Resource {
    GOBCLASS(ReverseOrderDelegatingProxyMaterialOwnerTestResource, Resource)
public:
    static inline std::atomic<int> proxy_setter_calls{0};

    [[nodiscard]] bool ShouldCloneForRuntimeScene() const override { return true; }

    void SetProxyMaterial(const Ref<Resource>& value) {
        proxy_setter_calls.fetch_add(1, std::memory_order_relaxed);
        if (holder_.IsValid()) {
            holder_->SetMaterial(value);
        }
    }
    [[nodiscard]] Ref<Resource> GetProxyMaterial() const {
        return holder_.IsValid() ? holder_->GetMaterial() : Ref<Resource>{};
    }

    void SetHolder(const Ref<Resource>& value) {
        holder_ = dynamic_pointer_cast<RuntimeProxyMaterialHolderTestResource>(value);
    }
    [[nodiscard]] Ref<Resource> GetHolder() const { return holder_; }

    void SetDirectMaterial(const Ref<Resource>& value) { direct_material_ = value; }
    [[nodiscard]] Ref<Resource> GetDirectMaterial() const { return direct_material_; }

private:
    Ref<RuntimeProxyMaterialHolderTestResource> holder_;
    Ref<Resource> direct_material_;
};

class HiddenMeshProxyTestResource : public Resource {
    GOBCLASS(HiddenMeshProxyTestResource, Resource)
public:
    static inline std::atomic<int> material_setter_calls{0};

    Ref<ArrayMesh> hidden_mesh;

    [[nodiscard]] bool ShouldCloneForRuntimeScene() const override { return true; }

    [[nodiscard]] Ref<Resource> GetMaterial() const {
        return hidden_mesh.IsValid() ? Ref<Resource>(hidden_mesh->GetMaterial()) : Ref<Resource>{};
    }
    void SetMaterial(const Ref<Resource>& value) {
        material_setter_calls.fetch_add(1, std::memory_order_relaxed);
        if (hidden_mesh.IsValid()) {
            hidden_mesh->SetMaterial(dynamic_pointer_cast<Material>(value));
        }
    }

    Ref<Resource> Clone(bool copy_subresource = false) const override {
        if (copy_subresource) {
            return Resource::Clone(true);
        }
        auto copy = MakeRef<HiddenMeshProxyTestResource>();
        copy->hidden_mesh = hidden_mesh;
        return copy;
    }
};

class PreallocatedHiddenMeshProxyTestResource : public Resource {
    GOBCLASS(PreallocatedHiddenMeshProxyTestResource, Resource)
public:
    static inline std::atomic<int> material_setter_calls{0};

    Ref<ArrayMesh> hidden_mesh{MakeRef<ArrayMesh>()};

    [[nodiscard]] bool ShouldCloneForRuntimeScene() const override { return true; }

    [[nodiscard]] Ref<Resource> GetMaterial() const {
        return hidden_mesh.IsValid() ? Ref<Resource>(hidden_mesh->GetMaterial()) : Ref<Resource>{};
    }
    void SetMaterial(const Ref<Resource>& value) {
        material_setter_calls.fetch_add(1, std::memory_order_relaxed);
        if (hidden_mesh.IsValid()) {
            hidden_mesh->SetMaterial(dynamic_pointer_cast<Material>(value));
        }
    }

    Ref<Resource> Clone(bool copy_subresource = false) const override {
        if (copy_subresource) {
            return Resource::Clone(true);
        }
        auto copy = MakeRef<PreallocatedHiddenMeshProxyTestResource>();
        copy->hidden_mesh = hidden_mesh;
        return copy;
    }
};

class ExplicitHiddenMeshIsolationTestResource : public HiddenMeshProxyTestResource {
    GOBCLASS(ExplicitHiddenMeshIsolationTestResource, HiddenMeshProxyTestResource)
protected:
    Ref<Resource> IsolateForRuntimeSceneWithVisited(
            ResourceCloneMap& visited,
            std::unordered_set<ObjectID>* out_created_ids) const override {
        if (IsRuntimeIsolationAborted()) {
            return {};
        }
        if (const auto existing = visited.find(this); existing != visited.end()) {
            return existing->second;
        }
        auto copy = MakeRef<ExplicitHiddenMeshIsolationTestResource>();
        if (hidden_mesh.IsValid()) {
            Ref<Resource> isolated_mesh =
                    IsolateSubResourceForRuntimeScene(hidden_mesh, visited, out_created_ids);
            if (IsRuntimeIsolationAborted()) {
                return {};
            }
            copy->hidden_mesh = dynamic_pointer_cast<ArrayMesh>(isolated_mesh);
        }
        visited.emplace(this, copy);
        if (out_created_ids != nullptr) {
            out_created_ids->insert(copy->GetInstanceId());
        }
        return copy;
    }
};

} // namespace gobot

GOBOT_REGISTRATION {
    gobot::Class_<gobot::TaggedTestArrayMesh>("TaggedTestArrayMesh")
            .constructor()(CtorAsRawPtr)
            .property("custom_tag",
                      &gobot::TaggedTestArrayMesh::GetCustomTag,
                      &gobot::TaggedTestArrayMesh::SetCustomTag)
            .property("active_surface_count",
                      &gobot::TaggedTestArrayMesh::GetActiveSurfaceCount,
                      &gobot::TaggedTestArrayMesh::SetActiveSurfaceCount);

    gobot::Class_<gobot::CyclicCloneTestResource>("CyclicCloneTestResource")
            .constructor()(CtorAsRawPtr)
            .property("peer",
                      &gobot::CyclicCloneTestResource::GetPeer,
                      &gobot::CyclicCloneTestResource::SetPeer)
            .property("bad",
                      &gobot::CyclicCloneTestResource::GetBad,
                      &gobot::CyclicCloneTestResource::SetBad);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::CyclicCloneTestResource>,
            gobot::Ref<gobot::Resource>>();

    gobot::Class_<gobot::NonNullCyclicCloneTestResource>("NonNullCyclicCloneTestResource")
            .constructor()(CtorAsRawPtr)
            .property("peer",
                      &gobot::NonNullCyclicCloneTestResource::GetPeer,
                      &gobot::NonNullCyclicCloneTestResource::SetPeer)
            .property("bad",
                      &gobot::NonNullCyclicCloneTestResource::GetBad,
                      &gobot::NonNullCyclicCloneTestResource::SetBad);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::NonNullCyclicCloneTestResource>,
            gobot::Ref<gobot::Resource>>();

    gobot::Class_<gobot::SharedTextureHolderTestResource>("SharedTextureHolderTestResource")
            .constructor()(CtorAsRawPtr)
            .property("texture",
                      &gobot::SharedTextureHolderTestResource::GetTexture,
                      &gobot::SharedTextureHolderTestResource::SetTexture);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::SharedTextureHolderTestResource>,
            gobot::Ref<gobot::Resource>>();

    // Register proxy_texture BEFORE shared_holder to ensure failed clones cannot
    // clear shared source textures through a proxy setter.
    gobot::Class_<gobot::ProxyTextureCloneTestResource>("ProxyTextureCloneTestResource")
            .constructor()(CtorAsRawPtr)
            .property("proxy_texture",
                      &gobot::ProxyTextureCloneTestResource::GetProxyTexture,
                      &gobot::ProxyTextureCloneTestResource::SetProxyTexture)
            .property("shared_holder",
                      &gobot::ProxyTextureCloneTestResource::GetSharedHolder,
                      &gobot::ProxyTextureCloneTestResource::SetSharedHolder)
            .property("bad",
                      &gobot::ProxyTextureCloneTestResource::GetBad,
                      &gobot::ProxyTextureCloneTestResource::SetBad);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::ProxyTextureCloneTestResource>,
            gobot::Ref<gobot::Resource>>();

    gobot::Class_<gobot::CustomNonReflectedCloneTestResource>("CustomNonReflectedCloneTestResource")
            .constructor()(CtorAsRawPtr)
            .property("label",
                      &gobot::CustomNonReflectedCloneTestResource::GetLabel,
                      &gobot::CustomNonReflectedCloneTestResource::SetLabel)
            .property("child",
                      &gobot::CustomNonReflectedCloneTestResource::GetChild,
                      &gobot::CustomNonReflectedCloneTestResource::SetChild);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::CustomNonReflectedCloneTestResource>,
            gobot::Ref<gobot::Resource>>();

    gobot::Class_<gobot::CustomCloneHolderTestResource>("CustomCloneHolderTestResource")
            .constructor()(CtorAsRawPtr)
            .property("first",
                      &gobot::CustomCloneHolderTestResource::GetFirst,
                      &gobot::CustomCloneHolderTestResource::SetFirst)
            .property("second",
                      &gobot::CustomCloneHolderTestResource::GetSecond,
                      &gobot::CustomCloneHolderTestResource::SetSecond);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::CustomCloneHolderTestResource>,
            gobot::Ref<gobot::Resource>>();

    gobot::Class_<gobot::RuntimeCyclicTestResource>("RuntimeCyclicTestResource")
            .constructor()(CtorAsRawPtr)
            .property("peer",
                      &gobot::RuntimeCyclicTestResource::GetPeer,
                      &gobot::RuntimeCyclicTestResource::SetPeer);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::RuntimeCyclicTestResource>,
            gobot::Ref<gobot::Resource>>();

    gobot::Class_<gobot::ReflectedMutatingCloneTestResource>("ReflectedMutatingCloneTestResource")
            .constructor()(CtorAsRawPtr)
            .property("label",
                      &gobot::ReflectedMutatingCloneTestResource::GetLabel,
                      &gobot::ReflectedMutatingCloneTestResource::SetLabel);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::ReflectedMutatingCloneTestResource>,
            gobot::Ref<gobot::Resource>>();

    // Register shared_holder BEFORE proxy_texture & proxy_min_filter to verify successful clones
    // never write back through proxy setters into uncloned shared external sub-resources.
    gobot::Class_<gobot::HolderFirstProxyTextureTestResource>("HolderFirstProxyTextureTestResource")
            .constructor()(CtorAsRawPtr)
            .property("shared_holder",
                      &gobot::HolderFirstProxyTextureTestResource::GetSharedHolder,
                      &gobot::HolderFirstProxyTextureTestResource::SetSharedHolder)
            .property("proxy_texture",
                      &gobot::HolderFirstProxyTextureTestResource::GetProxyTexture,
                      &gobot::HolderFirstProxyTextureTestResource::SetProxyTexture)
            .property("proxy_min_filter",
                      &gobot::HolderFirstProxyTextureTestResource::GetProxyMinFilter,
                      &gobot::HolderFirstProxyTextureTestResource::SetProxyMinFilter);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::HolderFirstProxyTextureTestResource>,
            gobot::Ref<gobot::Resource>>();

    gobot::Class_<gobot::RuntimeProxyMaterialHolderTestResource>("RuntimeProxyMaterialHolderTestResource")
            .constructor()(CtorAsRawPtr)
            .property("material",
                      &gobot::RuntimeProxyMaterialHolderTestResource::GetMaterial,
                      &gobot::RuntimeProxyMaterialHolderTestResource::SetMaterial);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::RuntimeProxyMaterialHolderTestResource>,
            gobot::Ref<gobot::Resource>>();

    gobot::Class_<gobot::RuntimeProxyMaterialOwnerTestResource>("RuntimeProxyMaterialOwnerTestResource")
            .constructor()(CtorAsRawPtr)
            .property("holder",
                      &gobot::RuntimeProxyMaterialOwnerTestResource::GetHolder,
                      &gobot::RuntimeProxyMaterialOwnerTestResource::SetHolder)
            .property("proxy_material",
                      &gobot::RuntimeProxyMaterialOwnerTestResource::GetProxyMaterial,
                      &gobot::RuntimeProxyMaterialOwnerTestResource::SetProxyMaterial)
            .property("direct_material",
                      &gobot::RuntimeProxyMaterialOwnerTestResource::GetDirectMaterial,
                      &gobot::RuntimeProxyMaterialOwnerTestResource::SetDirectMaterial);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::RuntimeProxyMaterialOwnerTestResource>,
            gobot::Ref<gobot::Resource>>();

    gobot::Class_<gobot::CustomRuntimeProxyMaterialOwnerTestResource>(
            "CustomRuntimeProxyMaterialOwnerTestResource")
            .constructor()(CtorAsRawPtr);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::CustomRuntimeProxyMaterialOwnerTestResource>,
            gobot::Ref<gobot::Resource>>();

    gobot::Class_<gobot::IndependentShallowProxyMaterialOwnerTestResource>(
            "IndependentShallowProxyMaterialOwnerTestResource")
            .constructor()(CtorAsRawPtr);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::IndependentShallowProxyMaterialOwnerTestResource>,
            gobot::Ref<gobot::Resource>>();

    // Register proxy_material BEFORE holder to ensure reflected isolation enforces proxy
    // protection regardless of RTTR property order.
    gobot::Class_<gobot::ReverseOrderDelegatingProxyMaterialOwnerTestResource>(
            "ReverseOrderDelegatingProxyMaterialOwnerTestResource")
            .constructor()(CtorAsRawPtr)
            .property("proxy_material",
                      &gobot::ReverseOrderDelegatingProxyMaterialOwnerTestResource::GetProxyMaterial,
                      &gobot::ReverseOrderDelegatingProxyMaterialOwnerTestResource::SetProxyMaterial)
            .property("holder",
                      &gobot::ReverseOrderDelegatingProxyMaterialOwnerTestResource::GetHolder,
                      &gobot::ReverseOrderDelegatingProxyMaterialOwnerTestResource::SetHolder)
            .property("direct_material",
                      &gobot::ReverseOrderDelegatingProxyMaterialOwnerTestResource::GetDirectMaterial,
                      &gobot::ReverseOrderDelegatingProxyMaterialOwnerTestResource::SetDirectMaterial);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::ReverseOrderDelegatingProxyMaterialOwnerTestResource>,
            gobot::Ref<gobot::Resource>>();

    gobot::Class_<gobot::HiddenMeshProxyTestResource>("HiddenMeshProxyTestResource")
            .constructor()(CtorAsRawPtr)
            .property("material",
                      &gobot::HiddenMeshProxyTestResource::GetMaterial,
                      &gobot::HiddenMeshProxyTestResource::SetMaterial);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::HiddenMeshProxyTestResource>,
            gobot::Ref<gobot::Resource>>();

    gobot::Class_<gobot::PreallocatedHiddenMeshProxyTestResource>("PreallocatedHiddenMeshProxyTestResource")
            .constructor()(CtorAsRawPtr)
            .property("material",
                      &gobot::PreallocatedHiddenMeshProxyTestResource::GetMaterial,
                      &gobot::PreallocatedHiddenMeshProxyTestResource::SetMaterial);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::PreallocatedHiddenMeshProxyTestResource>,
            gobot::Ref<gobot::Resource>>();

    gobot::Class_<gobot::ExplicitHiddenMeshIsolationTestResource>("ExplicitHiddenMeshIsolationTestResource")
            .constructor()(CtorAsRawPtr);

    gobot::Type::register_wrapper_converter_for_base_classes<
            gobot::Ref<gobot::ExplicitHiddenMeshIsolationTestResource>,
            gobot::Ref<gobot::Resource>>();
}

TEST(TestResource, p13c_mesh_clone_fails_cleanly_on_unclonable_material_and_preserves_derived_array_mesh) {
    using namespace gobot;
    auto render_server = std::make_unique<RenderServer>();

    // 1. Deep-cloning a mesh whose built-in material cannot be cloned (ShaderMaterial) must fail cleanly
    //    instead of returning a mesh with cleared/null material slots.
    auto shader_mat = MakeRef<ShaderMaterial>();
    auto mesh_with_shader = MakeRef<ArrayMesh>();
    MeshSurfaceData surf;
    surf.vertices = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}};
    surf.indices = {0, 1, 2};
    surf.material = shader_mat;
    mesh_with_shader->SetSurfaces({surf});
    mesh_with_shader->SetMaterial(shader_mat);

    auto shallow_shader_mesh = dynamic_pointer_cast<ArrayMesh>(mesh_with_shader->Clone(false));
    ASSERT_TRUE(shallow_shader_mesh.IsValid());
    EXPECT_EQ(shallow_shader_mesh->GetGeometry(), mesh_with_shader->GetGeometry());
    EXPECT_EQ(shallow_shader_mesh->GetMaterial().Get(), shader_mat.Get());
    ASSERT_EQ(shallow_shader_mesh->GetSurfaceCount(), 1u);
    EXPECT_EQ(shallow_shader_mesh->GetSurfaceMaterial(0).Get(), shader_mat.Get());

    EXPECT_FALSE(mesh_with_shader->Clone(true).IsValid());
    std::unordered_set<ObjectID> failed_created_ids;
    EXPECT_FALSE(mesh_with_shader->CloneCollectingCreatedIds(true, &failed_created_ids).IsValid());
    EXPECT_TRUE(failed_created_ids.empty());

    // PrimitiveMesh inheriting Resource::CloneWithVisited also fails cleanly on unclonable ShaderMaterial.
    auto box_with_shader = MakeRef<BoxMesh>();
    box_with_shader->SetMaterial(shader_mat);
    EXPECT_FALSE(box_with_shader->Clone(true).IsValid());

    // 2. Registered ArrayMesh subclass preserves derived runtime type & properties on Clone and Play isolation,
    //    while still sharing immutable MeshGeometry.
    auto pbr_mat = MakeRef<PBRMaterial3D>();
    pbr_mat->SetAlbedo(Color(0.3f, 0.6f, 0.9f, 1.0f));
    auto derived_mesh = MakeRef<TaggedTestArrayMesh>();
    derived_mesh->SetName("DerivedArmMesh");
    derived_mesh->SetCustomTag("robot_arm_v2");
    MeshSurfaceData derived_surf;
    derived_surf.vertices = {{0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 2.0, 0.0}};
    derived_surf.indices = {0, 1, 2};
    derived_surf.material = pbr_mat;
    derived_mesh->SetSurfaces({derived_surf});
    derived_mesh->SetActiveSurfaceCount(1);
    ASSERT_EQ(derived_mesh->GetActiveSurfaceCount(), 1);

    auto derived_shallow = dynamic_pointer_cast<TaggedTestArrayMesh>(derived_mesh->Clone(false));
    ASSERT_TRUE(derived_shallow.IsValid());
    EXPECT_EQ(derived_shallow->GetType(), Type::get<TaggedTestArrayMesh>());
    EXPECT_EQ(derived_shallow->GetCustomTag(), "robot_arm_v2");
    EXPECT_EQ(derived_shallow->GetActiveSurfaceCount(), 1);
    EXPECT_EQ(derived_shallow->GetGeometry(), derived_mesh->GetGeometry());
    EXPECT_EQ(derived_shallow->GetGeometryCacheId(), derived_mesh->GetGeometryCacheId());
    EXPECT_EQ(derived_shallow->GetSurfaceMaterial(0).Get(), pbr_mat.Get());

    auto derived_deep = dynamic_pointer_cast<TaggedTestArrayMesh>(derived_mesh->Clone(true));
    ASSERT_TRUE(derived_deep.IsValid());
    EXPECT_EQ(derived_deep->GetType(), Type::get<TaggedTestArrayMesh>());
    EXPECT_EQ(derived_deep->GetCustomTag(), "robot_arm_v2");
    EXPECT_EQ(derived_deep->GetActiveSurfaceCount(), 1);
    EXPECT_EQ(derived_deep->GetGeometry(), derived_mesh->GetGeometry());
    EXPECT_EQ(derived_deep->GetGeometryCacheId(), derived_mesh->GetGeometryCacheId());
    ASSERT_TRUE(derived_deep->GetSurfaceMaterial(0).IsValid());
    EXPECT_NE(derived_deep->GetSurfaceMaterial(0).Get(), pbr_mat.Get());

    std::unordered_set<ObjectID> isolated_ids;
    auto derived_isolated =
            dynamic_pointer_cast<TaggedTestArrayMesh>(derived_mesh->IsolateForRuntimeScene(&isolated_ids));
    ASSERT_TRUE(derived_isolated.IsValid());
    EXPECT_EQ(derived_isolated->GetType(), Type::get<TaggedTestArrayMesh>());
    EXPECT_EQ(derived_isolated->GetCustomTag(), "robot_arm_v2");
    EXPECT_EQ(derived_isolated->GetActiveSurfaceCount(), 1);
    EXPECT_EQ(derived_isolated->GetGeometry(), derived_mesh->GetGeometry());
    EXPECT_EQ(derived_isolated->GetGeometryCacheId(), derived_mesh->GetGeometryCacheId());
    ASSERT_TRUE(derived_isolated->GetSurfaceMaterial(0).IsValid());
    EXPECT_NE(derived_isolated->GetSurfaceMaterial(0).Get(), pbr_mat.Get());
    EXPECT_TRUE(isolated_ids.contains(derived_isolated->GetInstanceId()));
    EXPECT_TRUE(isolated_ids.contains(derived_isolated->GetSurfaceMaterial(0)->GetInstanceId()));
}

TEST(TestResource, p13c_cyclic_deep_clone_failure_cleans_up_partial_clones_without_leaking) {
    using namespace gobot;
    auto render_server = std::make_unique<RenderServer>();

    const int baseline_live = CyclicCloneTestResource::live_count.load(std::memory_order_relaxed);
    {
        // Case 1: A -> B -> A cycle where B succeeds first (creating A_clone <-> B_clone) and then A's bad child fails.
        auto a = MakeRef<CyclicCloneTestResource>();
        auto b = MakeRef<CyclicCloneTestResource>();
        auto unclonable = MakeRef<ShaderMaterial>();
        a->SetPeer(b);
        b->SetPeer(a);
        a->SetBad(unclonable);

        const int live_before_clone = CyclicCloneTestResource::live_count.load(std::memory_order_relaxed);
        EXPECT_EQ(live_before_clone, baseline_live + 2);

        EXPECT_FALSE(a->Clone(true).IsValid());
        EXPECT_EQ(CyclicCloneTestResource::live_count.load(std::memory_order_relaxed), live_before_clone);

        std::unordered_set<ObjectID> created_ids;
        EXPECT_FALSE(a->CloneCollectingCreatedIds(true, &created_ids).IsValid());
        EXPECT_TRUE(created_ids.empty());
        EXPECT_EQ(CyclicCloneTestResource::live_count.load(std::memory_order_relaxed), live_before_clone);

        // Case 2: B fails after writing its back-link to A_clone.
        a->SetBad({});
        b->SetBad(unclonable);
        EXPECT_FALSE(a->Clone(true).IsValid());
        EXPECT_EQ(CyclicCloneTestResource::live_count.load(std::memory_order_relaxed), live_before_clone);

        // Break the test graph cycle before scope exit.
        a->SetPeer({});
        b->SetPeer({});
    }
    EXPECT_EQ(CyclicCloneTestResource::live_count.load(std::memory_order_relaxed), baseline_live);
}

TEST(TestResource, p13c_failed_deep_clone_handles_non_nullable_cycle_and_preserves_proxy_source_texture) {
    using namespace gobot;
    auto render_server = std::make_unique<RenderServer>();

    // 1. Strong Ref<Resource> cycles (including non-nullable setters and self-cycles) are rejected
    //    without leaking partial clones, whether or not an unrelated sibling fails.
    const int baseline_live = NonNullCyclicCloneTestResource::live_count.load(std::memory_order_relaxed);
    {
        auto a = MakeRef<NonNullCyclicCloneTestResource>();
        auto b = MakeRef<NonNullCyclicCloneTestResource>();
        auto unclonable = MakeRef<ShaderMaterial>();
        a->SetPeer(b);
        b->SetPeer(a);
        a->SetBad(unclonable);

        const int live_before = NonNullCyclicCloneTestResource::live_count.load(std::memory_order_relaxed);
        EXPECT_EQ(live_before, baseline_live + 2);

        EXPECT_FALSE(a->Clone(true).IsValid());
        EXPECT_EQ(NonNullCyclicCloneTestResource::live_count.load(std::memory_order_relaxed), live_before);

        a->SetBad({});
        b->SetBad(unclonable);
        EXPECT_FALSE(a->Clone(true).IsValid());
        EXPECT_EQ(NonNullCyclicCloneTestResource::live_count.load(std::memory_order_relaxed), live_before);

        // Even with no bad sibling, a strong Ref cycle A <-> B is rejected so dropping a clone can never leak.
        b->SetBad({});
        EXPECT_FALSE(a->Clone(true).IsValid());
        std::unordered_set<ObjectID> cyclic_ids;
        EXPECT_FALSE(a->CloneCollectingCreatedIds(true, &cyclic_ids).IsValid());
        EXPECT_TRUE(cyclic_ids.empty());
        EXPECT_EQ(NonNullCyclicCloneTestResource::live_count.load(std::memory_order_relaxed), live_before);

        // Self-cycle A -> A is also rejected cleanly.
        a->SetPeer(a);
        EXPECT_FALSE(a->Clone(true).IsValid());
        EXPECT_EQ(NonNullCyclicCloneTestResource::live_count.load(std::memory_order_relaxed), live_before);

        a->ForceClearPeerForTest();
        b->ForceClearPeerForTest();
    }
    EXPECT_EQ(NonNullCyclicCloneTestResource::live_count.load(std::memory_order_relaxed), baseline_live);

    // 1b. Runtime isolation also rejects strong Ref cycles without leaking.
    const int runtime_cycle_baseline = RuntimeCyclicTestResource::live_count.load(std::memory_order_relaxed);
    {
        auto a = MakeRef<RuntimeCyclicTestResource>();
        auto b = MakeRef<RuntimeCyclicTestResource>();
        a->SetPeer(b);
        b->SetPeer(a);
        std::unordered_set<ObjectID> isolated_ids;
        EXPECT_FALSE(a->IsolateForRuntimeScene(&isolated_ids).IsValid());
        EXPECT_TRUE(isolated_ids.empty());
        EXPECT_EQ(RuntimeCyclicTestResource::live_count.load(std::memory_order_relaxed),
                  runtime_cycle_baseline + 2);
        a->SetPeer({});
        b->SetPeer({});
    }
    EXPECT_EQ(RuntimeCyclicTestResource::live_count.load(std::memory_order_relaxed), runtime_cycle_baseline);

    // 2. Proxy property forwarding to a shared external sub-resource must never clear the shared source texture
    //    when a deep clone fails.
    auto shared_tex = MakeRef<Texture2D>();
    shared_tex->SetPathWithoutCache("res://p13c_proxy_shared_tex.jres");
    auto shared_holder = MakeRef<SharedTextureHolderTestResource>();
    shared_holder->SetPathWithoutCache("res://p13c_proxy_shared_holder.jres");
    shared_holder->SetTexture(shared_tex);

    auto proxy_owner = MakeRef<ProxyTextureCloneTestResource>();
    proxy_owner->SetSharedHolder(shared_holder);
    proxy_owner->SetBad(MakeRef<ShaderMaterial>());

    ProxyTextureCloneTestResource::proxy_setter_calls.store(0, std::memory_order_relaxed);
    EXPECT_FALSE(proxy_owner->Clone(true).IsValid());
    EXPECT_EQ(shared_holder->GetTexture().Get(), shared_tex.Get());
    EXPECT_EQ(ProxyTextureCloneTestResource::proxy_setter_calls.load(std::memory_order_relaxed), 0);
}

TEST(TestResource, p13c_nested_clone_honors_custom_clone_override_and_preserves_acyclic_dag_sharing) {
    using namespace gobot;

    const int custom_baseline = CustomNonReflectedCloneTestResource::live_count.load(std::memory_order_relaxed);
    const int holder_baseline = CustomCloneHolderTestResource::live_count.load(std::memory_order_relaxed);
    {
        auto shared_leaf = MakeRef<CustomNonReflectedCloneTestResource>();
        shared_leaf->SetLabel("shared_leaf");
        shared_leaf->SetHiddenState(777);

        auto left = MakeRef<CustomNonReflectedCloneTestResource>();
        left->SetLabel("left");
        left->SetHiddenState(111);
        left->SetChild(shared_leaf);

        auto right = MakeRef<CustomNonReflectedCloneTestResource>();
        right->SetLabel("right");
        right->SetHiddenState(222);
        right->SetChild(shared_leaf);

        auto root_holder = MakeRef<CustomCloneHolderTestResource>();
        root_holder->SetFirst(left);
        root_holder->SetSecond(right);

        // 1. Top-level CloneCollectingCreatedIds dispatches virtual Clone() once and preserves non-reflected state.
        CustomNonReflectedCloneTestResource::custom_clone_calls.store(0, std::memory_order_relaxed);
        std::unordered_set<ObjectID> leaf_ids;
        auto direct_leaf = dynamic_pointer_cast<CustomNonReflectedCloneTestResource>(
                shared_leaf->CloneCollectingCreatedIds(true, &leaf_ids));
        ASSERT_TRUE(direct_leaf.IsValid());
        EXPECT_EQ(CustomNonReflectedCloneTestResource::custom_clone_calls.load(std::memory_order_relaxed), 1);
        EXPECT_EQ(direct_leaf->GetLabel(), "shared_leaf");
        EXPECT_EQ(direct_leaf->GetHiddenState(), 777);
        EXPECT_TRUE(leaf_ids.contains(direct_leaf->GetInstanceId()));
        direct_leaf.Reset();

        // 2. Nested diamond DAG dispatches custom Clone() for left, right, and shared_leaf (once each),
        //    preserves non-reflected state, and preserves DAG sharing of cloned shared_leaf.
        CustomNonReflectedCloneTestResource::custom_clone_calls.store(0, std::memory_order_relaxed);
        std::unordered_set<ObjectID> dag_ids;
        auto cloned_root = dynamic_pointer_cast<CustomCloneHolderTestResource>(
                root_holder->CloneCollectingCreatedIds(true, &dag_ids));
        ASSERT_TRUE(cloned_root.IsValid());
        EXPECT_EQ(CustomNonReflectedCloneTestResource::custom_clone_calls.load(std::memory_order_relaxed), 3);

        auto cloned_left = dynamic_pointer_cast<CustomNonReflectedCloneTestResource>(cloned_root->GetFirst());
        auto cloned_right = dynamic_pointer_cast<CustomNonReflectedCloneTestResource>(cloned_root->GetSecond());
        ASSERT_TRUE(cloned_left.IsValid());
        ASSERT_TRUE(cloned_right.IsValid());
        EXPECT_NE(cloned_left.Get(), left.Get());
        EXPECT_NE(cloned_right.Get(), right.Get());
        EXPECT_EQ(cloned_left->GetLabel(), "left");
        EXPECT_EQ(cloned_left->GetHiddenState(), 111);
        EXPECT_EQ(cloned_right->GetLabel(), "right");
        EXPECT_EQ(cloned_right->GetHiddenState(), 222);

        auto cloned_leaf_from_left =
                dynamic_pointer_cast<CustomNonReflectedCloneTestResource>(cloned_left->GetChild());
        auto cloned_leaf_from_right =
                dynamic_pointer_cast<CustomNonReflectedCloneTestResource>(cloned_right->GetChild());
        ASSERT_TRUE(cloned_leaf_from_left.IsValid());
        ASSERT_TRUE(cloned_leaf_from_right.IsValid());
        EXPECT_NE(cloned_leaf_from_left.Get(), shared_leaf.Get());
        EXPECT_EQ(cloned_leaf_from_left.Get(), cloned_leaf_from_right.Get());
        EXPECT_EQ(cloned_leaf_from_left->GetLabel(), "shared_leaf");
        EXPECT_EQ(cloned_leaf_from_left->GetHiddenState(), 777);
        EXPECT_TRUE(dag_ids.contains(cloned_root->GetInstanceId()));
        EXPECT_TRUE(dag_ids.contains(cloned_left->GetInstanceId()));
        EXPECT_TRUE(dag_ids.contains(cloned_right->GetInstanceId()));
        EXPECT_TRUE(dag_ids.contains(cloned_leaf_from_left->GetInstanceId()));

        // Dropping the cloned DAG frees all cloned instances cleanly (no leaks).
        cloned_leaf_from_left.Reset();
        cloned_leaf_from_right.Reset();
        cloned_left.Reset();
        cloned_right.Reset();
        cloned_root.Reset();
        EXPECT_EQ(CustomNonReflectedCloneTestResource::live_count.load(std::memory_order_relaxed),
                  custom_baseline + 3);
        EXPECT_EQ(CustomCloneHolderTestResource::live_count.load(std::memory_order_relaxed),
                  holder_baseline + 1);

        // 3. Nested custom Clone() cycle (root_holder -> left -> shared_leaf -> left) is rejected without leaking.
        shared_leaf->SetChild(left);
        EXPECT_FALSE(root_holder->Clone(true).IsValid());
        EXPECT_EQ(CustomNonReflectedCloneTestResource::live_count.load(std::memory_order_relaxed),
                  custom_baseline + 3);
        EXPECT_EQ(CustomCloneHolderTestResource::live_count.load(std::memory_order_relaxed),
                  holder_baseline + 1);
        shared_leaf->SetChild({});
    }
    EXPECT_EQ(CustomNonReflectedCloneTestResource::live_count.load(std::memory_order_relaxed), custom_baseline);
    EXPECT_EQ(CustomCloneHolderTestResource::live_count.load(std::memory_order_relaxed), holder_baseline);
}

TEST(TestResource, p13c_custom_clone_reflected_mutations_and_successful_proxy_clone_isolation) {
    using namespace gobot;

    // 1. Custom Clone() modifying a reflected property must behave identically across
    //    direct Clone, CloneCollectingCreatedIds, nested Clone, and nested CloneCollectingCreatedIds.
    auto mutating = MakeRef<ReflectedMutatingCloneTestResource>();
    mutating->SetLabel("alpha");

    auto direct = dynamic_pointer_cast<ReflectedMutatingCloneTestResource>(mutating->Clone(true));
    ASSERT_TRUE(direct.IsValid());
    EXPECT_EQ(direct->GetLabel(), "alpha_cloned");

    std::unordered_set<ObjectID> direct_ids;
    auto tracked = dynamic_pointer_cast<ReflectedMutatingCloneTestResource>(
            mutating->CloneCollectingCreatedIds(true, &direct_ids));
    ASSERT_TRUE(tracked.IsValid());
    EXPECT_EQ(tracked->GetLabel(), "alpha_cloned");
    EXPECT_TRUE(direct_ids.contains(tracked->GetInstanceId()));

    auto holder = MakeRef<CustomCloneHolderTestResource>();
    holder->SetFirst(mutating);
    holder->SetSecond(mutating);

    auto nested = dynamic_pointer_cast<CustomCloneHolderTestResource>(holder->Clone(true));
    ASSERT_TRUE(nested.IsValid());
    auto nested_first = dynamic_pointer_cast<ReflectedMutatingCloneTestResource>(nested->GetFirst());
    auto nested_second = dynamic_pointer_cast<ReflectedMutatingCloneTestResource>(nested->GetSecond());
    ASSERT_TRUE(nested_first.IsValid());
    ASSERT_EQ(nested_first.Get(), nested_second.Get());
    EXPECT_EQ(nested_first->GetLabel(), "alpha_cloned");

    std::unordered_set<ObjectID> nested_ids;
    auto nested_tracked = dynamic_pointer_cast<CustomCloneHolderTestResource>(
            holder->CloneCollectingCreatedIds(true, &nested_ids));
    ASSERT_TRUE(nested_tracked.IsValid());
    auto nested_tracked_first =
            dynamic_pointer_cast<ReflectedMutatingCloneTestResource>(nested_tracked->GetFirst());
    ASSERT_TRUE(nested_tracked_first.IsValid());
    EXPECT_EQ(nested_tracked_first->GetLabel(), "alpha_cloned");
    EXPECT_TRUE(nested_ids.contains(nested_tracked->GetInstanceId()));
    EXPECT_TRUE(nested_ids.contains(nested_tracked_first->GetInstanceId()));

    // 2. Successful deep clone with holder registered BEFORE proxy properties must never overwrite
    //    a shared external holder's texture (even when the held texture is built-in or external).
    auto builtin_tex = MakeRef<Texture2D>();
    builtin_tex->SetMinFilter(TextureFilter::Nearest);
    auto ext_holder = MakeRef<SharedTextureHolderTestResource>();
    ext_holder->SetPathWithoutCache("res://p13c_holder_first_ext_holder.jres");
    ext_holder->SetTexture(builtin_tex);

    auto proxy_owner = MakeRef<HolderFirstProxyTextureTestResource>();
    proxy_owner->SetSharedHolder(ext_holder);

    HolderFirstProxyTextureTestResource::proxy_setter_calls.store(0, std::memory_order_relaxed);
    HolderFirstProxyTextureTestResource::filter_setter_calls.store(0, std::memory_order_relaxed);
    std::unordered_set<ObjectID> proxy_ids;
    auto cloned_proxy = dynamic_pointer_cast<HolderFirstProxyTextureTestResource>(
            proxy_owner->CloneCollectingCreatedIds(true, &proxy_ids));
    ASSERT_TRUE(cloned_proxy.IsValid());
    EXPECT_EQ(ext_holder->GetTexture().Get(), builtin_tex.Get());
    EXPECT_EQ(builtin_tex->GetMinFilter(), TextureFilter::Nearest);
    EXPECT_EQ(cloned_proxy->GetSharedHolder().Get(), ext_holder.Get());
    EXPECT_EQ(HolderFirstProxyTextureTestResource::proxy_setter_calls.load(std::memory_order_relaxed), 0);
    EXPECT_EQ(HolderFirstProxyTextureTestResource::filter_setter_calls.load(std::memory_order_relaxed), 0);
    EXPECT_TRUE(cloned_proxy->IsRuntimePropertyReadOnly("proxy_texture"));
    EXPECT_TRUE(cloned_proxy->IsRuntimePropertyReadOnly("proxy_min_filter"));
    EXPECT_FALSE(cloned_proxy->IsRuntimePropertyReadOnly("shared_holder"));
    // Pruned out_created_ids must only report live owned clones, never dropped orphan textures.
    EXPECT_EQ(proxy_ids.size(), 1u);
    EXPECT_TRUE(proxy_ids.contains(cloned_proxy->GetInstanceId()));
    for (const ObjectID created_id : proxy_ids) {
        EXPECT_NE(ObjectDB::GetInstance(created_id), nullptr);
    }

    // External texture inside external holder also avoids proxy writes.
    auto ext_tex = MakeRef<Texture2D>();
    ext_tex->SetPathWithoutCache("res://p13c_holder_first_ext_tex.jres");
    ext_tex->SetMinFilter(TextureFilter::Nearest);
    ext_holder->SetTexture(ext_tex);
    HolderFirstProxyTextureTestResource::proxy_setter_calls.store(0, std::memory_order_relaxed);
    HolderFirstProxyTextureTestResource::filter_setter_calls.store(0, std::memory_order_relaxed);
    auto cloned_ext_proxy = dynamic_pointer_cast<HolderFirstProxyTextureTestResource>(proxy_owner->Clone(true));
    ASSERT_TRUE(cloned_ext_proxy.IsValid());
    EXPECT_EQ(ext_holder->GetTexture().Get(), ext_tex.Get());
    EXPECT_EQ(HolderFirstProxyTextureTestResource::proxy_setter_calls.load(std::memory_order_relaxed), 0);
    EXPECT_EQ(HolderFirstProxyTextureTestResource::filter_setter_calls.load(std::memory_order_relaxed), 0);

    // Built-in holder + built-in texture still clones cleanly without touching source holder.
    auto builtin_holder = MakeRef<SharedTextureHolderTestResource>();
    builtin_holder->SetTexture(builtin_tex);
    proxy_owner->SetSharedHolder(builtin_holder);
    HolderFirstProxyTextureTestResource::proxy_setter_calls.store(0, std::memory_order_relaxed);
    auto cloned_builtin_proxy = dynamic_pointer_cast<HolderFirstProxyTextureTestResource>(proxy_owner->Clone(true));
    ASSERT_TRUE(cloned_builtin_proxy.IsValid());
    EXPECT_EQ(builtin_holder->GetTexture().Get(), builtin_tex.Get());
    ASSERT_TRUE(cloned_builtin_proxy->GetSharedHolder().IsValid());
    EXPECT_NE(cloned_builtin_proxy->GetSharedHolder().Get(), builtin_holder.Get());
    ASSERT_TRUE(cloned_builtin_proxy->GetSharedHolder()->GetTexture().IsValid());
    EXPECT_NE(cloned_builtin_proxy->GetSharedHolder()->GetTexture().Get(), builtin_tex.Get());
    EXPECT_EQ(HolderFirstProxyTextureTestResource::proxy_setter_calls.load(std::memory_order_relaxed), 0);
    EXPECT_FALSE(cloned_builtin_proxy->IsRuntimePropertyReadOnly("proxy_texture"));
    EXPECT_FALSE(cloned_builtin_proxy->IsRuntimePropertyReadOnly("proxy_min_filter"));
}

TEST(TestResource, p13c_runtime_isolation_respects_proxy_guard_and_prunes_orphan_ids) {
    using namespace gobot;

    auto material = MakeRef<PBRMaterial3D>();
    material->SetAlbedo(Color(0.2f, 0.4f, 0.6f, 1.0f));
    auto holder = MakeRef<RuntimeProxyMaterialHolderTestResource>();
    holder->SetPathWithoutCache("res://p13c_runtime_shared_holder.jres");
    holder->SetMaterial(material);

    // 1. Default Resource::IsolateForRuntimeScene() must NOT write cloned material back into an
    //    uncloned shared holder via a proxy setter, and must prune orphaned speculative clone IDs.
    auto owner = MakeRef<RuntimeProxyMaterialOwnerTestResource>();
    owner->SetHolder(holder);

    auto deep_clone = owner->Clone(true);
    ASSERT_TRUE(deep_clone.IsValid());
    ASSERT_EQ(holder->GetMaterial().Get(), material.Get());

    RuntimeProxyMaterialOwnerTestResource::proxy_setter_calls.store(0, std::memory_order_relaxed);
    std::unordered_set<ObjectID> created_ids;
    auto isolated = dynamic_pointer_cast<RuntimeProxyMaterialOwnerTestResource>(
            owner->IsolateForRuntimeScene(&created_ids));
    ASSERT_TRUE(isolated.IsValid());
    EXPECT_EQ(holder->GetMaterial().Get(), material.Get());
    EXPECT_EQ(isolated->GetHolder().Get(), holder.Get());
    EXPECT_EQ(RuntimeProxyMaterialOwnerTestResource::proxy_setter_calls.load(std::memory_order_relaxed), 0);
    EXPECT_FALSE(created_ids.contains(material->GetInstanceId()));
    EXPECT_FALSE(created_ids.contains(holder->GetInstanceId()));
    EXPECT_EQ(created_ids.size(), 1u);
    EXPECT_TRUE(created_ids.contains(isolated->GetInstanceId()));
    EXPECT_TRUE(isolated->IsRuntimePropertyReadOnly("proxy_material"));
    EXPECT_FALSE(isolated->IsRuntimePropertyReadOnly("holder"));
    EXPECT_FALSE(isolated->IsRuntimePropertyReadOnly("direct_material"));
    for (const ObjectID created_id : created_ids) {
        EXPECT_NE(ObjectDB::GetInstance(created_id), nullptr);
    }

    // 2. Mixed DAG: when the same material is ALSO held via a real owned property, runtime isolation
    //    isolates the owned slot and tracks its ID while leaving the shared external holder untouched.
    owner->SetDirectMaterial(material);
    RuntimeProxyMaterialOwnerTestResource::proxy_setter_calls.store(0, std::memory_order_relaxed);
    std::unordered_set<ObjectID> mixed_ids;
    auto isolated_mixed = dynamic_pointer_cast<RuntimeProxyMaterialOwnerTestResource>(
            owner->IsolateForRuntimeScene(&mixed_ids));
    ASSERT_TRUE(isolated_mixed.IsValid());
    EXPECT_EQ(holder->GetMaterial().Get(), material.Get());
    EXPECT_EQ(RuntimeProxyMaterialOwnerTestResource::proxy_setter_calls.load(std::memory_order_relaxed), 0);
    ASSERT_TRUE(isolated_mixed->GetDirectMaterial().IsValid());
    EXPECT_NE(isolated_mixed->GetDirectMaterial().Get(), material.Get());
    EXPECT_FALSE(mixed_ids.contains(material->GetInstanceId()));
    EXPECT_EQ(mixed_ids.size(), 2u);
    EXPECT_TRUE(mixed_ids.contains(isolated_mixed->GetInstanceId()));
    EXPECT_TRUE(mixed_ids.contains(isolated_mixed->GetDirectMaterial()->GetInstanceId()));
    EXPECT_TRUE(isolated_mixed->IsRuntimePropertyReadOnly("proxy_material"));
    EXPECT_FALSE(isolated_mixed->IsRuntimePropertyReadOnly("direct_material"));

    // 3. Subclass overriding Clone(bool) and delegating to Resource::Clone() keeps non-reflected
    //    state during IsolateForRuntimeScene() AND still enforces proxy-alias write protection.
    auto custom_owner = MakeRef<CustomRuntimeProxyMaterialOwnerTestResource>();
    custom_owner->SetHolder(holder);
    custom_owner->SetHiddenTag(4242);
    RuntimeProxyMaterialOwnerTestResource::proxy_setter_calls.store(0, std::memory_order_relaxed);
    std::unordered_set<ObjectID> custom_ids;
    auto isolated_custom = dynamic_pointer_cast<CustomRuntimeProxyMaterialOwnerTestResource>(
            custom_owner->IsolateForRuntimeScene(&custom_ids));
    ASSERT_TRUE(isolated_custom.IsValid());
    EXPECT_EQ(isolated_custom->GetHiddenTag(), 4242);
    EXPECT_EQ(holder->GetMaterial().Get(), material.Get());
    EXPECT_EQ(RuntimeProxyMaterialOwnerTestResource::proxy_setter_calls.load(std::memory_order_relaxed), 0);
    EXPECT_EQ(custom_ids.size(), 1u);
    EXPECT_TRUE(custom_ids.contains(isolated_custom->GetInstanceId()));

    // 4. Reverse RTTR registration order (proxy_material BEFORE holder) on default/delegating
    //    Clone still skips proxy_material with zero setter calls and isolates direct_material.
    auto reverse_owner = MakeRef<ReverseOrderDelegatingProxyMaterialOwnerTestResource>();
    reverse_owner->SetHolder(holder);
    reverse_owner->SetDirectMaterial(material);
    ReverseOrderDelegatingProxyMaterialOwnerTestResource::proxy_setter_calls.store(0, std::memory_order_relaxed);
    std::unordered_set<ObjectID> reverse_ids;
    auto isolated_reverse = dynamic_pointer_cast<ReverseOrderDelegatingProxyMaterialOwnerTestResource>(
            reverse_owner->IsolateForRuntimeScene(&reverse_ids));
    ASSERT_TRUE(isolated_reverse.IsValid());
    EXPECT_EQ(holder->GetMaterial().Get(), material.Get());
    EXPECT_EQ(ReverseOrderDelegatingProxyMaterialOwnerTestResource::proxy_setter_calls.load(std::memory_order_relaxed), 0);
    EXPECT_FALSE(reverse_ids.contains(material->GetInstanceId()));
    ASSERT_TRUE(isolated_reverse->GetDirectMaterial().IsValid());
    EXPECT_NE(isolated_reverse->GetDirectMaterial().Get(), material.Get());
    EXPECT_EQ(reverse_ids.size(), 2u);
    EXPECT_TRUE(reverse_ids.contains(isolated_reverse->GetInstanceId()));
    EXPECT_TRUE(reverse_ids.contains(isolated_reverse->GetDirectMaterial()->GetInstanceId()));
    EXPECT_TRUE(isolated_reverse->IsRuntimePropertyReadOnly("proxy_material"));
    EXPECT_FALSE(isolated_reverse->IsRuntimePropertyReadOnly("direct_material"));

    // 5. Subclass implementing Clone(false) independently (without delegating to Resource::Clone)
    //    never triggers speculative reflective setter writes or trial-write/rollback. Its shared
    //    references stay untouched and untracked in created_ids (keeping them read-only in Play).
    auto independent_owner = MakeRef<IndependentShallowProxyMaterialOwnerTestResource>();
    independent_owner->SetHolder(holder);
    independent_owner->SetDirectMaterial(material);
    independent_owner->SetHiddenTag(7788);
    RuntimeProxyMaterialOwnerTestResource::proxy_setter_calls.store(0, std::memory_order_relaxed);
    std::unordered_set<ObjectID> independent_ids;
    auto isolated_independent = dynamic_pointer_cast<IndependentShallowProxyMaterialOwnerTestResource>(
            independent_owner->IsolateForRuntimeScene(&independent_ids));
    ASSERT_TRUE(isolated_independent.IsValid());
    EXPECT_EQ(isolated_independent->GetHiddenTag(), 7788);
    EXPECT_EQ(holder->GetMaterial().Get(), material.Get());
    EXPECT_EQ(isolated_independent->GetHolder().Get(), holder.Get());
    EXPECT_EQ(isolated_independent->GetDirectMaterial().Get(), material.Get());
    EXPECT_EQ(RuntimeProxyMaterialOwnerTestResource::proxy_setter_calls.load(std::memory_order_relaxed), 0);
    EXPECT_FALSE(independent_ids.contains(material->GetInstanceId()));
    EXPECT_FALSE(independent_ids.contains(holder->GetMaterial()->GetInstanceId()));
    EXPECT_EQ(independent_ids.size(), 1u);
    EXPECT_TRUE(independent_ids.contains(isolated_independent->GetInstanceId()));
    EXPECT_TRUE(isolated_independent->IsRuntimePropertyReadOnly("proxy_material"));

    // 6. Independent shallow clone proxying to a hidden unreflected dual-surface ArrayMesh must
    //    NEVER trial-write its setter (which would clobber surface 1's distinct material and bump
    //    revision), both when the hidden mesh defaults to null and when pre-allocated in the ctor.
    auto make_dual_surface_mesh = []() {
        auto mesh = MakeRef<ArrayMesh>();
        mesh->SetPathWithoutCache("res://p13c_hidden_shared_array_mesh.jres");
        auto first = MakeRef<PBRMaterial3D>();
        auto second = MakeRef<PBRMaterial3D>();
        mesh->SetMaterial(first);
        MeshSurfaceData surface;
        surface.vertices = {Vector3::Zero(), Vector3::UnitX(), Vector3::UnitY()};
        surface.indices = {0, 1, 2};
        surface.material = first;
        MeshSurfaceList surfaces{surface, surface};
        surfaces[1].material = second;
        mesh->SetSurfaces(surfaces);
        return std::tuple{mesh, first, second};
    };

    {
        auto [mesh, first, second] = make_dual_surface_mesh();
        ASSERT_EQ(mesh->GetSurfaceMaterials().size(), 2u);
        ASSERT_EQ(mesh->GetSurfaceMaterials()[0].Get(), first.Get());
        ASSERT_EQ(mesh->GetSurfaceMaterials()[1].Get(), second.Get());
        const std::uint64_t revision_before = mesh->GetRevision();

        auto hidden_proxy = MakeRef<HiddenMeshProxyTestResource>();
        hidden_proxy->hidden_mesh = mesh;
        HiddenMeshProxyTestResource::material_setter_calls.store(0, std::memory_order_relaxed);
        std::unordered_set<ObjectID> hidden_ids;
        auto isolated_hidden = dynamic_pointer_cast<HiddenMeshProxyTestResource>(
                hidden_proxy->IsolateForRuntimeScene(&hidden_ids));
        ASSERT_TRUE(isolated_hidden.IsValid());
        EXPECT_EQ(HiddenMeshProxyTestResource::material_setter_calls.load(std::memory_order_relaxed), 0);
        EXPECT_EQ(mesh->GetMaterial().Get(), first.Get());
        EXPECT_EQ(mesh->GetSurfaceMaterials()[0].Get(), first.Get());
        EXPECT_EQ(mesh->GetSurfaceMaterials()[1].Get(), second.Get());
        EXPECT_EQ(mesh->GetRevision(), revision_before);
        EXPECT_EQ(hidden_ids.size(), 1u);
        EXPECT_TRUE(hidden_ids.contains(isolated_hidden->GetInstanceId()));
        EXPECT_FALSE(hidden_ids.contains(mesh->GetInstanceId()));
        EXPECT_FALSE(hidden_ids.contains(first->GetInstanceId()));
        EXPECT_TRUE(isolated_hidden->IsRuntimePropertyReadOnly("material"));
    }

    {
        auto [mesh, first, second] = make_dual_surface_mesh();
        const std::uint64_t revision_before = mesh->GetRevision();

        auto prealloc_proxy = MakeRef<PreallocatedHiddenMeshProxyTestResource>();
        prealloc_proxy->hidden_mesh = mesh;
        PreallocatedHiddenMeshProxyTestResource::material_setter_calls.store(0, std::memory_order_relaxed);
        std::unordered_set<ObjectID> prealloc_ids;
        auto isolated_prealloc = dynamic_pointer_cast<PreallocatedHiddenMeshProxyTestResource>(
                prealloc_proxy->IsolateForRuntimeScene(&prealloc_ids));
        ASSERT_TRUE(isolated_prealloc.IsValid());
        EXPECT_EQ(PreallocatedHiddenMeshProxyTestResource::material_setter_calls.load(std::memory_order_relaxed), 0);
        EXPECT_EQ(mesh->GetMaterial().Get(), first.Get());
        EXPECT_EQ(mesh->GetSurfaceMaterials()[0].Get(), first.Get());
        EXPECT_EQ(mesh->GetSurfaceMaterials()[1].Get(), second.Get());
        EXPECT_EQ(mesh->GetRevision(), revision_before);
        EXPECT_EQ(prealloc_ids.size(), 1u);
        EXPECT_TRUE(prealloc_ids.contains(isolated_prealloc->GetInstanceId()));
        EXPECT_TRUE(isolated_prealloc->IsRuntimePropertyReadOnly("material"));
    }

    // 7. Explicit IsolateForRuntimeSceneWithVisited() hook isolates hidden ArrayMesh cleanly,
    //    sharing immutable MeshGeometry while giving the runtime clone independent surface materials.
    {
        auto [mesh, first, second] = make_dual_surface_mesh();
        const std::uint64_t revision_before = mesh->GetRevision();

        auto explicit_owner = MakeRef<ExplicitHiddenMeshIsolationTestResource>();
        explicit_owner->hidden_mesh = mesh;
        std::unordered_set<ObjectID> explicit_ids;
        auto isolated_explicit = dynamic_pointer_cast<ExplicitHiddenMeshIsolationTestResource>(
                explicit_owner->IsolateForRuntimeScene(&explicit_ids));
        ASSERT_TRUE(isolated_explicit.IsValid());
        ASSERT_TRUE(isolated_explicit->hidden_mesh.IsValid());
        EXPECT_NE(isolated_explicit->hidden_mesh.Get(), mesh.Get());
        EXPECT_EQ(isolated_explicit->hidden_mesh->GetGeometry(), mesh->GetGeometry());
        ASSERT_EQ(isolated_explicit->hidden_mesh->GetSurfaceMaterials().size(), 2u);
        EXPECT_NE(isolated_explicit->hidden_mesh->GetSurfaceMaterials()[0].Get(), first.Get());
        EXPECT_NE(isolated_explicit->hidden_mesh->GetSurfaceMaterials()[1].Get(), second.Get());
        EXPECT_NE(isolated_explicit->hidden_mesh->GetSurfaceMaterials()[0].Get(),
                  isolated_explicit->hidden_mesh->GetSurfaceMaterials()[1].Get());
        EXPECT_EQ(mesh->GetMaterial().Get(), first.Get());
        EXPECT_EQ(mesh->GetSurfaceMaterials()[0].Get(), first.Get());
        EXPECT_EQ(mesh->GetSurfaceMaterials()[1].Get(), second.Get());
        EXPECT_EQ(mesh->GetRevision(), revision_before);
        EXPECT_TRUE(explicit_ids.contains(isolated_explicit->GetInstanceId()));
        EXPECT_TRUE(explicit_ids.contains(isolated_explicit->hidden_mesh->GetInstanceId()));
        EXPECT_FALSE(explicit_ids.contains(mesh->GetInstanceId()));
        EXPECT_FALSE(explicit_ids.contains(first->GetInstanceId()));
        EXPECT_FALSE(explicit_ids.contains(second->GetInstanceId()));
        EXPECT_FALSE(isolated_explicit->IsRuntimePropertyReadOnly("material"));
    }
}
