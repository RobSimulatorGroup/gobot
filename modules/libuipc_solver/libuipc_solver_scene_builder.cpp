/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "libuipc_solver_session.hpp"

#include <uipc/builtin/attribute_name.h>
#include <uipc/constitution/affine_body_constitution.h>
#include <uipc/constitution/affine_body_driving_prismatic_joint.h>
#include <uipc/constitution/affine_body_driving_revolute_joint.h>
#include <uipc/constitution/affine_body_prismatic_joint.h>
#include <uipc/constitution/affine_body_revolute_joint.h>
#include <uipc/constitution/discrete_shell_bending.h>
#include <uipc/constitution/elastic_moduli.h>
#include <uipc/constitution/finite_element_external_force.h>
#include <uipc/constitution/soft_position_constraint.h>
#include <uipc/constitution/soft_transform_constraint.h>
#include <uipc/constitution/stable_neo_hookean.h>
#include <uipc/constitution/strain_limiting_baraff_witkin.h>
#include <uipc/core/scene.h>
#include <uipc/geometry/utils/affine_body/affine_body_from_rigid_body.h>
#include <uipc/geometry/utils/factory.h>
#include <uipc/geometry/utils/label_surface.h>
#include <uipc/geometry/utils/label_triangle_orient.h>

#include <Eigen/Geometry>
#include <Eigen/LU>
#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gobot::libuipc_solver {
namespace {

using Json = nlohmann::json;
using uipc::Float;
using uipc::IndexT;
using uipc::Matrix3x3;
using uipc::Matrix4x4;
using uipc::S;
using uipc::Vector2;
using uipc::Vector3;
using uipc::Vector3i;
using uipc::Vector4i;
using uipc::constitution::AffineBodyConstitution;
using uipc::constitution::AffineBodyDrivingPrismaticJoint;
using uipc::constitution::AffineBodyDrivingRevoluteJoint;
using uipc::constitution::AffineBodyPrismaticJoint;
using uipc::constitution::AffineBodyRevoluteJoint;
using uipc::constitution::DiscreteShellBending;
using uipc::constitution::ElasticModuli;
using uipc::constitution::ElasticModuli2D;
using uipc::constitution::FiniteElementExternalForce;
using uipc::constitution::SoftPositionConstraint;
using uipc::constitution::SoftTransformConstraint;
using uipc::constitution::StableNeoHookean;
using uipc::constitution::StrainLimitingBaraffWitkinShell;
using uipc::core::ContactElement;
using uipc::core::SubsceneElement;
using uipc::geometry::SimplicialComplex;
using uipc::geometry::SimplicialComplexSlot;
using uipc::geometry::label_surface;
using uipc::geometry::label_triangle_orient;
using uipc::geometry::tetmesh;
using uipc::geometry::trimesh;
using uipc::geometry::view;

}  // namespace

TriangleMeshData Session::DecodeCollisionShape(
        const Json& shape, std::string_view description) const {
    const std::string type = shape.at("shape_type").get<std::string>();
    if (type == "box") {
        return MakeBox(ParseVector3(shape.at("size"), "box size"));
    }
    if (type == "sphere") {
        return MakeSphere(shape.at("radius").get<double>());
    }
    if (type == "capsule") {
        return MakeCapsule(shape.at("radius").get<double>(),
                           shape.at("height").get<double>());
    }
    if (type == "cylinder") {
        return MakeCylinder(shape.at("radius").get<double>(),
                            shape.at("height").get<double>());
    }
    if (type == "triangle_mesh") {
        const std::string blob_id =
                shape.at("mesh_blob").get<std::string>();
        const IpcSolverArtifactBlobView& blob = FindBlob(
                blob_id, kTriangleEncoding, description);
        TriangleMeshData mesh = DecodeTriangleMesh(
                std::span<const std::uint8_t>(blob.data, blob.size));
        if (mesh.vertices.size() !=
                    shape.at("vertex_count").get<std::size_t>() ||
            mesh.triangles.size() !=
                    shape.at("triangle_count").get<std::size_t>()) {
            throw std::runtime_error(
                    std::string(description) +
                    " metadata does not match its blob");
        }
        return mesh;
    }
    throw std::runtime_error(
            "libuipc Gobot adapter does not support collision shape '" +
            type + "'");
}

Json Session::SelectExternalAffineRobots(const Json& manifest) {
    const Json& robots = manifest.at("robots");
    const Json& couplings = manifest.at("couplings");
    if (!robots.is_array() || !couplings.is_array()) {
        throw std::runtime_error(
                "IPC robot and PhysicsCoupling tables must be arrays");
    }
    if (couplings.empty()) {
        return Json::array();
    }

    struct RobotLinkRecord {
        const Json* robot;
        const Json* link;
    };
    std::unordered_map<std::string, RobotLinkRecord> links_by_path;
    for (const Json& robot : robots) {
        if (!robot.contains("links") || !robot.at("links").is_array()) {
            throw std::runtime_error("IPC robot table contains invalid links");
        }
        for (const Json& link : robot.at("links")) {
            const std::string path = link.at("path").get<std::string>();
            if (!links_by_path.emplace(
                        path, RobotLinkRecord{&robot, &link}).second) {
                throw std::runtime_error(
                        "IPC schema v3 contains duplicate Robot3D Link3D paths");
            }
        }
    }

    Json selected = Json::array();
    std::unordered_set<std::string> coupling_paths;
    std::unordered_set<std::string> link_paths;
    std::string previous_coupling_path;
    for (std::size_t proxy_index = 0; proxy_index < couplings.size();
         ++proxy_index) {
        const Json& coupling = couplings.at(proxy_index);
        const std::string coupling_path =
                coupling.at("coupling_path").get<std::string>();
        const std::string link_path =
                coupling.at("link_path").get<std::string>();
        if (coupling_path.empty() || link_path.empty() ||
            !coupling_paths.insert(coupling_path).second ||
            !link_paths.insert(link_path).second) {
            throw std::runtime_error(
                    "IPC schema v3 PhysicsCoupling paths must be non-empty and unique");
        }
        if (proxy_index != 0 && previous_coupling_path > coupling_path) {
            throw std::runtime_error(
                    "IPC schema v3 PhysicsCoupling table is not canonically sorted");
        }
        previous_coupling_path = coupling_path;
        if (coupling.at("proxy_index").get<std::size_t>() != proxy_index) {
            throw std::runtime_error(
                    "IPC schema v3 PhysicsCoupling proxy indices must be contiguous");
        }
        const std::string mode = coupling.at("mode").get<std::string>();
        const double force_scale = coupling.at("force_scale").get<double>();
        const double torque_scale = coupling.at("torque_scale").get<double>();
        if ((mode != "OneWay" && mode != "TwoWay") ||
            !std::isfinite(force_scale) || force_scale < 0.0 ||
            !std::isfinite(torque_scale) || torque_scale < 0.0) {
            throw std::runtime_error(
                    "IPC schema v3 PhysicsCoupling mode or wrench scale is invalid");
        }
        const auto found = links_by_path.find(link_path);
        if (found == links_by_path.end()) {
            throw std::runtime_error(
                    "IPC schema v3 PhysicsCoupling references an unknown Link3D path");
        }
        const Json& robot = *found->second.robot;
        Json link = *found->second.link;
        if (coupling.at("robot_name").get<std::string>() !=
                    robot.at("name").get<std::string>() ||
            coupling.at("link_name").get<std::string>() !=
                    link.at("name").get<std::string>()) {
            throw std::runtime_error(
                    "IPC schema v3 PhysicsCoupling names do not match its Link3D path");
        }
        const bool has_enabled_collision = std::ranges::any_of(
                link.at("collision_shapes"), [](const Json& shape) {
                    return !shape.value("disabled", false);
                });
        if (!has_enabled_collision) {
            throw std::runtime_error(
                    "IPC schema v3 PhysicsCoupling target has no enabled collision shape");
        }
        link["external_proxy_mode"] = mode;
        selected.push_back({
                {"joints", Json::array()},
                {"kind", robot.value("kind", "articulation")},
                {"links", Json::array({std::move(link)})},
                {"name", robot.at("name")},
                {"path", robot.at("path")},
                {"root_link_paths", Json::array({link_path})},
                {"transform", robot.at("transform")}});
    }
    return selected;
}

std::vector<DeformableAttachmentSpec> Session::ParseDeformableAttachments(
        const Json& bodies,
        const Json& couplings,
        const Json& attachments) {
    if (!attachments.is_array()) {
        throw std::runtime_error(
                "IPC deformable attachment table must be an array");
    }
    if (attachments.empty()) {
        return {};
    }
    if (!bodies.is_array() || !couplings.is_array()) {
        throw std::runtime_error(
                "IPC deformable attachments require body and coupling tables");
    }

    std::unordered_map<std::string, std::size_t> body_vertex_counts;
    for (const Json& body : bodies) {
        body_vertex_counts.emplace(
                body.at("path").get<std::string>(),
                body.at("vertex_count").get<std::size_t>());
    }
    std::unordered_map<std::string, std::size_t> proxy_indices;
    for (const Json& coupling : couplings) {
        proxy_indices.emplace(
                coupling.at("link_path").get<std::string>(),
                coupling.at("proxy_index").get<std::size_t>());
    }

    std::vector<DeformableAttachmentSpec> result;
    result.reserve(attachments.size());
    std::unordered_set<std::string> paths;
    std::unordered_set<std::string> attached_vertices;
    std::string previous_path;
    for (const Json& attachment : attachments) {
        const std::string path =
                attachment.at("attachment_path").get<std::string>();
        const std::string body_path =
                attachment.at("deformable_body_path").get<std::string>();
        const std::string link_path =
                attachment.at("rigid_link_path").get<std::string>();
        const auto body = body_vertex_counts.find(body_path);
        const auto proxy = proxy_indices.find(link_path);
        if (path.empty() || !paths.insert(path).second ||
            (!previous_path.empty() && previous_path > path)) {
            throw std::runtime_error(
                    "IPC deformable attachment paths must be unique and canonically sorted");
        }
        previous_path = path;
        if (body == body_vertex_counts.end() || proxy == proxy_indices.end()) {
            throw std::runtime_error(
                    "IPC deformable attachment references an unknown body or coupling");
        }
        const std::size_t proxy_index =
                attachment.at("proxy_index").get<std::size_t>();
        const double strength_rate =
                attachment.at("strength_rate").get<double>();
        const Json& indices = attachment.at("vertex_indices");
        if (proxy_index != proxy->second || !std::isfinite(strength_rate) ||
            strength_rate <= 0.0 || !indices.is_array() || indices.empty()) {
            throw std::runtime_error(
                    "IPC deformable attachment has invalid proxy, strength, or vertices");
        }

        DeformableAttachmentSpec spec;
        spec.path = path;
        spec.deformable_path = body_path;
        spec.rigid_link_path = link_path;
        spec.proxy_index = proxy_index;
        spec.strength_rate = strength_rate;
        IndexT previous_vertex = -1;
        for (const Json& value : indices) {
            const std::size_t vertex = value.get<std::size_t>();
            if (vertex >= body->second ||
                (previous_vertex >= 0 &&
                 vertex <= static_cast<std::size_t>(previous_vertex))) {
                throw std::runtime_error(
                        "IPC deformable attachment vertices must be sorted, unique, and in range");
            }
            const std::string vertex_key =
                    fmt::format("{}#{}", body_path, vertex);
            if (!attached_vertices.insert(vertex_key).second) {
                throw std::runtime_error(
                        "IPC deformable vertex is assigned to multiple attachments");
            }
            previous_vertex = static_cast<IndexT>(vertex);
            spec.vertex_indices.push_back(previous_vertex);
        }
        result.push_back(std::move(spec));
    }
    return result;
}

std::vector<double> Session::ComputeVertexMasses(
        const TetMeshData& mesh, double density) {
    std::vector<double> masses(mesh.vertices.size(), 0.0);
    for (const Vector4i& tetrahedron : mesh.tetrahedra) {
        const Vector3& p0 = mesh.vertices[static_cast<std::size_t>(tetrahedron[0])];
        const Vector3& p1 = mesh.vertices[static_cast<std::size_t>(tetrahedron[1])];
        const Vector3& p2 = mesh.vertices[static_cast<std::size_t>(tetrahedron[2])];
        const Vector3& p3 = mesh.vertices[static_cast<std::size_t>(tetrahedron[3])];
        const double volume =
                (p1 - p0).dot((p2 - p0).cross(p3 - p0)) / 6.0;
        if (!std::isfinite(volume) || volume <= 0.0) {
            throw std::runtime_error(
                    "IPC deformable attachment mesh has a non-positive tetrahedron");
        }
        const double vertex_mass = density * volume / 4.0;
        for (const IndexT vertex : tetrahedron) {
            masses[static_cast<std::size_t>(vertex)] += vertex_mass;
        }
    }
    return masses;
}

std::vector<double> Session::ComputeVertexMasses(
        const TriangleMeshData& mesh,
        double density,
        double thickness) {
    std::vector<double> masses(mesh.vertices.size(), 0.0);
    for (const Vector3i& triangle : mesh.triangles) {
        const Vector3& p0 = mesh.vertices[static_cast<std::size_t>(triangle[0])];
        const Vector3& p1 = mesh.vertices[static_cast<std::size_t>(triangle[1])];
        const Vector3& p2 = mesh.vertices[static_cast<std::size_t>(triangle[2])];
        const double area = 0.5 * (p1 - p0).cross(p2 - p0).norm();
        if (!std::isfinite(area) || area <= 0.0) {
            throw std::runtime_error(
                    "IPC thin-shell mesh has a non-positive triangle");
        }
        const double vertex_mass = density * thickness * area / 3.0;
        for (const IndexT vertex : triangle) {
            masses[static_cast<std::size_t>(vertex)] += vertex_mass;
        }
    }
    return masses;
}

void Session::BuildDeformables(
        const Json& bodies,
        const std::vector<DeformableAttachmentSpec>& attachment_specs,
        const ContactElement& contact,
        const std::vector<SubsceneElement>& subscenes,
        const IpcSolverModuleConfig& config) {
    if (!bodies.is_array()) {
        throw std::runtime_error("IPC deformable body table must be an array");
    }
    StableNeoHookean material;
    StrainLimitingBaraffWitkinShell shell_material;
    DiscreteShellBending shell_bending;
    FiniteElementExternalForce external_force;
    SoftPositionConstraint attachment_constraint;
    auto object = scene_->objects().create("gobot_deformables");
    attachment_aims_by_geometry_.clear();
    tactile_contact_elements_.resize(environment_count_);
    std::size_t global_vertex_offset = 0;
    for (std::size_t environment = 0; environment < environment_count_;
         ++environment) {
        std::size_t environment_vertex_offset = 0;
        for (const Json& body : bodies) {
            const std::string path = body.at("path").get<std::string>();
            const std::string blob_id =
                    body.at("mesh_blob").get<std::string>();
            const Matrix4x4 transform =
                    ParseTransform(body.at("transform"), path);
            const std::string model =
                    body.value("model", std::string{"volumetric"});
            std::vector<Vector3> decoded_vertices;
            std::vector<double> vertex_masses;
            std::unique_ptr<SimplicialComplex> mesh_storage;
            if (model == "thin_shell") {
                const IpcSolverArtifactBlobView& blob = FindBlob(
                        blob_id, kTriangleEncoding,
                        "IPC thin-shell deformable mesh");
                TriangleMeshData decoded = DecodeTriangleMesh(
                        std::span<const std::uint8_t>(blob.data, blob.size));
                for (Vector3& vertex : decoded.vertices) {
                    vertex = TransformPoint(transform, vertex);
                }
                const double thickness = body.at("thickness").get<double>();
                if (!std::isfinite(thickness) || thickness <= 0.0) {
                    throw std::runtime_error(
                            "IPC thin-shell thickness must be finite and positive");
                }
                decoded_vertices = decoded.vertices;
                vertex_masses = ComputeVertexMasses(
                        decoded, body.at("density").get<double>(), thickness);
                mesh_storage = std::make_unique<SimplicialComplex>(
                        trimesh(decoded.vertices, decoded.triangles));
                label_surface(*mesh_storage);
                shell_material.apply_to(
                        *mesh_storage,
                        ElasticModuli2D::youngs_poisson(
                                body.at("young_modulus").get<double>(),
                                body.at("poisson_ratio").get<double>()),
                        body.at("density").get<double>(),
                        0.5 * thickness);
                shell_bending.apply_to(
                        *mesh_storage,
                        body.at("bending_stiffness").get<double>());
            } else if (model == "volumetric") {
                const IpcSolverArtifactBlobView& blob = FindBlob(
                        blob_id, kTetEncoding, "IPC deformable mesh");
                TetMeshData decoded = DecodeTetMesh(
                        std::span<const std::uint8_t>(blob.data, blob.size));
                for (Vector3& vertex : decoded.vertices) {
                    vertex = TransformPoint(transform, vertex);
                }
                decoded_vertices = decoded.vertices;
                vertex_masses = ComputeVertexMasses(
                        decoded, body.at("density").get<double>());
                mesh_storage = std::make_unique<SimplicialComplex>(
                        tetmesh(decoded.vertices, decoded.tetrahedra));
                label_surface(*mesh_storage);
                label_triangle_orient(*mesh_storage);
                material.apply_to(
                        *mesh_storage,
                        ElasticModuli::youngs_poisson(
                                body.at("young_modulus").get<double>(),
                                body.at("poisson_ratio").get<double>()),
                        body.at("density").get<double>());
            } else {
                throw std::runtime_error(
                        "IPC deformable body has unsupported model '" +
                        model + "'");
            }
            SimplicialComplex& mesh = *mesh_storage;
            external_force.apply_to(mesh, Vector3::Zero());
            std::vector<DeformableAttachmentAim> geometry_aims;
            bool has_attachment_constraint = false;
            if (body.value("tactile_gel", false)) {
                const auto stick = body.at("stick_vertex_indices").get<std::vector<IndexT>>();
                if (!stick.empty()) {
                    attachment_constraint.apply_to(mesh, body.value("attachment_strength", 10000.0));
                    has_attachment_constraint = true;
                    auto constrained = mesh.vertices().find<IndexT>(uipc::builtin::is_constrained);
                    auto aim = mesh.vertices().find<Vector3>(uipc::builtin::aim_position);
                    for (auto vertex : stick) {
                        if (vertex < 0 || static_cast<std::size_t>(vertex) >= decoded_vertices.size())
                            throw std::runtime_error("tactile backing vertex is out of range");
                        view(*constrained)[vertex] = 1;
                        view(*aim)[vertex] = decoded_vertices[vertex];
                    }
                }
            }
            for (const DeformableAttachmentSpec& attachment :
                 attachment_specs) {
                if (attachment.deformable_path != path) {
                    continue;
                }
                if (!has_attachment_constraint) {
                    attachment_constraint.apply_to(mesh,
                                                   attachment.strength_rate);
                    has_attachment_constraint = true;
                }
                auto constrained = mesh.vertices().find<IndexT>(
                        uipc::builtin::is_constrained);
                auto strengths = mesh.vertices().find<Float>(
                        "strength_ratio");
                for (const IndexT vertex : attachment.vertex_indices) {
                    view(*constrained)[static_cast<std::size_t>(vertex)] = 1;
                    view(*strengths)[static_cast<std::size_t>(vertex)] =
                            attachment.strength_rate;
                    geometry_aims.push_back(DeformableAttachmentAim{
                            vertex, attachment.rigid_link_path, environment,
                            attachment.proxy_index,
                            decoded_vertices[static_cast<std::size_t>(vertex)]});
                    deformable_attachment_vertices_.push_back(
                            DeformableAttachmentVertex{
                                    global_vertex_offset +
                                            static_cast<std::size_t>(vertex),
                                    attachment.rigid_link_path,
                                    environment,
                                    attachment.proxy_index,
                                    decoded_vertices[static_cast<std::size_t>(vertex)],
                                    Vector3::Zero(),
                                    vertex_masses[static_cast<std::size_t>(vertex)],
                                    attachment.strength_rate});
                }
            }
            if (body.value("tactile_gel", false)) {
                auto gel_contact = scene_->contact_tabular().create(fmt::format("{}@gel_{}", path, environment));
                ContactElementRecord record{body.value("friction_coefficient", 1.0), gel_contact,
                    body.value("collision_layer", 1U), body.value("collision_mask", 0xffffffffU), false, true};
                scene_->contact_tabular().insert(gel_contact, contact,
                    config.friction_coefficient * std::sqrt(record.friction), config.contact_resistance, true);
                for (const auto& other : tactile_contact_elements_[environment])
                    scene_->contact_tabular().insert(gel_contact, other.element,
                        config.friction_coefficient * std::sqrt(record.friction * other.friction),
                        config.contact_resistance, ContactMasksMatch(record, other));
                scene_->contact_tabular().insert(gel_contact, gel_contact, 0.0, 0.0, false);
                gel_contact.apply_to(mesh);
                tactile_contact_elements_[environment].push_back(record);
            } else {
                contact.apply_to(mesh);
            }
            subscenes[environment].apply_to(mesh);
            auto self_collision = mesh.meta().find<IndexT>(
                    uipc::builtin::self_collision);
            view(*self_collision)[0] =
                    body.value("self_collision", true) ? 1 : 0;
            if (body.value("kinematic", false)) {
                auto is_fixed = mesh.vertices().find<IndexT>(
                        uipc::builtin::is_fixed);
                std::ranges::fill(view(*is_fixed), 1);
            }
            auto created = object->geometries().create(mesh);
            attachment_aims_by_geometry_.push_back(
                    std::move(geometry_aims));
            if (environment == 0) {
                deformable_bodies_.push_back(BodyRecord{
                        path, environment_vertex_offset,
                        decoded_vertices.size()});
            }
            deformable_contact_ranges_.push_back(
                    DeformableContactRange{
                            global_vertex_offset, 0,
                            decoded_vertices.size(), created.geometry});
            initial_fem_positions_.insert(initial_fem_positions_.end(),
                                          decoded_vertices.begin(),
                                          decoded_vertices.end());
            environment_vertex_offset += decoded_vertices.size();
            global_vertex_offset += decoded_vertices.size();
        }
    }
    if (!deformable_attachment_vertices_.empty()) {
        scene_->animator().insert(
                *object,
                [this](uipc::core::Animation::UpdateInfo& info) {
                    const auto slots = info.geo_slots();
                    if (slots.size() != attachment_aims_by_geometry_.size()) {
                        throw std::runtime_error(
                                "libuipc deformable attachment geometry layout changed");
                    }
                    for (std::size_t geometry_index = 0;
                         geometry_index < slots.size(); ++geometry_index) {
                        if (attachment_aims_by_geometry_[geometry_index].empty()) {
                            continue;
                        }
                        auto geometry = slots[geometry_index]
                                                ->geometry()
                                                .as<SimplicialComplex>();
                        auto aim = geometry->vertices().find<Vector3>(
                                uipc::builtin::aim_position);
                        auto constrained = geometry->vertices().find<IndexT>(
                                uipc::builtin::is_constrained);
                        for (const DeformableAttachmentAim& attachment :
                             attachment_aims_by_geometry_[geometry_index]) {
                            view(*constrained)[static_cast<std::size_t>(
                                    attachment.local_vertex)] = 1;
                            view(*aim)[static_cast<std::size_t>(
                                    attachment.local_vertex)] =
                                    TransformPoint(
                                            attachment_target_transforms_.at(
                                                    attachment.affine_output_offset),
                                            attachment.link_local_position);
                        }
                    }
                });
    }
}

void Session::BuildAffineBodies(const Json& robots,
                                const ContactElement& contact,
                                const IpcSolverModuleConfig& config,
                                const std::vector<SubsceneElement>& subscenes) {
    if (!robots.is_array()) {
        throw std::runtime_error("IPC robot table must be an array");
    }
    proxy_contact_elements_by_environment_.clear();
    proxy_contact_elements_by_environment_.resize(environment_count_);
    std::size_t global_body_offset = 0;
    for (std::size_t environment = 0; environment < environment_count_;
         ++environment) {
        BuildAffineEnvironment(robots, contact, config,
                               subscenes[environment], environment,
                               &global_body_offset);
    }
}

void Session::BuildStaticColliders(
        const Json& colliders,
        const ContactElement& deformable_contact,
        const IpcSolverModuleConfig& config,
        const std::vector<SubsceneElement>& subscenes) {
    (void)deformable_contact;
    if (!colliders.is_array()) {
        throw std::runtime_error("IPC static collider table must be an array");
    }
    AffineBodyConstitution affine;
    const auto mass_matrix = uipc::geometry::affine_body::from_rigid_body(
            1.0, Vector3::Zero(), Matrix3x3::Identity());
    std::size_t enabled_count = 0;
    for (const Json& collider : colliders) {
        if (!collider.value("disabled", false)) {
            ++enabled_count;
        }
    }
    static_collider_count_per_environment_ = enabled_count;

    for (std::size_t environment = 0; environment < environment_count_;
         ++environment) {
        const auto& proxy_contacts =
                proxy_contact_elements_by_environment_.at(environment);
        for (const Json& collider : colliders) {
            if (collider.value("disabled", false)) {
                continue;
            }
            const std::string path =
                    collider.at("path").get<std::string>();
            TriangleMeshData decoded = DecodeCollisionShape(
                    collider, "IPC static triangle mesh");
            SimplicialComplex mesh =
                    trimesh(decoded.vertices, decoded.triangles);
            label_surface(mesh);
            affine.apply_to(mesh, config.affine_stiffness, mass_matrix,
                            1.0e-3);
            auto fixed = mesh.instances().find<IndexT>(
                    uipc::builtin::is_fixed);
            view(*fixed)[0] = 1;

            const Json& material = collider.at("material");
            const double sliding_friction =
                    material.at("sliding_friction").get<double>();
            const std::int64_t layer =
                    collider.at("collision_layer").get<std::int64_t>();
            const std::int64_t mask =
                    collider.at("collision_mask").get<std::int64_t>();
            if (!std::isfinite(sliding_friction) ||
                sliding_friction < 0.0 || layer < 0 || mask < 0 ||
                layer > std::numeric_limits<std::uint32_t>::max() ||
                mask > std::numeric_limits<std::uint32_t>::max()) {
                throw std::runtime_error(
                        "IPC static collider has invalid material or masks: '" +
                        path + "'");
            }
            auto static_contact = scene_->contact_tabular().create(
                    environment_count_ == 1
                            ? path
                            : fmt::format("{}@environment_{}", path,
                                          environment));
            const ContactElementRecord static_record{
                    sliding_friction, static_contact,
                    static_cast<std::uint32_t>(layer),
                    static_cast<std::uint32_t>(mask), false};
            for (const ContactElementRecord& other : proxy_contacts) {
                // MuJoCo owns rigid-static pairs. The fixed collider is
                // present in IPC only for deformable-static contact.
                const bool enabled =
                        (other.always_enabled || other.deformable) &&
                        ContactMasksMatch(static_record, other);
                scene_->contact_tabular().insert(
                        static_contact, other.element,
                        config.friction_coefficient *
                                std::sqrt(sliding_friction *
                                          other.friction),
                        config.contact_resistance, enabled);
            }
            scene_->contact_tabular().insert(
                    static_contact, static_contact, 0.0, 0.0, false);
            static_contact.apply_to(mesh);
            subscenes.at(environment).apply_to(mesh);
            view(mesh.transforms())[0] = ParseTransform(
                    collider.at("transform"), "static collider transform");

            auto object = scene_->objects().create(
                    environment_count_ == 1
                            ? path
                            : fmt::format("{}@environment_{}", path,
                                          environment));
            object->geometries().create(mesh);
        }
    }
}

void Session::BuildAffineEnvironment(const Json& robots,
                                     const ContactElement& contact,
                                     const IpcSolverModuleConfig& config,
                                     const SubsceneElement& subscene,
                                     std::size_t environment,
                                     std::size_t* global_body_offset) {
    AffineBodyConstitution affine;
    SoftTransformConstraint constraint;
    std::size_t environment_body_offset = 0;
    std::vector<ContactElementRecord> contact_elements;
    contact_elements.push_back(
            ContactElementRecord{1.0, contact, 0U, 0U, true});
    contact_elements.insert(contact_elements.end(), tactile_contact_elements_[environment].begin(),
                            tactile_contact_elements_[environment].end());
    for (const Json& robot : robots) {
        const std::size_t external_contact_count = contact_elements.size();
        const Json& joints = robot.at("joints");
        const bool articulated =
                !external_affine_proxies_ && !joints.empty();
        std::unordered_set<std::string> root_paths;
        for (const Json& path : robot.at("root_link_paths")) {
            root_paths.insert(path.get<std::string>());
        }
        std::unordered_map<std::string, S<SimplicialComplexSlot>> link_slots;

        for (const Json& link : robot.at("links")) {
            const std::string path = link.at("path").get<std::string>();
            TriangleMeshData combined;
            double sliding_friction = 0.0;
            bool has_collision_friction = false;
            std::uint32_t contact_type = 0U;
            std::uint32_t contact_affinity = 0U;
            for (const Json& shape : link.at("collision_shapes")) {
                if (shape.value("disabled", false)) {
                    continue;
                }
                const Json& material = shape.at("material");
                if (!material.is_object() ||
                    !material.contains("sliding_friction")) {
                    throw std::runtime_error(
                            "libuipc collision shape has invalid physics material: '" +
                            shape.at("path").get<std::string>() + "'");
                }
                const double shape_sliding_friction =
                        material.at("sliding_friction").get<double>();
                if (!std::isfinite(shape_sliding_friction) ||
                    shape_sliding_friction < 0.0) {
                    throw std::runtime_error(
                            "libuipc collision shape has invalid sliding friction: '" +
                            shape.at("path").get<std::string>() + "'");
                }
                sliding_friction = std::max(sliding_friction,
                                            shape_sliding_friction);
                has_collision_friction = true;
                const std::int64_t shape_contact_type =
                        shape.at("collision_layer").get<std::int64_t>();
                const std::int64_t shape_contact_affinity =
                        shape.at("collision_mask").get<std::int64_t>();
                if (shape_contact_type < 0 || shape_contact_affinity < 0 ||
                    shape_contact_type >
                            std::numeric_limits<std::uint32_t>::max() ||
                    shape_contact_affinity >
                            std::numeric_limits<std::uint32_t>::max()) {
                    throw std::runtime_error(
                            "libuipc collision shape has an invalid contact mask: '" +
                            shape.at("path").get<std::string>() + "'");
                }
                contact_type |= static_cast<std::uint32_t>(shape_contact_type);
                contact_affinity |=
                        static_cast<std::uint32_t>(shape_contact_affinity);
                TriangleMeshData primitive = DecodeCollisionShape(
                        shape, "IPC robot triangle mesh");
                AppendShape(&combined, std::move(primitive),
                            ParseTransform(shape.at("link_transform"), "collision transform"));
            }
            if (combined.vertices.empty()) {
                continue;
            }
            if (!has_collision_friction) {
                throw std::runtime_error(
                        "libuipc affine body has no enabled collision friction: '" +
                        path + "'");
            }
            SimplicialComplex mesh = trimesh(combined.vertices, combined.triangles);
            label_surface(mesh);

            const double mass = std::max(link.value("mass", 0.0), 1.0e-6);
            const Vector3 center = ParseVector3(
                    link.value("center_of_mass", Json::array({0.0, 0.0, 0.0})),
                    "link center of mass");
            const Vector3 inertia_diagonal = ParseVector3(
                    link.value("inertia_diagonal", Json::array({1.0e-6, 1.0e-6, 1.0e-6})),
                    "link inertia diagonal");
            Matrix3x3 inertia = inertia_diagonal.asDiagonal();
            const Vector3 inertia_off_diagonal = ParseVector3(
                    link.value("inertia_off_diagonal", Json::array({0.0, 0.0, 0.0})),
                    "link inertia off diagonal");
            inertia(0, 1) = inertia(1, 0) = inertia_off_diagonal.x();
            inertia(0, 2) = inertia(2, 0) = inertia_off_diagonal.y();
            inertia(1, 2) = inertia(2, 1) = inertia_off_diagonal.z();
            const auto mass_matrix =
                    uipc::geometry::affine_body::from_rigid_body(mass, center, inertia);
            const bool one_way_proxy =
                    external_affine_proxies_ &&
                    link.value("external_proxy_mode", "TwoWay") == "OneWay";
            affine.apply_to(mesh, config.affine_stiffness, mass_matrix,
                            std::max(mass / 1000.0, 1.0e-9));
            if (articulated) {
                auto fixed = mesh.instances().find<IndexT>(uipc::builtin::is_fixed);
                view(*fixed)[0] = root_paths.contains(
                        link.at("path").get<std::string>()) ? 1 : 0;
            } else if (one_way_proxy) {
                // Keep OneWay proxies non-fixed and constrain them from
                // q_prev toward this frame's target. SoftTransformConstraint
                // interpolates that endpoint over libuipc substeps, so CCD
                // sees the complete sweep while contact cannot displace the
                // massless external body instead of the deformable.
                constraint.apply_to(
                        mesh, Vector2{config.kinematic_strength,
                                      config.kinematic_strength});
                auto external_kinetic = mesh.instances().find<IndexT>(
                        uipc::builtin::external_kinetic);
                view(*external_kinetic)[0] = 1;
            } else {
                constraint.apply_to(
                        mesh, Vector2{config.kinematic_strength,
                                      config.kinematic_strength});
                if (external_affine_proxies_) {
                    auto external_kinetic = mesh.instances().find<IndexT>(
                            uipc::builtin::external_kinetic);
                    view(*external_kinetic)[0] = 1;
                }
            }
            auto link_contact = scene_->contact_tabular().create(
                    environment_count_ == 1
                            ? path
                            : fmt::format("{}@environment_{}", path,
                                          environment));
            const ContactElementRecord link_contact_record{
                    sliding_friction, link_contact, contact_type,
                    contact_affinity, false};
            for (std::size_t index = 0; index < external_contact_count; ++index) {
                const ContactElementRecord& other = contact_elements[index];
                const bool contact_enabled =
                        external_affine_proxies_ && index != 0 && !other.deformable
                                ? false
                                : ContactMasksMatch(link_contact_record,
                                                    other);
                scene_->contact_tabular().insert(
                        link_contact,
                        other.element,
                        config.friction_coefficient *
                                std::sqrt(sliding_friction * other.friction),
                        config.contact_resistance,
                        contact_enabled);
            }
            // Match the source robot model's disabled self-collision policy.
            // Adjacent detailed link meshes can overlap at their joints.
            for (std::size_t index = external_contact_count;
                 index < contact_elements.size(); ++index) {
                scene_->contact_tabular().insert(
                        link_contact, contact_elements[index].element,
                        0.0, 0.0, false);
            }
            scene_->contact_tabular().insert(
                    link_contact, link_contact, 0.0, 0.0, false);
            link_contact.apply_to(mesh);
            subscene.apply_to(mesh);
            contact_elements.push_back(link_contact_record);
            const Matrix4x4 initial = ParseTransform(link.at("transform"), "link transform");
            view(mesh.transforms())[0] = initial;

            if (environment == 0) {
                affine_bodies_.push_back(
                        BodyRecord{path, environment_body_offset, 1});
            }
            const std::size_t affine_output_offset = *global_body_offset;
            initial_affine_transforms_.push_back(initial);
            affine_output_offsets_.emplace(
                    AffineEnvironmentKey(environment, path),
                    affine_output_offset);
            ++environment_body_offset;
            ++(*global_body_offset);

            auto object = scene_->objects().create(
                    environment_count_ == 1
                            ? path
                            : fmt::format("{}@environment_{}", path,
                                          environment));
            auto created = object->geometries().create(mesh);
            link_slots.emplace(path, created.geometry);
            affine_contact_ranges_.push_back(AffineContactRange{
                    affine_output_offset,
                    combined.vertices.size(),
                    created.geometry,
                    -1,
                    combined.vertices,
                    center});

            if (!articulated) {
                auto target = std::make_shared<AffineTarget>();
                target->initial = initial;
                target->value = initial;
                if (external_affine_proxies_) {
                    if (external_affine_targets_.size() !=
                        affine_output_offset) {
                        throw std::runtime_error(
                                "libuipc external affine target layout is not contiguous");
                    }
                    external_affine_targets_.push_back(target);
                } else {
                    affine_targets_.emplace(path, target);
                }
                scene_->animator().insert(
                        *object,
                        [target](uipc::core::Animation::UpdateInfo& info) {
                            auto geometry = info.geo_slots()[0]
                                                    ->geometry()
                                                    .as<SimplicialComplex>();
                            auto constrained =
                                    geometry->instances().find<IndexT>(
                                            uipc::builtin::is_constrained);
                            auto aim =
                                    geometry->instances().find<Matrix4x4>(
                                            uipc::builtin::aim_transform);
                            view(*constrained)[0] = 1;
                            view(*aim)[0] = target->value;
                        });
            }
        }

        if (external_affine_proxies_) {
            continue;
        }

        for (const Json& joint : joints) {
            const std::string path = joint.at("path").get<std::string>();
            const std::string parent_path =
                    joint.at("parent_link_path").get<std::string>();
            const std::string child_path =
                    joint.at("child_link_path").get<std::string>();
            const auto parent = link_slots.find(parent_path);
            const auto child = link_slots.find(child_path);
            if (parent == link_slots.end() || child == link_slots.end()) {
                throw std::runtime_error(
                        "libuipc articulated joints require collision geometry on both links: '" +
                        path + "'");
            }

            const Matrix4x4 transform =
                    ParseTransform(joint.at("transform"), "joint transform");
            Vector3 axis = transform.block<3, 3>(0, 0) *
                           ParseVector3(joint.at("axis"), "joint axis");
            if (!axis.allFinite() || axis.squaredNorm() <= 1.0e-12) {
                throw std::runtime_error("libuipc joint has an invalid world axis: '" +
                                         path + "'");
            }
            axis.normalize();
            const Vector3 origin = transform.block<3, 1>(0, 3);
            const std::array<Vector3, 1> position0{origin - axis * 0.05};
            const std::array<Vector3, 1> position1{origin + axis * 0.05};
            std::array<S<SimplicialComplexSlot>, 1> parent_slots{
                    parent->second};
            std::array<S<SimplicialComplexSlot>, 1> child_slots{
                    child->second};
            std::array<IndexT, 1> instance_ids{0};
            std::array<Float, 1> strengths{
                    static_cast<Float>(config.kinematic_strength)};

            std::string state_attribute;
            std::string aim_attribute;
            const int joint_type = joint.at("joint_type").get<int>();
            SimplicialComplex joint_geometry = [&] {
                if (joint_type == 1 || joint_type == 2) {
                    AffineBodyRevoluteJoint revolute;
                    auto geometry = revolute.create_geometry(
                            position0, position1, parent_slots, instance_ids,
                            child_slots, instance_ids, strengths);
                    AffineBodyDrivingRevoluteJoint driving;
                    driving.apply_to(geometry, strengths);
                    state_attribute = "angle";
                    aim_attribute = "aim_angle";
                    return geometry;
                }
                if (joint_type == 3) {
                    AffineBodyPrismaticJoint prismatic;
                    auto geometry = prismatic.create_geometry(
                            position0, position1, parent_slots, instance_ids,
                            child_slots, instance_ids, strengths);
                    AffineBodyDrivingPrismaticJoint driving;
                    driving.apply_to(geometry, strengths);
                    state_attribute = "distance";
                    aim_attribute = "aim_distance";
                    return geometry;
                }
                throw std::runtime_error(
                        "libuipc Gobot adapter supports only revolute, continuous, and "
                        "prismatic robot joints; joint '" + path + "' is unsupported");
            }();

            const double initial = joint.value("joint_position", 0.0);
            auto state = joint_geometry.edges().find<Float>(state_attribute);
            auto initial_state = joint_geometry.edges().find<Float>(
                    state_attribute == "angle" ? "init_angle" : "init_distance");
            auto aim = joint_geometry.edges().find<Float>(aim_attribute);
            auto constrained = joint_geometry.edges().find<IndexT>(
                    "driving/is_constrained");
            auto passive = joint_geometry.edges().find<IndexT>("is_passive");
            view(*state)[0] = initial;
            view(*initial_state)[0] = initial;
            view(*aim)[0] = initial;
            view(*constrained)[0] = 1;
            view(*passive)[0] = 0;

            auto target = std::make_shared<JointTarget>();
            target->initial = initial;
            target->value = initial;
            target->state_attribute = state_attribute;
            target->aim_attribute = aim_attribute;
            auto object = scene_->objects().create(path);
            auto created = object->geometries().create(joint_geometry);
            target->geometry = created.geometry;
            if (!joint_targets_.emplace(path, target).second) {
                throw std::runtime_error("libuipc scene contains duplicate joint path '" +
                                         path + "'");
            }
            scene_->animator().insert(
                    *object,
                    [target](uipc::core::Animation::UpdateInfo& info) {
                        auto geometry =
                                info.geo_slots()[0]->geometry().as<SimplicialComplex>();
                        auto constrained = geometry->edges().find<IndexT>(
                                "driving/is_constrained");
                        auto passive = geometry->edges().find<IndexT>("is_passive");
                        auto aim = geometry->edges().find<Float>(target->aim_attribute);
                        view(*constrained)[0] = 1;
                        view(*passive)[0] = 0;
                        view(*aim)[0] = target->value;
                    });
        }
    }
    proxy_contact_elements_by_environment_.at(environment) =
            std::move(contact_elements);
}

void Session::ValidateDeformableAttachmentMappings(
        const std::vector<DeformableAttachmentSpec>& attachment_specs) {
    // Affine target upload shares this storage with attachment animation.
    // Keep it sized even for ordinary contact-only scenes with no
    // DeformableAttachment3D nodes.
    attachment_target_transforms_ = initial_affine_transforms_;
    if (attachment_specs.empty()) {
        return;
    }
    if (initial_affine_transforms_.empty()) {
        throw std::runtime_error(
                "libuipc deformable attachments require affine proxies");
    }
    for (std::vector<DeformableAttachmentAim>& geometry_aims :
         attachment_aims_by_geometry_) {
        for (DeformableAttachmentAim& attachment : geometry_aims) {
            const auto found = affine_output_offsets_.find(
                    AffineEnvironmentKey(attachment.environment,
                                         attachment.rigid_link_path));
            if (found == affine_output_offsets_.end()) {
                throw std::runtime_error(
                        "libuipc deformable attachment has no affine proxy mapping");
            }
            attachment.affine_output_offset = found->second;
            const Matrix4x4& initial =
                    initial_affine_transforms_[found->second];
            attachment.link_local_position =
                    TransformPoint(initial.inverse(),
                                   attachment.link_local_position);
        }
    }
    for (DeformableAttachmentVertex& attachment :
         deformable_attachment_vertices_) {
        const auto found = affine_output_offsets_.find(
                AffineEnvironmentKey(attachment.environment,
                                     attachment.rigid_link_path));
        if (found == affine_output_offsets_.end()) {
            throw std::runtime_error(
                    "libuipc deformable attachment reaction has no affine proxy mapping");
        }
        attachment.affine_output_offset = found->second;
        const Matrix4x4& initial = initial_affine_transforms_[found->second];
        attachment.link_local_position =
                TransformPoint(initial.inverse(),
                               attachment.link_local_position);
        attachment.link_local_center_of_mass =
                affine_contact_ranges_.at(found->second)
                        .local_center_of_mass;
    }
}

void Session::ResolveDeformableBackendLayout() {
    const std::size_t vertex_count = initial_fem_positions_.size();
    std::vector<Vector3> backend_initial_positions(vertex_count);
    std::vector<std::size_t> logical_to_backend(vertex_count,
                                                vertex_count);
    std::vector<bool> backend_covered(vertex_count, false);

    for (DeformableContactRange& range : deformable_contact_ranges_) {
        auto backend_offset =
                range.geometry->geometry().meta().find<IndexT>(
                        uipc::builtin::backend_fem_vertex_offset);
        if (backend_offset == nullptr) {
            throw std::runtime_error(
                    "libuipc deformable geometry has no backend FEM vertex offset");
        }
        const auto offsets = view(*backend_offset);
        if (offsets.size() != 1 || offsets[0] < 0) {
            throw std::runtime_error(
                    "libuipc deformable geometry has an invalid backend FEM vertex offset");
        }
        range.backend_vertex_offset =
                static_cast<std::size_t>(offsets[0]);
        if (range.output_offset + range.vertex_count > vertex_count ||
            range.backend_vertex_offset + range.vertex_count >
                    vertex_count) {
            throw std::runtime_error(
                    "libuipc deformable geometry has an out-of-range FEM layout");
        }
        for (std::size_t local = 0; local < range.vertex_count; ++local) {
            const std::size_t logical = range.output_offset + local;
            const std::size_t backend =
                    range.backend_vertex_offset + local;
            if (logical_to_backend[logical] != vertex_count ||
                backend_covered[backend]) {
                throw std::runtime_error(
                        "libuipc deformable FEM layout overlaps another body");
            }
            logical_to_backend[logical] = backend;
            backend_covered[backend] = true;
            backend_initial_positions[backend] =
                    initial_fem_positions_[logical];
        }
    }
    if (std::ranges::any_of(
                logical_to_backend,
                [vertex_count](std::size_t value) {
                    return value >= vertex_count;
                }) ||
        std::ranges::any_of(backend_covered,
                            [](bool value) { return !value; })) {
        throw std::runtime_error(
                "libuipc deformable FEM layout does not cover all vertices");
    }
    for (DeformableAttachmentVertex& attachment :
         deformable_attachment_vertices_) {
        if (attachment.deformable_output_offset >= vertex_count) {
            throw std::runtime_error(
                    "libuipc deformable attachment has an invalid logical vertex");
        }
        attachment.deformable_output_offset =
                logical_to_backend[attachment.deformable_output_offset];
    }
    initial_fem_positions_ = std::move(backend_initial_positions);
}

}  // namespace gobot::libuipc_solver
