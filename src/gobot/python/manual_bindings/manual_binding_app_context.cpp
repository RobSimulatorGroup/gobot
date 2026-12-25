#include "manual_bindings_internal.hpp"
#include "manual_binding_physics_snapshot.hpp"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace gobot::python {

namespace {

py::dict SceneArtifactToPython(const PhysicsSceneArtifact& artifact) {
    py::dict dimensions;
    dimensions["nq"] = artifact.nq;
    dimensions["nv"] = artifact.nv;
    dimensions["nu"] = artifact.nu;
    dimensions["nbody"] = artifact.nbody;
    dimensions["njoint"] = artifact.njoint;
    dimensions["ngeom"] = artifact.ngeom;
    dimensions["nsensor"] = artifact.nsensor;
    dimensions["nhfield"] = artifact.nhfield;

    py::list robots;
    for (const PhysicsArtifactRobotTopology& robot : artifact.robots) {
        py::dict value;
        value["name"] = robot.name;
        value["runtime_prefix"] = robot.runtime_prefix;
        value["body_names"] = robot.body_names;
        value["joint_names"] = robot.joint_names;
        value["control_indices"] = robot.control_indices;
        robots.append(std::move(value));
    }

    py::list controls;
    for (const PhysicsArtifactControlTopology& control : artifact.controls) {
        py::dict value;
        value["index"] = control.index;
        value["name"] = control.name;
        value["joint"] = control.joint;
        value["mode"] = control.mode;
        value["robot"] = control.robot;
        controls.append(std::move(value));
    }

    py::dict result;
    result["schema_version"] = artifact.schema_version;
    result["backend"] = artifact.backend;
    result["producer"] = artifact.producer;
    result["format"] = artifact.format;
    result["content"] = artifact.content;
    result["content_digest"] = artifact.content_digest;
    result["backend_version"] = artifact.backend_version;
    result["producer_version"] = artifact.producer_version;
    result["dimensions"] = std::move(dimensions);
    result["robots"] = std::move(robots);
    result["controls"] = std::move(controls);
    result["robot_names"] = artifact.robot_names;
    result["robot_prefixes"] = artifact.robot_prefixes;
    result["terrain_geom_groups"] = artifact.terrain_geom_groups;
    result["dynamic_weld_slot_count"] = artifact.dynamic_weld_slot_count;
    result["dynamic_connect_slot_count"] = artifact.dynamic_connect_slot_count;
    return result;
}

py::dict IpcSceneArtifactToPython(const IpcSceneArtifact& artifact) {
    py::list blobs;
    for (const IpcSceneArtifactBlob& blob : artifact.blobs) {
        py::dict value;
        value["id"] = blob.id;
        value["encoding"] = blob.encoding;
        value["sha256"] = blob.sha256;
        value["byte_length"] = blob.data.size();
        value["data"] = py::bytes(
                reinterpret_cast<const char*>(blob.data.data()), blob.data.size());
        blobs.append(std::move(value));
    }

    py::dict result;
    result["schema_version"] = artifact.schema_version;
    result["producer"] = artifact.producer;
    result["producer_version"] = artifact.producer_version;
    result["format"] = artifact.format;
    result["manifest"] = artifact.manifest;
    result["manifest_sha256"] = artifact.manifest_sha256;
    result["blobs"] = std::move(blobs);
    return result;
}

} // namespace

void RegisterManualAppContextBindings(py::module_& module) {
    auto app_context_class =
            py::class_<EngineContext, std::shared_ptr<EngineContext>>(module, "AppContext");
    app_context_class
            .def_property_readonly("project_path", &EngineContext::GetProjectPath)
            .def_property_readonly("scene_path", &EngineContext::GetScenePath)
            .def_property_readonly("scene_epoch", &EngineContext::GetSceneEpoch)
            .def_property_readonly("scene_dirty", &EngineContext::IsSceneDirty)
            .def_property_readonly("can_undo", [](const EngineContext& context) {
                return !IsSceneScriptRuntimeMutation() && context.CanUndoSceneCommand();
            })
            .def_property_readonly("can_redo", [](const EngineContext& context) {
                return !IsSceneScriptRuntimeMutation() && context.CanRedoSceneCommand();
            })
            .def_property_readonly("undo_name", &EngineContext::GetUndoSceneCommandName)
            .def_property_readonly("redo_name", &EngineContext::GetRedoSceneCommandName)
            .def_property_readonly("root", [](EngineContext& context) -> py::object {
                Node* root = SceneRootForContext(context);
                if (root == nullptr) {
                    return py::none();
                }
                return MakeTypedNodeObject(root,
                                           PyNodeOwnership::Borrowed,
                                           &context,
                                           SceneEpochForContext(&context));
            })
            .def("groups", [](EngineContext& context) -> std::vector<std::string> {
                Node* root = SceneRootForContext(context);
                if (root == nullptr) {
                    return {};
                }
                if (const SceneTree* tree = root->GetTree(); tree != nullptr) {
                    return tree->GetGroupNames(root);
                }
                std::vector<std::string> names;
                std::vector<const Node*> stack;
                stack.push_back(root);
                while (!stack.empty()) {
                    const Node* cursor = stack.back();
                    stack.pop_back();
                    if (cursor == nullptr) {
                        continue;
                    }
                    for (const std::string& group : cursor->GetGroups()) {
                        names.push_back(group);
                    }
                    const std::size_t child_count = cursor->GetChildCount();
                    for (std::size_t i = child_count; i > 0; --i) {
                        stack.push_back(cursor->GetChild(static_cast<int>(i - 1)));
                    }
                }
                std::sort(names.begin(), names.end());
                names.erase(std::unique(names.begin(), names.end()), names.end());
                return names;
            })
            .def("has_group", [](EngineContext& context, const py::str& group_obj) -> bool {
                Node* root = SceneRootForContext(context);
                if (root == nullptr) {
                    return false;
                }
                const std::string group = py::cast<std::string>(group_obj);
                if (const SceneTree* tree = root->GetTree(); tree != nullptr) {
                    return tree->HasGroup(group, root);
                }
                return !root->FindNodesInGroup(group).empty();
            }, py::arg("group"))
            .def("nodes_in_group", [](EngineContext& context, const py::str& group_obj) -> py::list {
                py::list results;
                Node* root = SceneRootForContext(context);
                if (root == nullptr) {
                    return results;
                }
                const std::string group = py::cast<std::string>(group_obj);
                const std::vector<Node*> matched =
                        root->GetTree() != nullptr
                                ? root->GetTree()->GetNodesInGroup(group, root)
                                : root->FindNodesInGroup(group);
                const std::uint64_t epoch = SceneEpochForContext(&context);
                for (Node* node : matched) {
                    results.append(MakeTypedNodeObject(node, PyNodeOwnership::Borrowed, &context, epoch));
                }
                return results;
            }, py::arg("group"))
            .def("nodes_by_type",
                 [](EngineContext& context, const py::str& type_name_obj, bool include_derived) -> py::list {
                     py::list results;
                     Node* root = SceneRootForContext(context);
                     if (root == nullptr) {
                         return results;
                     }
                     const std::string type_name = py::cast<std::string>(type_name_obj);
                     const NodeTypeMatchMode match_mode =
                             include_derived ? NodeTypeMatchMode::IncludeDerived : NodeTypeMatchMode::ExactOnly;
                     const std::vector<Node*> matched =
                             root->GetTree() != nullptr
                                     ? root->GetTree()->GetNodesByType(type_name, root, match_mode)
                                     : root->FindNodesByType(type_name, match_mode);
                     const std::uint64_t epoch = SceneEpochForContext(&context);
                     for (Node* node : matched) {
                         results.append(MakeTypedNodeObject(node, PyNodeOwnership::Borrowed, &context, epoch));
                     }
                     return results;
                 },
                 py::arg("type_name"),
                 py::arg("include_derived") = true)
            .def_property_readonly("input", [](EngineContext&) -> Input* {
                return Input::GetInstanceOrNull();
            }, py::return_value_policy::reference)
            .def_property("backend_type",
                          &EngineContext::GetBackendType,
                          [](EngineContext& context, PhysicsBackendType backend_type) {
                              if (IsSceneScriptRuntimeMutation() || context.IsScenePlayActive()) {
                                  throw std::runtime_error(
                                          "cannot change physics backend while a scene play session is active");
                              }
                              if (!context.SetBackendType(backend_type)) {
                                  throw std::runtime_error(context.GetLastError());
                              }
                          })
            .def_property_readonly("has_scene", &EngineContext::HasScene)
            .def_property_readonly("has_world", &EngineContext::HasWorld)
            .def_property_readonly("simulation_time", &EngineContext::GetSimulationTime)
            .def_property_readonly("frame_count", &EngineContext::GetFrameCount)
            .def_property("fixed_time_step",
                          &EngineContext::GetFixedTimeStep,
                          [](EngineContext& context, RealType fixed_time_step) {
                              if (!context.SetFixedTimeStep(fixed_time_step)) {
                                  throw std::runtime_error(context.GetLastError());
                              }
                          })
            .def_property("max_sub_steps",
                          &EngineContext::GetMaxSubSteps,
                          [](EngineContext& context, int max_sub_steps) {
                              if (!context.SetMaxSubSteps(max_sub_steps)) {
                                  throw std::runtime_error(context.GetLastError());
                              }
                          })
            .def_property("gravity",
                          [](const EngineContext& context) {
                              return Vector3ToPython(context.GetGravity());
                          },
                          [](EngineContext& context, const py::handle& value) {
                              if (!context.SetGravity(PythonToVector3(value))) {
                                  throw std::runtime_error(context.GetLastError());
                              }
                          })
            .def("set_project_path", [](EngineContext& context, const std::string& project_path) {
                if (IsSceneScriptRuntimeMutation() || context.IsScenePlayActive()) {
                    throw std::runtime_error("cannot change project path while a scene play session is active");
                }
                if (!context.SetProjectPath(project_path)) {
                    throw std::runtime_error(context.GetLastError());
                }
            }, py::arg("project_path"))
            .def("load_scene", [](EngineContext& context, const std::string& scene_path) {
                if (IsSceneScriptRuntimeMutation() || context.IsScenePlayActive()) {
                    throw std::runtime_error("cannot load scene while a scene play session is active");
                }
                if (!context.LoadScene(scene_path)) {
                    throw std::runtime_error(context.GetLastError());
                }
                return MakeTypedNodeObject(context.GetSceneRoot(),
                                           PyNodeOwnership::Borrowed,
                                           &context,
                                           context.GetSceneEpoch());
            }, py::arg("scene_path"))
            .def("clear_scene", [](EngineContext& context) {
                if (IsSceneScriptRuntimeMutation() || context.IsScenePlayActive()) {
                    throw std::runtime_error("cannot clear scene while a scene play session is active");
                }
                context.ClearScene();
            })
            .def("notify_scene_changed", &EngineContext::NotifySceneChanged)
            .def("mark_scene_clean", [](EngineContext& context) {
                if (IsSceneScriptRuntimeMutation() || context.IsScenePlayActive()) {
                    throw std::runtime_error("cannot mark scene clean while a scene play session is active");
                }
                context.MarkSceneClean();
            })
            .def("undo", [](EngineContext& context) {
                if (IsSceneScriptRuntimeMutation()) {
                    return false;
                }
                return context.UndoSceneCommand();
            })
            .def("redo", [](EngineContext& context) {
                if (IsSceneScriptRuntimeMutation()) {
                    return false;
                }
                return context.RedoSceneCommand();
            })
            .def("begin_transaction", [](EngineContext& context, const std::string& name) {
                if (IsSceneScriptRuntimeMutation() || !context.BeginSceneTransaction(name)) {
                    throw std::runtime_error("failed to begin Gobot scene transaction '" + name + "'");
                }
            }, py::arg("name") = "Scene Transaction")
            .def("commit_transaction", [](EngineContext& context) {
                if (IsSceneScriptRuntimeMutation() || !context.CommitSceneTransaction()) {
                    throw std::runtime_error("failed to commit Gobot scene transaction");
                }
            })
            .def("cancel_transaction", [](EngineContext& context) {
                if (IsSceneScriptRuntimeMutation() || !context.CancelSceneTransaction()) {
                    throw std::runtime_error("failed to cancel Gobot scene transaction");
                }
            })
            .def("abort_transaction", [](EngineContext& context) {
                if (IsSceneScriptRuntimeMutation() || !context.AbortSceneTransaction()) {
                    throw std::runtime_error("failed to abort Gobot scene transaction");
                }
            })
            .def("transaction", [](EngineContext& context, const std::string& name) {
                return PySceneTransaction(name, &context);
            }, py::arg("name") = "Scene Transaction")
            .def("build_world", [](EngineContext& context, PhysicsBackendType backend_type) {
                if (IsSceneScriptRuntimeMutation() || context.IsScenePlayActive()) {
                    throw std::runtime_error("cannot build physics world while a scene play session is active");
                }
                if (!context.SetBackendType(backend_type)) {
                    throw std::runtime_error(context.GetLastError());
                }
                if (!context.BuildWorld()) {
                    throw std::runtime_error(context.GetLastError());
                }
            }, py::arg("backend_type") = PhysicsBackendType::Null)
            .def("compile_physics_scene_snapshot", [](EngineContext& context) {
                PhysicsSceneSnapshot snapshot;
                if (!context.CompilePhysicsSceneSnapshot(SceneRootForContext(context), &snapshot)) {
                    throw std::runtime_error(context.GetLastError());
                }
                auto result = PhysicsSnapshotToPython(snapshot);
                result["gravity"] = Vector3ToPython(context.GetGravity());
                return result;
            })
            .def("compile_scene_artifact", [](EngineContext& context,
                                               PhysicsBackendType backend_type) {
                PhysicsSceneArtifact artifact;
                Node* root = SceneRootForContext(context);
                if (!context.CompileSceneArtifact(root, backend_type, &artifact)) {
                    throw std::runtime_error(context.GetLastError());
                }
                return SceneArtifactToPython(artifact);
            }, py::arg("backend_type") = PhysicsBackendType::MuJoCoCpu)
            .def("compile_scene_artifacts", [](EngineContext& context,
                                                PhysicsBackendType backend_type,
                                                bool include_ipc) {
                PhysicsSceneArtifact physics;
                IpcSceneArtifact ipc;
                if (!context.CompileSceneArtifacts(SceneRootForContext(context), backend_type,
                                                    &physics, include_ipc ? &ipc : nullptr)) {
                    throw std::runtime_error(context.GetLastError());
                }
                py::dict result;
                result["physics"] = SceneArtifactToPython(physics);
                result["ipc"] = include_ipc ? py::object(IpcSceneArtifactToPython(ipc)) : py::none();
                return result;
            }, py::arg("backend_type") = PhysicsBackendType::MuJoCoCpu,
               py::kw_only(), py::arg("include_ipc") = false)
            .def("compile_ipc_scene_artifact", [](EngineContext& context) {
                IpcSceneArtifact artifact;
                Node* root = SceneRootForContext(context);
                if (!context.CompileIpcSceneArtifact(root, &artifact)) {
                    throw std::runtime_error(context.GetLastError());
                }
                return IpcSceneArtifactToPython(artifact);
            })
            .def("compiled_scene_artifact", [](EngineContext& context) {
                SimulationServer* simulation = context.GetSimulationServer();
                Ref<PhysicsWorld> world = simulation != nullptr ? simulation->GetWorld() : Ref<PhysicsWorld>();
                if (!world.IsValid()) {
                    throw std::runtime_error("Gobot context has no built physics world");
                }
                const PhysicsSceneArtifact* artifact = world->GetSceneArtifact();
                if (artifact == nullptr) {
                    throw std::runtime_error("Active physics backend does not expose a compiled scene artifact");
                }
                return SceneArtifactToPython(*artifact);
            })
            .def("rebuild_world", [](EngineContext& context, bool preserve_state) {
                if (IsSceneScriptRuntimeMutation() || context.IsScenePlayActive()) {
                    throw std::runtime_error("cannot rebuild physics world while a scene play session is active");
                }
                if (!context.RebuildWorld(preserve_state)) {
                    throw std::runtime_error(context.GetLastError());
                }
            }, py::arg("preserve_state") = true)
            .def("clear_world", [](EngineContext& context) {
                if (IsSceneScriptRuntimeMutation() || context.IsScenePlayActive()) {
                    throw std::runtime_error("cannot clear physics world while a scene play session is active");
                }
                context.ClearWorld();
            })
            .def("reset_simulation", [](EngineContext& context) {
                if (!context.ResetSimulation()) {
                    throw std::runtime_error(context.GetLastError());
                }
            })
            .def("step_once", [](EngineContext& context) {
                if (!context.StepOnce()) {
                    throw std::runtime_error(context.GetLastError());
                }
            })
            .def("step", [](EngineContext& context, std::uint64_t ticks) {
                if (!context.StepTicks(ticks)) {
                    throw std::runtime_error(context.GetLastError());
                }
            }, py::arg("ticks") = 1)
            .def("get_physics_state", [](EngineContext& context) {
                SimulationServer* simulation = context.GetSimulationServer();
                if (simulation == nullptr) {
                    throw std::runtime_error(
                            "active Gobot app context has no SimulationServer");
                }
                auto frame = simulation->CaptureStateFrame();
                if (!frame) throw std::runtime_error("simulation state is not available");
                const auto world = simulation->GetWorld();
                return RuntimeStateToPythonDict(frame->state,
                        world.IsValid() ? &world->GetSceneSnapshot() : nullptr);
            })
            .def("get_physics_state_view", [](EngineContext& context) {
                auto* simulation = context.GetSimulationServer();
                auto frame = simulation != nullptr ? simulation->CaptureStateFrame() : nullptr;
                if (!frame) {
                    throw std::runtime_error("simulation world has not been built from a scene");
                }
                auto* retained = new std::shared_ptr<const SimulationStateFrame>(std::move(frame));
                py::capsule owner(retained, [](void* pointer) {
                    delete static_cast<std::shared_ptr<const SimulationStateFrame>*>(pointer);
                });
                const auto world = simulation->GetWorld();
                auto result = RuntimeStateToPythonDict((*retained)->state,
                        world.IsValid() ? &world->GetSceneSnapshot() : nullptr, owner);
                result["epoch"] = (*retained)->epoch;
                result["tick"] = (*retained)->tick;
                result["simulation_time"] = (*retained)->simulation_time;
                return result;
            })
            .def("capture_observation_snapshot", [](EngineContext& context,
                                                    std::size_t environment_index) {
                auto* simulation = context.GetSimulationServer();
                if (simulation == nullptr) {
                    throw std::runtime_error(
                            "active Gobot app context has no SimulationServer");
                }
                SimulationPoseSnapshot pose;
                std::string error;
                if (!simulation->CaptureSimulationPoseSnapshot(environment_index, &pose, &error)) {
                    throw std::runtime_error(error.empty()
                                                     ? "failed to capture simulation observation snapshot"
                                                     : error);
                }
                return std::make_shared<ObservationSceneSnapshot>(
                        CaptureObservationSnapshotWithOverrides(
                                pose.scene_root,
                                pose.world_transform_overrides,
                                pose.simulation_time,
                                pose.simulation_tick,
                                pose.simulation_epoch,
                                pose.environment_id,
                                pose.has_simulation_state,
                                pose.environment_epoch,
                                pose.physics_state));
            },
            py::arg("environment_index") = 0,
            "Capture a non-mutating, physics-decoupled ObservationSnapshot for the requested environment.")
            .def("get_solver_diagnostics", [](EngineContext& context) {
                SimulationServer* simulation = context.GetSimulationServer();
                if (simulation == nullptr) {
                    throw std::runtime_error(
                            "active Gobot app context has no SimulationServer");
                }
                Ref<PhysicsWorld> world = simulation->GetWorld();
                if (!world.IsValid()) {
                    throw std::runtime_error(
                            "simulation world has not been built from a scene");
                }
                const PhysicsSolverDiagnostics diagnostics =
                        world->GetSolverDiagnostics();
                const char* convergence = "unknown";
                switch (diagnostics.convergence) {
                    case PhysicsSolverConvergenceStatus::Converged:
                        convergence = "converged";
                        break;
                    case PhysicsSolverConvergenceStatus::Stopped:
                        convergence = "stopped";
                        break;
                    case PhysicsSolverConvergenceStatus::Diverged:
                        convergence = "diverged";
                        break;
                    case PhysicsSolverConvergenceStatus::Unknown:
                        break;
                }
                py::dict result;
                result["total_step_time_seconds"] =
                        diagnostics.total_step_time_seconds;
                result["solve_time_seconds"] = diagnostics.solve_time_seconds;
                result["newton_iterations"] = diagnostics.newton_iterations;
                result["line_search_iterations"] =
                        diagnostics.line_search_iterations;
                result["residual_norm"] = diagnostics.residual_norm;
                result["convergence"] = convergence;
                result["execution_device"] = diagnostics.execution_device;
                result["device_native"] = diagnostics.device_native;
                result["graph_capture"] = diagnostics.graph_capture;
                result["timings_available"] = diagnostics.timings_available;
                result["linear_iterations"] = diagnostics.linear_iterations;
                py::list timings;
                for (const auto& stage : diagnostics.stage_timings) {
                    py::dict timing;
                    timing["name"] = stage.name;
                    timing["time_seconds"] = stage.time_seconds;
                    timing["calls"] = stage.calls;
                    timing["parallel_sum"] = stage.parallel_sum;
                    timings.append(std::move(timing));
                }
                result["stage_timings"] = std::move(timings);
                return result;
            })
            .def("set_link_external_force", [](EngineContext& context,
                                                  const std::string& robot,
                                                  const std::string& link,
                                                  const py::handle& point,
                                                  const py::handle& force) {
                SimulationServer* simulation = context.GetSimulationServer();
                SimulationScene* runtime_scene =
                        simulation != nullptr ? simulation->GetRuntimeScene() : nullptr;
                if (runtime_scene == nullptr) {
                    throw std::runtime_error(
                            "simulation runtime scene has not been built");
                }
                if (!runtime_scene->SetLinkExternalForce(
                            robot,
                            link,
                            PythonToVector3(point),
                            PythonToVector3(force))) {
                    throw std::runtime_error(runtime_scene->GetLastError());
                }
            },
            py::arg("robot"),
            py::arg("link"),
            py::arg("point"),
            py::arg("force"))
            .def("set_deformable_external_forces", [](EngineContext& context,
                                                         std::uint64_t stable_id,
                                                         const py::handle& forces) {
                SimulationServer* simulation = context.GetSimulationServer();
                Ref<PhysicsWorld> world =
                        simulation != nullptr ? simulation->GetWorld() : Ref<PhysicsWorld>{};
                if (!world.IsValid()) {
                    throw std::runtime_error(
                            "simulation world has not been built from a scene");
                }
                if (!world->SetDeformableExternalForces(
                            stable_id, PythonToVector3List(forces))) {
                    throw std::runtime_error(world->GetLastError());
                }
            },
            py::arg("stable_id"),
            py::arg("forces"))
            .def("clear_external_forces", [](EngineContext& context) {
                SimulationServer* simulation = context.GetSimulationServer();
                Ref<PhysicsWorld> world =
                        simulation != nullptr ? simulation->GetWorld() : Ref<PhysicsWorld>{};
                if (!world.IsValid()) {
                    throw std::runtime_error(
                            "simulation world has not been built from a scene");
                }
                world->ClearExternalForces();
            })
            .def("set_default_joint_gains", [](EngineContext& context, const py::handle& gains) {
                SimulationServer* simulation = context.GetSimulationServer();
                if (simulation == nullptr) {
                    throw std::runtime_error("active Gobot app context has no SimulationServer");
                }
                simulation->SetDefaultJointGains(JointControllerGainsFromPython(gains));
            }, py::arg("gains"))
            .def("get_default_joint_gains", [](EngineContext& context) {
                SimulationServer* simulation = context.GetSimulationServer();
                if (simulation == nullptr) {
                    throw std::runtime_error("active Gobot app context has no SimulationServer");
                }
                return ReflectedToPythonDict(simulation->GetDefaultJointGains());
            })
            .def("set_mujoco_solver_settings", [](EngineContext& context, py::dict settings) {
                SimulationServer* simulation = context.GetSimulationServer();
                if (simulation == nullptr) {
                    throw std::runtime_error("active Gobot app context has no SimulationServer");
                }
                const MuJoCoSolverSettings merged = MergeDictIntoReflected<MuJoCoSolverSettings>(
                        simulation->GetConfiguredPhysicsSettings().mujoco_solver, settings);
                PhysicsWorldSettingsOverrideMask mask;
                for (const auto& item : settings) {
                    const std::string key = py::cast<std::string>(item.first);
                    if (key == "solver") mask.solver = true;
                    else if (key == "integrator") mask.integrator = true;
                    else if (key == "cone") mask.cone = true;
                    else if (key == "jacobian") mask.jacobian = true;
                    else if (key == "iterations") mask.iterations = true;
                    else if (key == "line_search_iterations") mask.line_search_iterations = true;
                    else if (key == "no_slip_iterations") mask.no_slip_iterations = true;
                    else if (key == "convex_collision_iterations") mask.convex_collision_iterations = true;
                    else if (key == "tolerance") mask.tolerance = true;
                    else if (key == "line_search_tolerance") mask.line_search_tolerance = true;
                    else if (key == "no_slip_tolerance") mask.no_slip_tolerance = true;
                    else if (key == "convex_collision_tolerance") mask.convex_collision_tolerance = true;
                    else if (key == "impedance_ratio") mask.impedance_ratio = true;
                    else if (key == "enable_multiccd") mask.enable_multiccd = true;
                    else if (key == "disable_nativeccd") mask.disable_nativeccd = true;
                    else if (key == "disable_gravity") mask.disable_gravity = true;
                    else if (key == "enable_sleep") mask.enable_sleep = true;
                    else if (key == "enable_contact_override") mask.enable_contact_override = true;
                    else if (key == "override_margin") mask.override_margin = true;
                    else if (key == "override_solref") mask.override_solref = true;
                    else if (key == "override_solimp") mask.override_solimp = true;
                    else if (key == "override_friction") mask.override_friction = true;
                    else if (key == "memory_size_mb") mask.memory_size_mb = true;
                }
                simulation->SetMuJoCoSolverSettingsMasked(merged, mask);
                if (!simulation->GetLastError().empty()) {
                    throw std::invalid_argument(simulation->GetLastError());
                }
            }, py::arg("settings"))
            .def("get_mujoco_solver_settings", [](EngineContext& context) {
                SimulationServer* simulation = context.GetSimulationServer();
                if (simulation == nullptr) {
                    throw std::runtime_error("active Gobot app context has no SimulationServer");
                }
                return ReflectedToPythonDict(simulation->GetEffectivePhysicsSettings().mujoco_solver);
            })
            .def("get_effective_physics_settings", [](EngineContext& context) {
                SimulationServer* simulation = context.GetSimulationServer();
                if (simulation == nullptr) {
                    throw std::runtime_error("active Gobot app context has no SimulationServer");
                }
                const PhysicsWorldSettings& effective = simulation->GetEffectivePhysicsSettings();
                py::dict out;
                out["gravity"] = Vector3ToPython(effective.gravity);
                out["fixed_time_step"] = effective.fixed_time_step;
                out["default_joint_gains"] = ReflectedToPythonDict(effective.default_joint_gains);
                out["mujoco_solver"] = ReflectedToPythonDict(effective.mujoco_solver);
                py::dict pool_dict;
                switch (effective.dynamic_attachment_pool.mode) {
                    case DynamicAttachmentPoolMode::Auto:
                        pool_dict["mode"] = "auto";
                        break;
                    case DynamicAttachmentPoolMode::Disabled:
                        pool_dict["mode"] = "disabled";
                        break;
                    case DynamicAttachmentPoolMode::Explicit:
                        pool_dict["mode"] = "explicit";
                        break;
                }
                pool_dict["weld_slot_capacity"] =
                        effective.dynamic_attachment_pool.weld_slot_capacity;
                pool_dict["connect_slot_capacity"] =
                        effective.dynamic_attachment_pool.connect_slot_capacity;
                Ref<PhysicsWorld> world = simulation->GetWorld();
                if (world.IsValid()) {
                    const auto cap = world->GetDynamicAttachmentPoolCapacity();
                    pool_dict["allocated_weld_slots"] = cap.weld_slots;
                    pool_dict["allocated_connect_slots"] = cap.connect_slots;
                    if (const std::uint64_t arena_bytes = world->GetArenaMemoryBytes(); arena_bytes > 0) {
                        out["arena_memory_bytes"] = arena_bytes;
                    }
                }
                out["dynamic_attachment_pool"] = std::move(pool_dict);
                out["has_scene_authored_settings"] = simulation->HasSceneAuthoredPhysicsSettings();
                out["source_scene_path"] = simulation->GetSceneAuthoredPhysicsSettingsPath();
                out["imperative_overrides"] =
                        simulation->GetPhysicsSettingsOverrideMask().ListActiveNames();
                const bool requires_rebuild = simulation->HasPendingBuildTimePhysicsSettings();
                out["requires_rebuild"] = requires_rebuild;
                out["pending_rebuild_fields"] = simulation->GetPendingBuildTimePhysicsSettingNames();
                py::dict pending_build_settings;
                if (requires_rebuild) {
                    const PhysicsWorldSettings& configured = simulation->GetConfiguredPhysicsSettings();
                    for (const std::string& field : simulation->GetPendingBuildTimePhysicsSettingNames()) {
                        if (field == "mujoco_solver.memory_size_mb") {
                            pending_build_settings["memory_size_mb"] =
                                    configured.mujoco_solver.memory_size_mb;
                        } else if (field == "dynamic_attachment_pool") {
                            py::dict pending_pool;
                            switch (configured.dynamic_attachment_pool.mode) {
                                case DynamicAttachmentPoolMode::Auto:
                                    pending_pool["mode"] = "auto";
                                    break;
                                case DynamicAttachmentPoolMode::Disabled:
                                    pending_pool["mode"] = "disabled";
                                    break;
                                case DynamicAttachmentPoolMode::Explicit:
                                    pending_pool["mode"] = "explicit";
                                    break;
                            }
                            pending_pool["weld_slot_capacity"] =
                                    configured.dynamic_attachment_pool.weld_slot_capacity;
                            pending_pool["connect_slot_capacity"] =
                                    configured.dynamic_attachment_pool.connect_slot_capacity;
                            pending_build_settings["dynamic_attachment_pool"] = std::move(pending_pool);
                        }
                    }
                }
                out["pending_build_settings"] = std::move(pending_build_settings);
                return out;
            })
            .def("clear_physics_settings_overrides", [](EngineContext& context) {
                context.ClearPhysicsSettingsOverrides();
            })
            .def("set_dynamic_attachment_pool", [](EngineContext& context,
                                                   const std::string& mode,
                                                   std::size_t weld_slot_capacity,
                                                   std::size_t connect_slot_capacity) {
                SimulationServer* simulation = context.GetSimulationServer();
                if (simulation == nullptr) {
                    throw std::runtime_error("active Gobot app context has no SimulationServer");
                }
                DynamicAttachmentPoolSettings pool;
                if (mode == "auto" || mode == "Auto") {
                    pool = DynamicAttachmentPoolSettings::Auto();
                } else if (mode == "disabled" || mode == "Disabled") {
                    pool = DynamicAttachmentPoolSettings::Disabled();
                } else if (mode == "explicit" || mode == "Explicit") {
                    pool = DynamicAttachmentPoolSettings::Explicit(
                            weld_slot_capacity, connect_slot_capacity);
                } else {
                    throw std::invalid_argument(
                            "dynamic attachment pool mode must be 'auto', 'disabled', or 'explicit'");
                }
                simulation->SetDynamicAttachmentPoolSettings(pool);
            },
            py::arg("mode") = "auto",
            py::arg("weld_slot_capacity") = 0,
            py::arg("connect_slot_capacity") = 0)
            .def("get_dynamic_attachment_pool", [](EngineContext& context) {
                SimulationServer* simulation = context.GetSimulationServer();
                if (simulation == nullptr) {
                    throw std::runtime_error("active Gobot app context has no SimulationServer");
                }
                const auto& pool = simulation->GetPhysicsWorldSettings().dynamic_attachment_pool;
                py::dict out;
                switch (pool.mode) {
                    case DynamicAttachmentPoolMode::Auto:
                        out["mode"] = "auto";
                        break;
                    case DynamicAttachmentPoolMode::Disabled:
                        out["mode"] = "disabled";
                        break;
                    case DynamicAttachmentPoolMode::Explicit:
                        out["mode"] = "explicit";
                        break;
                }
                out["weld_slot_capacity"] = pool.weld_slot_capacity;
                out["connect_slot_capacity"] = pool.connect_slot_capacity;
                Ref<PhysicsWorld> world = simulation->GetWorld();
                if (world.IsValid()) {
                    const auto cap = world->GetDynamicAttachmentPoolCapacity();
                    out["allocated_weld_slots"] = cap.weld_slots;
                    out["allocated_connect_slots"] = cap.connect_slots;
                }
                return out;
            })
            .def("create_dynamic_attachment", [](EngineContext& context,
                                                 const py::handle& spec,
                                                 std::size_t environment_index) {
                SimulationServer* simulation = context.GetSimulationServer();
                Ref<PhysicsWorld> world =
                        simulation != nullptr ? simulation->GetWorld() : Ref<PhysicsWorld>{};
                if (!world.IsValid()) {
                    throw std::runtime_error("simulation world has not been built from a scene");
                }
                std::string error;
                const DynamicAttachmentHandle handle = world->CreateDynamicAttachment(
                        DynamicAttachmentSpecFromPython(spec), environment_index, &error);
                if (!handle.IsValid()) {
                    throw std::runtime_error(error.empty() ? world->GetLastError() : error);
                }
                return DynamicAttachmentHandleToPythonDict(handle);
            },
            py::arg("spec"),
            py::arg("environment_index") = 0)
            .def("rebind_dynamic_attachment", [](EngineContext& context,
                                                 const py::handle& handle,
                                                 const py::handle& spec,
                                                 std::size_t environment_index) {
                SimulationServer* simulation = context.GetSimulationServer();
                Ref<PhysicsWorld> world =
                        simulation != nullptr ? simulation->GetWorld() : Ref<PhysicsWorld>{};
                if (!world.IsValid()) {
                    throw std::runtime_error("simulation world has not been built from a scene");
                }
                DynamicAttachmentHandle new_handle;
                std::string error;
                if (!world->RebindDynamicAttachment(
                            DynamicAttachmentHandleFromPython(handle),
                            DynamicAttachmentSpecFromPython(spec),
                            environment_index,
                            &new_handle,
                            &error)) {
                    throw std::runtime_error(error.empty() ? world->GetLastError() : error);
                }
                return DynamicAttachmentHandleToPythonDict(new_handle);
            },
            py::arg("handle"),
            py::arg("spec"),
            py::arg("environment_index") = 0)
            .def("release_dynamic_attachment", [](EngineContext& context,
                                                  const py::handle& handle,
                                                  std::size_t environment_index) {
                SimulationServer* simulation = context.GetSimulationServer();
                Ref<PhysicsWorld> world =
                        simulation != nullptr ? simulation->GetWorld() : Ref<PhysicsWorld>{};
                if (!world.IsValid()) {
                    throw std::runtime_error("simulation world has not been built from a scene");
                }
                std::string error;
                if (!world->ReleaseDynamicAttachment(
                            DynamicAttachmentHandleFromPython(handle), environment_index, &error)) {
                    throw std::runtime_error(error.empty() ? world->GetLastError() : error);
                }
            },
            py::arg("handle"),
            py::arg("environment_index") = 0)
            .def("update_dynamic_attachment_compliance", [](EngineContext& context,
                                                            const py::handle& handle,
                                                            const py::handle& compliance,
                                                            std::size_t environment_index) {
                SimulationServer* simulation = context.GetSimulationServer();
                Ref<PhysicsWorld> world =
                        simulation != nullptr ? simulation->GetWorld() : Ref<PhysicsWorld>{};
                if (!world.IsValid()) {
                    throw std::runtime_error("simulation world has not been built from a scene");
                }
                std::string error;
                if (!world->UpdateDynamicAttachmentCompliance(
                            DynamicAttachmentHandleFromPython(handle),
                            DynamicAttachmentComplianceFromPython(compliance),
                            environment_index,
                            &error)) {
                    throw std::runtime_error(error.empty() ? world->GetLastError() : error);
                }
            },
            py::arg("handle"),
            py::arg("compliance"),
            py::arg("environment_index") = 0)
            .def("clear_dynamic_attachments", [](EngineContext& context,
                                                 std::size_t environment_index) {
                SimulationServer* simulation = context.GetSimulationServer();
                Ref<PhysicsWorld> world =
                        simulation != nullptr ? simulation->GetWorld() : Ref<PhysicsWorld>{};
                if (!world.IsValid()) {
                    throw std::runtime_error("simulation world has not been built from a scene");
                }
                world->ClearDynamicAttachments(environment_index);
            },
            py::arg("environment_index") = 0)
            .def("get_dynamic_attachments", [](EngineContext& context,
                                               std::size_t environment_index) {
                SimulationServer* simulation = context.GetSimulationServer();
                Ref<PhysicsWorld> world =
                        simulation != nullptr ? simulation->GetWorld() : Ref<PhysicsWorld>{};
                if (!world.IsValid()) {
                    throw std::runtime_error("simulation world has not been built from a scene");
                }
                const PhysicsSceneState* state = world->GetEnvironmentState(environment_index);
                if (state == nullptr) {
                    throw std::out_of_range("environment_index out of range");
                }
                py::list out;
                for (const DynamicAttachmentState& attachment : state->dynamic_attachments) {
                    out.append(DynamicAttachmentStateToPythonDict(attachment));
                }
                return out;
            },
            py::arg("environment_index") = 0)
            .def("query_attachment_pad_engagement", [](EngineContext& context,
                                                       const std::string& robot_name,
                                                       const std::string& pad_name,
                                                       const py::object& options,
                                                       std::size_t environment_index) {
                SimulationServer* simulation = context.GetSimulationServer();
                Ref<PhysicsWorld> world =
                        simulation != nullptr ? simulation->GetWorld() : Ref<PhysicsWorld>{};
                if (!world.IsValid()) {
                    throw std::runtime_error("simulation world has not been built from a scene");
                }
                const AttachmentPadEngagementResult result = world->QueryAttachmentPadEngagement(
                        {robot_name, pad_name},
                        AttachmentPadContactOptionsFromPython(options),
                        environment_index);
                return AttachmentPadEngagementResultToPythonDict(result);
            },
            py::arg("robot_name"),
            py::arg("pad_name"),
            py::arg("options") = py::none(),
            py::arg("environment_index") = 0)
            .def("attach_attachment_pad", [](EngineContext& context,
                                             const std::string& robot_name,
                                             const std::string& pad_name,
                                             const py::object& options,
                                             std::size_t environment_index) {
                SimulationServer* simulation = context.GetSimulationServer();
                Ref<PhysicsWorld> world =
                        simulation != nullptr ? simulation->GetWorld() : Ref<PhysicsWorld>{};
                if (!world.IsValid()) {
                    throw std::runtime_error("simulation world has not been built from a scene");
                }
                AttachmentPadEngagementResult engagement;
                std::string error;
                const DynamicAttachmentHandle handle = world->AttachAttachmentPad(
                        {robot_name, pad_name},
                        AttachmentPadContactOptionsFromPython(options),
                        environment_index,
                        &engagement,
                        &error);
                if (!handle.IsValid()) {
                    throw std::runtime_error(error.empty() ? world->GetLastError() : error);
                }
                py::dict out;
                out["handle"] = DynamicAttachmentHandleToPythonDict(handle);
                out["engagement"] = AttachmentPadEngagementResultToPythonDict(engagement);
                return out;
            },
            py::arg("robot_name"),
            py::arg("pad_name"),
            py::arg("options") = py::none(),
            py::arg("environment_index") = 0)
            .def("release_attachment_pad", [](EngineContext& context,
                                              const std::string& robot_name,
                                              const std::string& pad_name,
                                              std::size_t environment_index) {
                SimulationServer* simulation = context.GetSimulationServer();
                Ref<PhysicsWorld> world =
                        simulation != nullptr ? simulation->GetWorld() : Ref<PhysicsWorld>{};
                if (!world.IsValid()) {
                    throw std::runtime_error("simulation world has not been built from a scene");
                }
                std::string error;
                if (!world->ReleaseAttachmentPad({robot_name, pad_name}, environment_index, &error)) {
                    throw std::runtime_error(error.empty() ? world->GetLastError() : error);
                }
            },
            py::arg("robot_name"),
            py::arg("pad_name"),
            py::arg("environment_index") = 0)
            .def("get_attachment_pads", [](EngineContext& context,
                                           std::size_t environment_index) {
                SimulationServer* simulation = context.GetSimulationServer();
                Ref<PhysicsWorld> world =
                        simulation != nullptr ? simulation->GetWorld() : Ref<PhysicsWorld>{};
                if (!world.IsValid()) {
                    throw std::runtime_error("simulation world has not been built from a scene");
                }
                const PhysicsSceneState* state = world->GetEnvironmentState(environment_index);
                if (state == nullptr) {
                    throw std::out_of_range("environment_index out of range");
                }
                py::list out;
                for (const AttachmentPadState& pad : state->attachment_pads) {
                    out.append(AttachmentPadStateToPythonDict(pad));
                }
                return out;
            },
            py::arg("environment_index") = 0)
            .def("query_attachment_pad_wrench", [](EngineContext& context,
                                                   const std::string& robot_name,
                                                   const std::string& pad_name,
                                                   const py::object& reference_point_world,
                                                   std::size_t environment_index) {
                SimulationServer* simulation = context.GetSimulationServer();
                Ref<PhysicsWorld> world =
                        simulation != nullptr ? simulation->GetWorld() : Ref<PhysicsWorld>{};
                if (!world.IsValid()) {
                    throw std::runtime_error("simulation world has not been built from a scene");
                }
                std::optional<Vector3d> ref_point;
                if (!reference_point_world.is_none()) {
                    const py::sequence seq = reference_point_world.cast<py::sequence>();
                    if (py::len(seq) != 3) {
                        throw std::invalid_argument(
                                "reference_point_world must be a 3-element sequence of floats");
                    }
                    ref_point = Vector3d(
                            seq[0].cast<double>(),
                            seq[1].cast<double>(),
                            seq[2].cast<double>());
                }
                const AttachmentPadWrench wrench = world->QueryAttachmentPadWrench(
                        {robot_name, pad_name}, ref_point, environment_index);
                return AttachmentPadWrenchToPythonDict(wrench);
            },
            py::arg("robot_name"),
            py::arg("pad_name"),
            py::arg("reference_point_world") = py::none(),
            py::arg("environment_index") = 0)
            .def("set_attachment_pad_observation_fault", [](EngineContext& context,
                                                            const std::string& robot_name,
                                                            const std::string& pad_name,
                                                            bool faulted,
                                                            const std::string& reason,
                                                            std::size_t environment_index) {
                SimulationServer* simulation = context.GetSimulationServer();
                Ref<PhysicsWorld> world =
                        simulation != nullptr ? simulation->GetWorld() : Ref<PhysicsWorld>{};
                if (!world.IsValid()) {
                    throw std::runtime_error("simulation world has not been built from a scene");
                }
                AttachmentWrenchInvalidReason parsed_reason =
                        AttachmentWrenchInvalidReason::MissingEqualityRows;
                if (reason == "none" || reason.empty()) {
                    parsed_reason = AttachmentWrenchInvalidReason::None;
                } else if (reason == "missing_equality_rows") {
                    parsed_reason = AttachmentWrenchInvalidReason::MissingEqualityRows;
                } else if (reason == "unexpected_row_count") {
                    parsed_reason = AttachmentWrenchInvalidReason::UnexpectedRowCount;
                } else if (reason == "non_finite_force") {
                    parsed_reason = AttachmentWrenchInvalidReason::NonFiniteForce;
                } else if (reason == "invalid_body_frame") {
                    parsed_reason = AttachmentWrenchInvalidReason::InvalidBodyFrame;
                } else if (reason == "invalid_body_id") {
                    parsed_reason = AttachmentWrenchInvalidReason::InvalidBodyId;
                } else {
                    throw std::invalid_argument(
                            "unknown observation fault reason: " + reason);
                }
                std::string error;
                if (!world->SetAttachmentPadObservationFault(
                            {robot_name, pad_name},
                            faulted,
                            parsed_reason,
                            environment_index,
                            &error)) {
                    throw std::runtime_error(error.empty() ? world->GetLastError() : error);
                }
            },
            py::arg("robot_name"),
            py::arg("pad_name"),
            py::arg("faulted"),
            py::arg("reason") = "missing_equality_rows",
            py::arg("environment_index") = 0)
            .def("get_physics_debug_settings", [](EngineContext& context) {
                SimulationServer* simulation = context.GetSimulationServer();
                if (simulation == nullptr) {
                    throw std::runtime_error("active Gobot app context has no SimulationServer");
                }
                const PhysicsWorldSettings& settings =
                        simulation->GetPhysicsWorldSettings();
                py::dict result;
                result["draw_contacts"] = settings.debug_draw_contacts;
                result["draw_contact_forces"] = settings.debug_draw_contact_forces;
                result["contact_force_scale"] = settings.debug_contact_force_scale;
                result["contact_force_max_length"] =
                        settings.debug_contact_force_max_length;
                return result;
            })
            .def("get_last_error", &EngineContext::GetLastError);

    RegisterManualExternalSimulationBindings(app_context_class);
    RegisterManualAppContextBatchBindings(app_context_class);
    RegisterManualLocomotionBatchBindings(module, app_context_class);

    py::class_<PyScene, std::unique_ptr<PyScene>>(module, "Scene")
            .def_property_readonly("root", [](PyScene& scene) {
                return MakeTypedNodeObject(scene.root);
            })
            .def_property_readonly("scene_epoch", [](const PyScene& scene) {
                return scene.scene_epoch;
            });

    py::class_<PySceneTransaction>(module, "SceneTransaction")
            .def("__enter__", &PySceneTransaction::Enter, py::return_value_policy::reference_internal)
            .def("__exit__", &PySceneTransaction::Exit,
                 py::arg("exc_type"),
                 py::arg("exc_value"),
                 py::arg("traceback"));
}

} // namespace gobot::python
