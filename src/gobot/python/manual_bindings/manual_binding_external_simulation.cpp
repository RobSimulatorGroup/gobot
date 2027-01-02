#include "manual_bindings_internal.hpp"
#include "gobot/log.hpp"
#include "gobot/simulation/external_simulation_driver.hpp"
#include "gobot/simulation/simulation_contact_state.hpp"
#include "gobot/simulation/simulation_data_runtime.hpp"
#include "gobot/simulation/simulation_scene_sync.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gobot::python {

class GOBOT_NO_EXPORT PyExternalSimulationDriver final : public ExternalSimulationDriver {
    GOBCLASS(PyExternalSimulationDriver, ExternalSimulationDriver)

public:
    PyExternalSimulationDriver(EngineContext* context,
                               ObjectID scene_root_id,
                               std::uint64_t scene_epoch,
                               py::object step,
                               py::object reset,
                               py::object sync_scene,
                               py::object close,
                               py::object poll,
                               py::object ready,
                               std::unordered_map<std::size_t, ObjectID> contact_roots,
                               py::object contact_snapshot)
        : context_(context),
          scene_root_id_(scene_root_id),
          scene_epoch_(scene_epoch),
          step_(std::move(step)),
          reset_(std::move(reset)),
          sync_scene_(std::move(sync_scene)),
          close_(std::move(close)),
          poll_(std::move(poll)),
          ready_(std::move(ready)),
          contact_snapshot_callback_(std::move(contact_snapshot)),
          asynchronous_(!poll_.is_none()),
          contact_roots_(std::move(contact_roots)) {
        if (contact_roots_.empty()) {
            contact_environments_.push_back(0);
        } else {
            contact_environments_.reserve(contact_roots_.size());
            for (const auto& [environment, id] : contact_roots_) {
                (void)id;
                contact_environments_.push_back(environment);
            }
            std::sort(contact_environments_.begin(), contact_environments_.end());
        }
    }

    ~PyExternalSimulationDriver() override {
        if (!Py_IsInitialized()) {
            step_.release();
            reset_.release();
            sync_scene_.release();
            close_.release();
            poll_.release();
            ready_.release();
            contact_snapshot_callback_.release();
            return;
        }
        py::gil_scoped_acquire acquire;
        ReleaseCallbacks();
    }

    bool Step(RealType fixed_delta) override {
        if (asynchronous_) {
            py::gil_scoped_acquire gil;
            py::object result;
            if (!InvokeReturning(step_, result, fixed_delta)) return false;
            return py::cast<bool>(result);
        }
        return Invoke(step_, fixed_delta);
    }

    bool Reset() override {
        contact_snapshot_.reset();
        contact_frame_.reset();
        contact_snapshot_server_epoch_ = 0;
        if (asynchronous_) {
            py::gil_scoped_acquire gil;
            py::object result;
            if (!InvokeReturning(reset_, result)) return false;
            return py::cast<bool>(result);
        }
        return Invoke(reset_);
    }

    void OnSessionClockEpochChanged(std::uint64_t session_clock_epoch) override {
        server_clock_epoch_ = session_clock_epoch;
        contact_snapshot_.reset();
        contact_frame_.reset();
        contact_snapshot_server_epoch_ = 0;
    }

    bool IsAsynchronous() const override { return asynchronous_; }
    bool CanRequestStep() override {
        if (!asynchronous_) return false;
        py::gil_scoped_acquire gil;
        py::object result;
        if (!InvokeReturning(ready_, result)) throw std::runtime_error(last_error_);
        return py::cast<bool>(result);
    }
    std::optional<ExternalSimulationCompletion> PollCompletion() override {
        py::gil_scoped_acquire gil;
        py::object result;
        if (!InvokeReturning(poll_, result)) throw std::runtime_error(last_error_);
        if (result.is_none()) return std::nullopt;
        const auto& completion = result.cast<const SimulationDataRuntime::Completion&>();
        ExternalSimulationCompletion output;
        output.physics_step = completion.operation == SimulationDataRuntime::Operation::Step;
        output.step.completed = completion.error.empty() &&
                (!output.physics_step || completion.step.Completed());
        output.step.state_valid = completion.error.empty();
        output.step.error = completion.error;
        if (!completion.clocks.empty()) {
            output.tick = completion.clocks.front().tick;
            output.simulation_time = completion.clocks.front().time;
        }
        if (output.physics_step && !completion.step.environments.empty()) {
            output.step.advanced_time = completion.step.environments.front().advanced_time;
            for (const auto& env : completion.step.environments) {
                output.step.state_valid = output.step.state_valid && env.state_valid;
                if (output.step.error.empty() && !env.error.empty()) output.step.error = env.error;
            }
        }
        // Presentation failure must not erase a committed physics tick. Report
        // it through scene synchronization, after the server commits the clock.
        presentation_error_ = completion.presentation_error;
        if (!output.step.state_valid || !presentation_error_.empty()) {
            contact_snapshot_.reset();
            contact_frame_.reset();
            contact_snapshot_server_epoch_ = 0;
        } else if (completion.snapshot) {
            contact_snapshot_ = completion.snapshot;
            contact_snapshot_server_epoch_ = server_clock_epoch_;
        }
        output.step.diagnostics.total_step_time_seconds = completion.elapsed_seconds;
        return output;
    }

    bool SyncScene() override {
        if (!presentation_error_.empty()) {
            last_error_ = "Provider snapshot failed: " + presentation_error_;
            return false;
        }
        if (!Invoke(sync_scene_)) return false;
        if (asynchronous_) {
            if (contact_snapshot_) {
                std::unordered_map<std::size_t, Affine3> transforms;
                if (!ResolveContactRootTransforms(transforms)) return false;
                const std::optional<std::uint64_t> epoch_override =
                        contact_snapshot_server_epoch_ != 0
                                ? std::optional<std::uint64_t>(contact_snapshot_server_epoch_)
                                : std::nullopt;
                try {
                    contact_frame_ = CaptureContactStateFrame(
                            *contact_snapshot_, transforms, epoch_override);
                } catch (const std::exception& error) {
                    contact_frame_.reset();
                    last_error_ = error.what();
                    return false;
                }
            }
            return true;
        }
        if (contact_snapshot_callback_ && !contact_snapshot_callback_.is_none()) {
            py::gil_scoped_acquire gil;
            py::object result;
            if (!InvokeReturning(contact_snapshot_callback_, result, contact_environments_)) {
                contact_frame_.reset();
                return false;
            }
            if (result.is_none()) {
                contact_frame_.reset();
                return true;
            }
            std::unordered_map<std::size_t, Affine3> transforms;
            if (!ResolveContactRootTransforms(transforms)) return false;
            try {
                auto decoded = DecodePythonContactSnapshot(result, contact_environments_);
                if (!decoded) {
                    contact_frame_.reset();
                    return true;
                }
                const SimulationServer* simulation =
                        (context_ != nullptr && IsAppContextLive(context_))
                                ? context_->GetSimulationServer()
                                : nullptr;
                const std::uint64_t epoch =
                        server_clock_epoch_ != 0
                                ? server_clock_epoch_
                                : (simulation != nullptr ? simulation->GetSessionClockEpoch() : 0);
                SimulationSnapshot snapshot;
                snapshot.epoch = epoch;
                snapshot.environments = contact_environments_;
                const std::uint64_t episode = simulation != nullptr ? simulation->GetEpisodeId(0) : 0;
                const std::uint64_t tick = simulation != nullptr ? simulation->GetFrameCount() : 0;
                const double sim_time =
                        simulation != nullptr ? static_cast<double>(simulation->GetSimulationTime()) : 0.0;
                snapshot.clocks.reserve(contact_environments_.size());
                for (std::size_t i = 0; i < contact_environments_.size(); ++i) {
                    snapshot.clocks.push_back({.episode = episode, .tick = tick, .microstep = tick, .time = sim_time});
                }
                snapshot.contacts = std::move(*decoded);
                contact_frame_ = CaptureContactStateFrame(snapshot, transforms);
            } catch (py::error_already_set& error) {
                contact_frame_.reset();
                last_error_ = error.what();
                error.restore();
                PyErr_Clear();
                return false;
            } catch (const std::exception& error) {
                contact_frame_.reset();
                last_error_ = error.what();
                return false;
            }
        }
        return true;
    }

    std::shared_ptr<const SimulationStateFrame> CaptureStateFrame() const override { return contact_frame_; }

    void Close() override {
        contact_snapshot_.reset();
        contact_frame_.reset();
        contact_snapshot_server_epoch_ = 0;
        server_clock_epoch_ = 0;
        if (!Py_IsInitialized()) {
            step_.release();
            reset_.release();
            sync_scene_.release();
            close_.release();
            poll_.release();
            ready_.release();
            contact_snapshot_callback_.release();
            return;
        }
        py::gil_scoped_acquire acquire;
        py::object callback = std::move(close_);
        ReleaseCallbacks();
        if (callback && !callback.is_none()) {
            if (!Invoke<false>(callback)) {
                LOG_ERROR("External simulation provider close failed: {}", last_error_);
            }
        }
    }

    const std::string& GetLastError() const override {
        return last_error_;
    }

private:
    template <bool RequireScene = true, typename... Args>
    bool Invoke(const py::object& callback, Args&&... args) {
        py::gil_scoped_acquire acquire;
        py::object ignored;
        return InvokeReturning<RequireScene>(callback, ignored, std::forward<Args>(args)...);
    }

    template <bool RequireScene = true, typename... Args>
    bool InvokeReturning(const py::object& callback, py::object& result, Args&&... args) {
        py::gil_scoped_acquire acquire;
        py::object retained_callback = callback;
        if (!retained_callback || retained_callback.is_none()) {
            last_error_ = "External simulation callback is no longer available.";
            return false;
        }
        const bool context_is_live = context_ == nullptr || IsAppContextLive(context_);
        if constexpr (RequireScene) {
            if (!context_is_live) {
                last_error_ = "External simulation context is no longer alive.";
                return false;
            }
        }
        Node* scene_root = Object::PointerCastTo<Node>(ObjectDB::GetInstance(scene_root_id_));
        if (scene_root != nullptr && scene_root->IsDeletedInUndo()) {
            scene_root = nullptr;
        }
        if constexpr (RequireScene) {
            if (scene_root == nullptr) {
                last_error_ = "External simulation scene is no longer alive.";
                return false;
            }
        }
        try {
            if (context_is_live && scene_root != nullptr) {
                PythonScriptRunner::ExecuteInSceneScriptContext(
                        context_, scene_root, scene_epoch_, [&]() {
                            result = retained_callback(std::forward<Args>(args)...);
                        });
            } else {
                result = retained_callback(std::forward<Args>(args)...);
            }
            last_error_.clear();
            return true;
        } catch (py::error_already_set& error) {
            last_error_ = error.what();
            error.restore();
            PyErr_Clear();
            return false;
        } catch (const std::exception& error) {
            last_error_ = error.what();
            return false;
        }
    }

    bool ResolveContactRootTransforms(std::unordered_map<std::size_t, Affine3>& transforms) {
        for (const auto& [environment, id] : contact_roots_) {
            const auto* root = Object::PointerCastTo<Node3D>(ObjectDB::GetInstance(id));
            if (!root || root->IsDeletedInUndo()) {
                contact_frame_.reset();
                last_error_ = "Contact presentation root is no longer alive";
                return false;
            }
            Affine3 transform = root->GetTransform();
            for (const Node* parent = root->GetParent(); parent; parent = parent->GetParent())
                if (const auto* node = Object::PointerCastTo<Node3D>(parent))
                    transform = node->GetTransform() * transform;
            transforms.emplace(environment, std::move(transform));
        }
        return true;
    }

    void ReleaseCallbacks() {
        step_ = py::object{};
        reset_ = py::object{};
        sync_scene_ = py::object{};
        close_ = py::object{};
        poll_ = py::object{};
        ready_ = py::object{};
        contact_snapshot_callback_ = py::object{};
    }

    EngineContext* context_{nullptr};
    ObjectID scene_root_id_{};
    std::uint64_t scene_epoch_{0};
    py::object step_;
    py::object reset_;
    py::object sync_scene_;
    py::object close_;
    py::object poll_;
    std::string presentation_error_;
    py::object ready_;
    py::object contact_snapshot_callback_;
    bool asynchronous_{false};
    std::uint64_t server_clock_epoch_{0};
    std::uint64_t contact_snapshot_server_epoch_{0};
    std::vector<std::size_t> contact_environments_;
    std::unordered_map<std::size_t, ObjectID> contact_roots_;
    std::shared_ptr<const SimulationSnapshot> contact_snapshot_;
    std::shared_ptr<const SimulationStateFrame> contact_frame_;
    std::string last_error_;
};

void RegisterManualExternalSimulationBindings(PyAppContextClass& app_context_class) {
    app_context_class
            .def("_begin_external_simulation", [](EngineContext& context,
                                                   py::object step,
                                                   py::object reset,
                                                   py::object sync_scene,
                                                   py::object close,
                                                   RealType fixed_time_step,
                                                   int max_sub_steps,
                                                   py::object poll,
                                                   py::object ready,
                                                   py::dict contact_roots,
                                                   py::object contact_snapshot) {
                if (poll.is_none() != ready.is_none())
                    throw std::invalid_argument("Asynchronous provider requires both poll and ready callbacks");
                if (!poll.is_none() && !contact_snapshot.is_none())
                    throw std::invalid_argument(
                            "Asynchronous provider publishes contacts through poll completions, not contact_snapshot");
                if (poll.is_none() && !contact_roots.empty() && contact_snapshot.is_none())
                    throw std::invalid_argument("Synchronous contact_roots requires a contact_snapshot callback");
                SimulationServer* simulation = context.GetSimulationServer();
                Node* root = SceneRootForContext(context);
                if (simulation == nullptr || root == nullptr) {
                    throw std::runtime_error(
                            "External simulation requires an active context and scene root");
                }
                std::unordered_map<std::size_t, ObjectID> roots;
                for (const auto& item : contact_roots) {
                    auto* target = item.second.cast<PyNode3DHandle>().ResolveAs<Node3D>();
                    if (target != root && !root->IsAncestorOf(target))
                        throw std::invalid_argument("Contact root must belong to the active scene");
                    roots.emplace(item.first.cast<std::size_t>(), target->GetInstanceId());
                }
                Ref<ExternalSimulationDriver> driver =
                        MakeRef<PyExternalSimulationDriver>(&context,
                                                            root->GetInstanceId(),
                                                            SceneEpochForContext(&context),
                                                            std::move(step),
                                                            std::move(reset),
                                                            std::move(sync_scene),
                                                            std::move(close),
                                                            std::move(poll),
                                                            std::move(ready),
                                                            std::move(roots),
                                                            std::move(contact_snapshot));
                const std::uint64_t token = simulation->BeginExternalSession(
                        std::move(driver), root, fixed_time_step, max_sub_steps);
                if (token == 0) {
                    throw std::runtime_error(simulation->GetLastError());
                }
                return token;
            },
            py::arg("step"),
            py::arg("reset"),
            py::arg("sync_scene"),
            py::arg("close"),
            py::arg("fixed_time_step"),
            py::arg("max_sub_steps") = 8,
            py::arg("poll") = py::none(),
            py::arg("ready") = py::none(),
            py::arg("contact_roots") = py::dict(),
            py::arg("contact_snapshot") = py::none())
            .def("_end_external_simulation", [](EngineContext& context, std::uint64_t token) {
                SimulationServer* simulation = context.GetSimulationServer();
                if (simulation == nullptr) {
                    throw std::runtime_error("External simulation server is unavailable");
                }
                if (!simulation->EndExternalSession(token)) {
                    throw std::runtime_error(simulation->GetLastError());
                }
                return true;
            }, py::arg("token"))
            .def("_reset_external_simulation", [](EngineContext& context, std::uint64_t token) {
                SimulationServer* simulation = context.GetSimulationServer();
                if (simulation == nullptr) {
                    throw std::runtime_error("External simulation server is unavailable");
                }
                if (!simulation->ResetExternalSession(token)) {
                    throw std::runtime_error(simulation->GetLastError());
                }
                return true;
            }, py::arg("token"))
            .def("_sync_external_simulation", [](EngineContext& context, std::uint64_t token) {
                SimulationServer* simulation = context.GetSimulationServer();
                if (simulation == nullptr) {
                    throw std::runtime_error("External simulation server is unavailable");
                }
                if (!simulation->SyncExternalSession(token)) {
                    throw std::runtime_error(simulation->GetLastError());
                }
                return true;
            }, py::arg("token"))
            .def("_set_external_simulation_diagnostics", [](EngineContext& context,
                                                              std::uint64_t token,
                                                              const py::dict& values) {
                SimulationServer* simulation = context.GetSimulationServer();
                if (simulation == nullptr) {
                    throw std::runtime_error("External simulation server is unavailable");
                }
                ExternalSessionDiagnostics diagnostics;
                const auto string_value = [&](const char* name) {
                    const py::str key(name);
                    return values.contains(key) ? py::cast<std::string>(values[key]) : std::string{};
                };
                const auto size_value = [&](const char* name) {
                    const py::str key(name);
                    return values.contains(key) ? py::cast<std::size_t>(values[key]) : std::size_t{0};
                };
                diagnostics.provider_name = string_value("provider_name");
                diagnostics.device = string_value("device");
                diagnostics.capacities = string_value("capacities");
                diagnostics.graph_status = string_value("graph_status");
                diagnostics.status = string_value("status");
                diagnostics.environment_count = size_value("environment_count");
                diagnostics.controlled_joint_count = size_value("controlled_joint_count");
                if (!simulation->SetExternalSessionDiagnostics(token, std::move(diagnostics))) {
                    throw std::runtime_error(simulation->GetLastError());
                }
                return true;
            }, py::arg("token"), py::arg("values"))
            .def("apply_link_poses", [](EngineContext& context,
                                               const std::vector<PyLink3DHandle>& links,
                                               py::array_t<float,
                                                           py::array::c_style |
                                                           py::array::forcecast> poses) {
                const py::buffer_info buffer = poses.request();
                if (buffer.ndim != 2 || buffer.shape[1] != 7 ||
                    static_cast<std::size_t>(buffer.shape[0]) != links.size()) {
                    throw std::invalid_argument(
                            "link poses must have shape [link_count, 7] in xyz+xyzw order");
                }
                const auto* values = static_cast<const float*>(buffer.ptr);
                Node* scene_root = SceneRootForContext(context);
                if (scene_root == nullptr) {
                    throw std::runtime_error("link pose batch requires an active scene root");
                }

                struct LinkPoseUpdate {
                    Link3D* link{nullptr};
                    Affine3 transform{Affine3::Identity()};
                    std::size_t depth{0};
                };
                std::vector<LinkPoseUpdate> updates;
                updates.reserve(links.size());
                std::unordered_set<Link3D*> unique_links;
                for (std::size_t index = 0; index < links.size(); ++index) {
                    Link3D* link = links[index].ResolveAs<Link3D>();
                    if (link != scene_root && !scene_root->IsAncestorOf(link)) {
                        throw std::invalid_argument(
                                "link pose batch contains a Link3D outside the active scene");
                    }
                    if (!unique_links.insert(link).second) {
                        throw std::invalid_argument("link pose batch contains a duplicate Link3D");
                    }
                    const float* pose = values + index * 7;
                    const Vector3 position(pose[0], pose[1], pose[2]);
                    if (!position.allFinite()) {
                        throw std::invalid_argument("link pose batch contains a non-finite position");
                    }
                    Quaternion orientation(pose[6], pose[3], pose[4], pose[5]);
                    if (!orientation.coeffs().allFinite() || orientation.squaredNorm() <= CMP_EPSILON2) {
                        throw std::invalid_argument("link pose batch contains an invalid quaternion");
                    }
                    orientation.normalize();
                    Affine3 transform = Affine3::Identity();
                    transform.translation() = position;
                    transform.linear() = orientation.toRotationMatrix();

                    std::size_t depth = 0;
                    for (Node* ancestor = link; ancestor != scene_root; ancestor = ancestor->GetParent()) {
                        if (ancestor == nullptr) {
                            throw std::invalid_argument(
                                    "link pose batch contains a Link3D outside the active scene");
                        }
                        ++depth;
                    }
                    updates.push_back({link, std::move(transform), depth});
                }

                // Some libstdc++ versions allocate stable_sort's temporary
                // buffer without the extended alignment required by Affine3.
                // Sort pointers so the transforms stay in aligned vector storage.
                std::vector<const LinkPoseUpdate*> ordered_updates;
                ordered_updates.reserve(updates.size());
                for (const LinkPoseUpdate& update : updates) {
                    ordered_updates.push_back(&update);
                }
                std::stable_sort(ordered_updates.begin(), ordered_updates.end(), [](const auto* left, const auto* right) {
                    return left->depth < right->depth;
                });
                for (const LinkPoseUpdate* update : ordered_updates) {
                    if (update->link->IsInsideTree()) {
                        update->link->SetGlobalTransform(update->transform);
                    } else {
                        update->link->SetTransform(update->transform);
                    }
                }
            }, py::arg("links"), py::arg("poses"))
            .def("_apply_link_pose_batch", [](EngineContext& context,
                                                py::object links,
                                                py::object poses) {
                py::cast(&context, py::return_value_policy::reference)
                        .attr("apply_link_poses")(std::move(links), std::move(poses));
            }, py::arg("links"), py::arg("poses"))
            .def("register_runtime_pose_target", [](EngineContext& context, const PyNode3DHandle& handle,
                                                     const py::handle& lower, const py::handle& upper) {
                if (!context.RegisterRuntimePoseTarget(handle.ResolveAs<Node3D>(), PythonToVector3(lower), PythonToVector3(upper)))
                    throw py::value_error("runtime pose target requires a node in the active scene and finite ordered bounds");
            }, py::arg("node"), py::arg("lower"), py::arg("upper"))
            .def("get_runtime_pose_target", [](EngineContext& context, const PyNode3DHandle& handle) -> py::object {
                const auto value=context.GetRuntimePoseTarget(handle.ResolveAs<Node3D>()->GetInstanceId());
                if (!value) return py::none();
                py::array_t<RealType> result({4,4});
                for (int r=0;r<4;++r) for(int c=0;c<4;++c) result.mutable_at(r,c)=value->matrix()(r,c);
                return result;
            }, py::arg("node"))
            .def("set_runtime_pose_target", [](EngineContext& context, const PyNode3DHandle& handle,
                    py::array_t<RealType,py::array::c_style|py::array::forcecast> values) {
                if (values.ndim()!=2 || values.shape(0)!=4 || values.shape(1)!=4) throw py::value_error("pose target must be a 4x4 matrix");
                Affine3 transform;
                for(int r=0;r<4;++r) for(int c=0;c<4;++c) transform.matrix()(r,c)=values.at(r,c);
                if (!context.SetRuntimePoseTarget(handle.ResolveAs<Node3D>()->GetInstanceId(),transform))
                    throw py::value_error("pose target must be registered and contain a finite rigid transform");
            }, py::arg("node"), py::arg("transform"))
            .def("clear_runtime_pose_target", [](EngineContext& context, const PyNode3DHandle& handle) {
                context.ClearRuntimePoseTarget(handle.ResolveAs<Node3D>()->GetInstanceId());
            }, py::arg("node"))
            .def("apply_deformable_vertices", [](EngineContext& context,
                                                  const std::vector<PyDeformableBody3DHandle>& bodies,
                                                  py::array_t<RealType,
                                                              py::array::c_style |
                                                              py::array::forcecast> positions,
                                                  const std::vector<std::size_t>& vertex_counts,
                                                  const std::string& space) {
                const py::buffer_info buffer = positions.request();
                if (buffer.ndim != 3 || buffer.shape[2] != 3 ||
                    static_cast<std::size_t>(buffer.shape[0]) != bodies.size() ||
                    vertex_counts.size() != bodies.size()) {
                    throw std::invalid_argument(
                            "deformable positions must have shape [body_count, max_vertices, 3] "
                            "with one vertex count per body");
                }
                Node* scene_root = SceneRootForContext(context);
                if (scene_root == nullptr) {
                    throw std::runtime_error(
                            "deformable vertex batch requires an active scene root");
                }
                const std::size_t max_vertices = static_cast<std::size_t>(buffer.shape[1]);
                if (space != "world" && space != "local")
                    throw std::invalid_argument("deformable vertex space must be 'world' or 'local'");
                std::vector<DeformableBody3D*> resolved;
                resolved.reserve(bodies.size());
                for (std::size_t body_index = 0; body_index < bodies.size(); ++body_index) {
                    resolved.push_back(bodies[body_index].ResolveAs<DeformableBody3D>());
                }
                SimulationSceneSync::ApplyDeformableVertices(scene_root, resolved,
                        {static_cast<const RealType*>(buffer.ptr), static_cast<std::size_t>(buffer.size)},
                        max_vertices, vertex_counts,
                        space == "local" ? SimulationVertexSpace::Local : SimulationVertexSpace::World);
            }, py::arg("bodies"), py::arg("positions"), py::arg("vertex_counts"), py::arg("space") = "world")
            .def("_apply_deformable_vertex_batch", [](EngineContext& context,
                                                       py::object bodies,
                                                       py::object positions,
                                                       py::object vertex_counts) {
                py::cast(&context, py::return_value_policy::reference)
                        .attr("apply_deformable_vertices")(
                                std::move(bodies), std::move(positions),
                                std::move(vertex_counts));
            }, py::arg("bodies"), py::arg("positions"), py::arg("vertex_counts"));
}

} // namespace gobot::python
