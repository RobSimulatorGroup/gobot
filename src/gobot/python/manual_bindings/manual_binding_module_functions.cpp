#include "manual_bindings_internal.hpp"

#include <dlpack/dlpack.h>

#include "gobot/core/sha256.hpp"
#include "gobot/scene/scene_bundle_workflow.hpp"
#include "gobot/scene/scene_descriptor.hpp"

namespace gobot {

class PythonRenderBufferBridge {
public:
    static void* DevicePointer(const RenderBuffer& buffer) {
        return buffer.storage_ != nullptr ? buffer.storage_->device_pointer : nullptr;
    }

    static std::size_t PixelStrideBytes(const RenderBuffer& buffer) {
        return buffer.storage_ != nullptr ? buffer.storage_->pixel_stride_bytes : 0;
    }

    static int DeviceId(const RenderBuffer& buffer) {
        return buffer.storage_ != nullptr ? buffer.storage_->device_id : 0;
    }
};

} // namespace gobot

namespace gobot::python {

namespace {

RenderOutputType ParseRenderOutput(const std::string& name) {
    if (name == "rgb") return RenderOutputType::Rgb;
    if (name == "linear_depth") return RenderOutputType::LinearDepth;
    if (name == "world_normal") return RenderOutputType::WorldNormal;
    if (name == "instance_id") return RenderOutputType::InstanceId;
    if (name == "semantic_id") return RenderOutputType::SemanticId;
    throw std::invalid_argument("unknown render output '" + name + "'");
}

RenderDevice ParseRenderDevice(const std::string& name) {
    if (name == "auto") return RenderDevice::Auto;
    if (name == "cpu") return RenderDevice::Cpu;
    if (name == "cuda") return RenderDevice::Cuda;
    throw std::invalid_argument("unknown render device '" + name + "'");
}

RenderProductMode ParseRenderProductMode(const std::string& name) {
    if (name == "minimal") return RenderProductMode::Minimal;
    if (name == "realtime") return RenderProductMode::Realtime;
    if (name == "progressive") return RenderProductMode::Progressive;
    throw std::invalid_argument("unknown render product mode '" + name + "'");
}

RasterAntiAliasingMode ParseRasterAntiAliasing(const std::string& name) {
    if (name == "disabled") return RasterAntiAliasingMode::Disabled;
    if (name == "fxaa") return RasterAntiAliasingMode::Fxaa;
    throw std::invalid_argument("unknown raster anti-aliasing mode '" + name + "'");
}

RasterShadowQuality ParseRasterShadowQuality(const std::string& name) {
    if (name == "disabled") return RasterShadowQuality::Disabled;
    if (name == "low") return RasterShadowQuality::Low;
    if (name == "medium") return RasterShadowQuality::Medium;
    if (name == "high") return RasterShadowQuality::High;
    throw std::invalid_argument("unknown raster shadow quality '" + name + "'");
}

const char* RasterAntiAliasingName(RasterAntiAliasingMode mode) {
    return mode == RasterAntiAliasingMode::Fxaa ? "fxaa" : "disabled";
}

const char* RasterShadowQualityName(RasterShadowQuality quality) {
    switch (quality) {
        case RasterShadowQuality::Disabled: return "disabled";
        case RasterShadowQuality::Low: return "low";
        case RasterShadowQuality::Medium: return "medium";
        case RasterShadowQuality::High: return "high";
    }
    return "disabled";
}

std::string RenderDeviceName(RenderDevice device) {
    switch (device) {
        case RenderDevice::Auto: return "auto";
        case RenderDevice::Cpu: return "cpu";
        case RenderDevice::Cuda: return "cuda";
    }
    return "unknown";
}

std::string RenderDataTypeName(RenderDataType type) {
    switch (type) {
        case RenderDataType::UInt8: return "uint8";
        case RenderDataType::Float32: return "float32";
        case RenderDataType::UInt32: return "uint32";
    }
    return "unknown";
}

py::array RenderBufferNumpy(const std::shared_ptr<RenderBuffer>& buffer) {
    if (buffer == nullptr) {
        throw std::runtime_error("cannot convert a null render buffer to NumPy");
    }
    py::dtype dtype;
    switch (buffer->GetDataType()) {
        case RenderDataType::UInt8: dtype = py::dtype::of<std::uint8_t>(); break;
        case RenderDataType::Float32: dtype = py::dtype::of<float>(); break;
        case RenderDataType::UInt32: dtype = py::dtype::of<std::uint32_t>(); break;
    }

    const std::size_t item_size = RenderDataTypeSize(buffer->GetDataType());
    const std::size_t channels = buffer->GetChannelCount();
    std::vector<py::ssize_t> shape = {
            static_cast<py::ssize_t>(buffer->GetHeight()),
            static_cast<py::ssize_t>(buffer->GetWidth())};
    std::vector<py::ssize_t> strides = {
            static_cast<py::ssize_t>(buffer->GetWidth() * channels * item_size),
            static_cast<py::ssize_t>(channels * item_size)};
    if (channels != 1) {
        shape.push_back(static_cast<py::ssize_t>(channels));
        strides.push_back(static_cast<py::ssize_t>(item_size));
    }

    py::array array;
    if (buffer->GetDevice() == RenderDevice::Cpu) {
        auto* owner = new std::shared_ptr<RenderBuffer>(buffer);
        py::capsule capsule(owner, [](void* pointer) {
            delete static_cast<std::shared_ptr<RenderBuffer>*>(pointer);
        });
        array = py::array(dtype,
                          std::move(shape),
                          std::move(strides),
                          const_cast<void*>(buffer->GetData()),
                          capsule);
    } else {
        array = py::array(dtype, std::move(shape));
        if (!buffer->CopyToHost(array.mutable_data(), buffer->GetByteSize())) {
            throw std::runtime_error("failed to copy CUDA render buffer to host memory");
        }
    }
    array.attr("setflags")(false);
    return array;
}

void DeleteRenderBufferDlpack(DLManagedTensor* tensor) {
    delete[] tensor->dl_tensor.shape;
    delete[] tensor->dl_tensor.strides;
    delete static_cast<std::shared_ptr<RenderBuffer>*>(tensor->manager_ctx);
    delete tensor;
}

void DeleteRenderBufferDlpackCapsule(PyObject* capsule) {
    if (!PyCapsule_IsValid(capsule, "dltensor")) {
        return;
    }
    auto* tensor = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor"));
    if (tensor != nullptr && tensor->deleter != nullptr) {
        tensor->deleter(tensor);
    }
}

py::capsule RenderBufferCudaDlpack(const std::shared_ptr<RenderBuffer>& buffer) {
    void* device_pointer = PythonRenderBufferBridge::DevicePointer(*buffer);
    if (device_pointer == nullptr) {
        throw std::runtime_error("CUDA render buffer has no device allocation");
    }

    const std::size_t channels = buffer->GetChannelCount();
    const std::size_t item_size = RenderDataTypeSize(buffer->GetDataType());
    std::size_t pixel_stride = PythonRenderBufferBridge::PixelStrideBytes(*buffer);
    if (pixel_stride == 0) {
        pixel_stride = channels * item_size;
    }
    if (pixel_stride % item_size != 0) {
        throw std::runtime_error("CUDA render buffer has an invalid DLPack stride");
    }

    auto* tensor = new DLManagedTensor{};
    tensor->dl_tensor.data = device_pointer;
    tensor->dl_tensor.device = {kDLCUDA, PythonRenderBufferBridge::DeviceId(*buffer)};
    tensor->dl_tensor.ndim = channels == 1 ? 2 : 3;
    switch (buffer->GetDataType()) {
        case RenderDataType::UInt8:
            tensor->dl_tensor.dtype = {kDLUInt, 8, 1};
            break;
        case RenderDataType::Float32:
            tensor->dl_tensor.dtype = {kDLFloat, 32, 1};
            break;
        case RenderDataType::UInt32:
            tensor->dl_tensor.dtype = {kDLUInt, 32, 1};
            break;
    }
    tensor->dl_tensor.shape = new std::int64_t[tensor->dl_tensor.ndim];
    tensor->dl_tensor.strides = new std::int64_t[tensor->dl_tensor.ndim];
    tensor->dl_tensor.shape[0] = buffer->GetHeight();
    tensor->dl_tensor.shape[1] = buffer->GetWidth();
    const std::int64_t pixel_stride_elements = static_cast<std::int64_t>(pixel_stride / item_size);
    tensor->dl_tensor.strides[0] = buffer->GetWidth() * pixel_stride_elements;
    tensor->dl_tensor.strides[1] = pixel_stride_elements;
    if (channels != 1) {
        tensor->dl_tensor.shape[2] = static_cast<std::int64_t>(channels);
        tensor->dl_tensor.strides[2] = 1;
    }
    tensor->dl_tensor.byte_offset = 0;
    tensor->manager_ctx = new std::shared_ptr<RenderBuffer>(buffer);
    tensor->deleter = &DeleteRenderBufferDlpack;
    return py::capsule(tensor, "dltensor", &DeleteRenderBufferDlpackCapsule);
}

py::dict IdMapToPython(const std::map<std::uint32_t, std::string>& values) {
    py::dict result;
    for (const auto& [id, value] : values) {
        result[py::int_(id)] = value;
    }
    return result;
}

py::array_t<double> Matrix4dToNumpy(const Matrix4d& m) {
    py::array_t<double> arr({4, 4});
    auto buf = arr.mutable_unchecked<2>();
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            buf(r, c) = m(r, c);
        }
    }
    return arr;
}

py::array_t<double> Matrix3dToNumpy(const Matrix3d& m) {
    py::array_t<double> arr({3, 3});
    auto buf = arr.mutable_unchecked<2>();
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            buf(r, c) = m(r, c);
        }
    }
    return arr;
}

void EnsureRenderContext() {
    if (RenderServer::HasInstance()) {
        return;
    }
    HeadlessRenderContext& context = EnsureHeadlessRenderContext();
    if (!context.Initialize()) {
        throw std::runtime_error(context.GetLastError());
    }
}

} // namespace

py::dict CameraIntrinsicsToPythonDict(const CameraIntrinsics& intrinsics) {
    py::dict d;
    d["width"] = intrinsics.width;
    d["height"] = intrinsics.height;
    d["fx"] = intrinsics.fx;
    d["fy"] = intrinsics.fy;
    d["cx"] = intrinsics.cx;
    d["cy"] = intrinsics.cy;
    d["z_near"] = intrinsics.z_near;
    d["z_far"] = intrinsics.z_far;
    d["fov_y_deg"] = intrinsics.fov_y_deg;
    d["optical_frame"] = std::string(ToString(intrinsics.optical_frame));
    d["K"] = Matrix3dToNumpy(intrinsics.KMatrix());
    return d;
}

py::dict CameraExtrinsicsToPythonDict(const CameraExtrinsics& extrinsics) {
    py::dict d;
    d["world_from_camera_gl"] = Matrix4dToNumpy(extrinsics.world_from_camera_gl);
    d["world_from_optical"] = Matrix4dToNumpy(extrinsics.world_from_optical);
    d["world_from_opencv"] = Matrix4dToNumpy(extrinsics.world_from_opencv);
    d["view_gl"] = Matrix4dToNumpy(extrinsics.view_gl);
    d["world_position"] = py::make_tuple(
            extrinsics.world_position.x(),
            extrinsics.world_position.y(),
            extrinsics.world_position.z());
    d["optical_frame"] = std::string(ToString(extrinsics.optical_frame));
    return d;
}

py::dict CapturedCameraPoseToPythonDict(const CapturedCameraPose& pose) {
    py::dict d;
    d["name"] = pose.name;
    d["scene_path"] = pose.scene_path;
    d["frame_id"] = pose.frame_id;
    d["orthographic"] = pose.orthographic;
    d["ortho_size"] = pose.ortho_size;
    d["stereo_baseline_m"] = pose.stereo_baseline_m;
    d["intrinsics"] = CameraIntrinsicsToPythonDict(pose.intrinsics);
    d["extrinsics"] = CameraExtrinsicsToPythonDict(pose.extrinsics);
    return d;
}

void RegisterManualCameraBindings(PyCamera3DClass& camera3d_class) {
    camera3d_class
            .def_property("fov_y",
                          [](const PyCamera3DHandle& h) { return h.ResolveAs<Camera3D>()->GetFovy(); },
                          [](PyCamera3DHandle& h, RealType v) {
                              ExecuteSetNodeProperty(h.ResolveAs<Camera3D>(), "fov_y", Variant(v));
                          })
            .def_property("z_near",
                          [](const PyCamera3DHandle& h) { return h.ResolveAs<Camera3D>()->GetNear(); },
                          [](PyCamera3DHandle& h, RealType v) {
                              ExecuteSetNodeProperty(h.ResolveAs<Camera3D>(), "z_near", Variant(v));
                          })
            .def_property("z_far",
                          [](const PyCamera3DHandle& h) { return h.ResolveAs<Camera3D>()->GetFar(); },
                          [](PyCamera3DHandle& h, RealType v) {
                              ExecuteSetNodeProperty(h.ResolveAs<Camera3D>(), "z_far", Variant(v));
                          })
            .def_property("projection_type",
                          [](const PyCamera3DHandle& h) { return h.ResolveAs<Camera3D>()->GetProjectionType(); },
                          [](PyCamera3DHandle& h, Camera3D::ProjectionType v) {
                              ExecuteSetNodeProperty(h.ResolveAs<Camera3D>(), "projection_type", Variant(v));
                          })
            .def_property("ortho_size",
                          [](const PyCamera3DHandle& h) { return h.ResolveAs<Camera3D>()->GetOrthoSize(); },
                          [](PyCamera3DHandle& h, RealType v) {
                              ExecuteSetNodeProperty(h.ResolveAs<Camera3D>(), "ortho_size", Variant(v));
                          })
            .def_property("image_width",
                          [](const PyCamera3DHandle& h) { return h.ResolveAs<Camera3D>()->GetImageWidth(); },
                          [](PyCamera3DHandle& h, int v) {
                              ExecuteSetNodeProperty(h.ResolveAs<Camera3D>(), "image_width", Variant(v));
                          })
            .def_property("image_height",
                          [](const PyCamera3DHandle& h) { return h.ResolveAs<Camera3D>()->GetImageHeight(); },
                          [](PyCamera3DHandle& h, int v) {
                              ExecuteSetNodeProperty(h.ResolveAs<Camera3D>(), "image_height", Variant(v));
                          })
            .def_property("optical_frame",
                          [](const PyCamera3DHandle& h) { return h.ResolveAs<Camera3D>()->GetOpticalFrame(); },
                          [](PyCamera3DHandle& h, CameraOpticalFrame v) {
                              ExecuteSetNodeProperty(h.ResolveAs<Camera3D>(), "optical_frame", Variant(v));
                          })
            .def_property("intrinsics_mode",
                          [](const PyCamera3DHandle& h) { return h.ResolveAs<Camera3D>()->GetIntrinsicsMode(); },
                          [](PyCamera3DHandle& h, CameraIntrinsicsMode v) {
                              ExecuteSetNodeProperty(h.ResolveAs<Camera3D>(), "intrinsics_mode", Variant(v));
                          })
            .def_property("fx",
                          [](const PyCamera3DHandle& h) { return h.ResolveAs<Camera3D>()->GetFx(); },
                          [](PyCamera3DHandle& h, RealType v) {
                              ExecuteSetNodeProperty(h.ResolveAs<Camera3D>(), "fx", Variant(v));
                          })
            .def_property("fy",
                          [](const PyCamera3DHandle& h) { return h.ResolveAs<Camera3D>()->GetFy(); },
                          [](PyCamera3DHandle& h, RealType v) {
                              ExecuteSetNodeProperty(h.ResolveAs<Camera3D>(), "fy", Variant(v));
                          })
            .def_property("cx",
                          [](const PyCamera3DHandle& h) { return h.ResolveAs<Camera3D>()->GetCx(); },
                          [](PyCamera3DHandle& h, RealType v) {
                              ExecuteSetNodeProperty(h.ResolveAs<Camera3D>(), "cx", Variant(v));
                          })
            .def_property("cy",
                          [](const PyCamera3DHandle& h) { return h.ResolveAs<Camera3D>()->GetCy(); },
                          [](PyCamera3DHandle& h, RealType v) {
                              ExecuteSetNodeProperty(h.ResolveAs<Camera3D>(), "cy", Variant(v));
                          })
            .def_property("stereo_baseline",
                          [](const PyCamera3DHandle& h) { return h.ResolveAs<Camera3D>()->GetStereoBaseline(); },
                          [](PyCamera3DHandle& h, RealType v) {
                              ExecuteSetNodeProperty(h.ResolveAs<Camera3D>(), "stereo_baseline", Variant(v));
                          })
            .def_property("frame_id",
                          [](const PyCamera3DHandle& h) { return h.ResolveAs<Camera3D>()->GetFrameId(); },
                          [](PyCamera3DHandle& h, const std::string& v) {
                              ExecuteSetNodeProperty(h.ResolveAs<Camera3D>(), "frame_id", Variant(v));
                          })
            .def("set_pinhole_intrinsics",
                 [](PyCamera3DHandle& h, int width, int height, RealType fx, RealType fy, RealType cx, RealType cy) {
                     auto* cam = h.ResolveAs<Camera3D>();
                     if (width < 1 || height < 1 ||
                         !std::isfinite(fx) || fx <= static_cast<RealType>(0.0) ||
                         !std::isfinite(fy) || fy <= static_cast<RealType>(0.0) ||
                         !std::isfinite(cx) || !std::isfinite(cy)) {
                         throw py::value_error("pinhole intrinsics require positive width/height/fx/fy and finite cx/cy");
                     }
                     ExecuteSetNodeProperty(cam, "image_width", Variant(width));
                     ExecuteSetNodeProperty(cam, "image_height", Variant(height));
                     ExecuteSetNodeProperty(cam, "fx", Variant(fx));
                     ExecuteSetNodeProperty(cam, "fy", Variant(fy));
                     ExecuteSetNodeProperty(cam, "cx", Variant(cx));
                     ExecuteSetNodeProperty(cam, "cy", Variant(cy));
                     ExecuteSetNodeProperty(cam, "intrinsics_mode", Variant(CameraIntrinsicsMode::Pinhole));
                 },
                 py::arg("width"), py::arg("height"),
                 py::arg("fx"), py::arg("fy"), py::arg("cx"), py::arg("cy"))
            .def("set_look_at",
                 [](PyCamera3DHandle& h, const py::handle& eye, const py::handle& target, const py::handle& up) {
                     auto* cam = h.ResolveAs<Camera3D>();
                     cam->SetViewMatrix(PythonToVector3(eye), PythonToVector3(target), PythonToVector3(up));
                 },
                 py::arg("eye"), py::arg("target"), py::arg("up") = py::make_tuple(0.0, 0.0, 1.0))
            .def("intrinsics",
                 [](const PyCamera3DHandle& h, int width, int height) {
                     return CameraIntrinsicsToPythonDict(
                             h.ResolveAs<Camera3D>()->ComputeIntrinsics(width, height));
                 },
                 py::arg("width") = 0, py::arg("height") = 0)
            .def("extrinsics",
                 [](const PyCamera3DHandle& h) {
                     return CameraExtrinsicsToPythonDict(h.ResolveAs<Camera3D>()->ComputeExtrinsics());
                 });
}

void RegisterManualModuleFunctions(py::module_& module) {
    py::class_<RenderBuffer, std::shared_ptr<RenderBuffer>>(module, "RenderBuffer")
            .def_property_readonly("name", [](const RenderBuffer& buffer) {
                return std::string(RenderOutputTypeName(buffer.GetOutputType()));
            })
            .def_property_readonly("dtype", [](const RenderBuffer& buffer) {
                return RenderDataTypeName(buffer.GetDataType());
            })
            .def_property_readonly("device", [](const RenderBuffer& buffer) {
                return RenderDeviceName(buffer.GetDevice());
            })
            .def_property_readonly("shape", [](const RenderBuffer& buffer) {
                return buffer.GetShape();
            })
            .def_property_readonly("nbytes", &RenderBuffer::GetByteSize)
            .def("numpy", &RenderBufferNumpy)
            .def("__dlpack_device__", [](const RenderBuffer& buffer) {
                const int device_id = buffer.GetDevice() == RenderDevice::Cuda
                                              ? PythonRenderBufferBridge::DeviceId(buffer)
                                              : 0;
                return py::make_tuple(buffer.GetDevice() == RenderDevice::Cuda ? 2 : 1,
                                      device_id);
            })
            .def("__dlpack__", [](const std::shared_ptr<RenderBuffer>& buffer,
                                   py::args args,
                                   py::kwargs kwargs) {
                if (buffer->GetDevice() == RenderDevice::Cuda) {
                    return py::object(RenderBufferCudaDlpack(buffer));
                }
                py::array array = RenderBufferNumpy(buffer);
                return array.attr("__dlpack__")(*args, **kwargs);
            });

    py::class_<ObservationSceneSnapshot, std::shared_ptr<ObservationSceneSnapshot>>(
            module, "ObservationSnapshot")
            .def_property_readonly("simulation_time", [](const ObservationSceneSnapshot& s) {
                return s.simulation_time;
            })
            .def_property_readonly("simulation_tick", [](const ObservationSceneSnapshot& s) {
                return s.simulation_tick;
            })
            .def_property_readonly("simulation_epoch", [](const ObservationSceneSnapshot& s) {
                return s.simulation_epoch;
            })
            .def_property_readonly("environment_epoch", [](const ObservationSceneSnapshot& s) {
                return s.environment_epoch;
            })
            .def_property_readonly("environment_id", [](const ObservationSceneSnapshot& s) {
                return s.environment_id;
            })
            .def_property_readonly("has_simulation_state", [](const ObservationSceneSnapshot& s) {
                return s.has_simulation_state;
            })
            .def_property_readonly("cameras", [](const ObservationSceneSnapshot& s) {
                py::list result;
                for (const CapturedCameraPose& pose : s.cameras) {
                    result.append(CapturedCameraPoseToPythonDict(pose));
                }
                return result;
            })
            .def("find_camera", [](const ObservationSceneSnapshot& s, const std::string& path_or_name) -> py::object {
                if (const CapturedCameraPose* by_path = s.FindCameraByPath(path_or_name)) {
                    return CapturedCameraPoseToPythonDict(*by_path);
                }
                if (const CapturedCameraPose* by_name = s.FindCameraByName(path_or_name)) {
                    return CapturedCameraPoseToPythonDict(*by_name);
                }
                return py::none();
            }, py::arg("path_or_name"))
            .def_property_readonly("attachment_pads", [](const ObservationSceneSnapshot& s) {
                py::list result;
                if (s.physics_state) {
                    for (const AttachmentPadState& pad : s.physics_state->attachment_pads) {
                        result.append(AttachmentPadStateToPythonDict(pad));
                    }
                }
                return result;
            })
            .def("find_attachment_pad", [](const ObservationSceneSnapshot& s,
                                           const std::string& robot_name,
                                           const std::string& pad_name) -> py::object {
                if (const AttachmentPadState* pad = s.FindAttachmentPad(robot_name, pad_name)) {
                    return AttachmentPadStateToPythonDict(*pad);
                }
                return py::none();
            }, py::arg("robot_name"), py::arg("pad_name"))
            .def_property_readonly("dynamic_attachments", [](const ObservationSceneSnapshot& s) {
                py::list result;
                if (s.physics_state) {
                    for (const DynamicAttachmentState& att : s.physics_state->dynamic_attachments) {
                        result.append(DynamicAttachmentStateToPythonDict(att));
                    }
                }
                return result;
            })
            .def("find_dynamic_attachment", [](const ObservationSceneSnapshot& s,
                                               const std::string& attachment_id) -> py::object {
                if (const DynamicAttachmentState* att = s.FindDynamicAttachmentById(attachment_id)) {
                    return DynamicAttachmentStateToPythonDict(*att);
                }
                return py::none();
            }, py::arg("attachment_id"))
            .def("find_link_state", [](const ObservationSceneSnapshot& s,
                                       const std::string& robot_name,
                                       const std::string& link_name) -> py::object {
                if (const PhysicsLinkState* link = s.FindLinkState(robot_name, link_name)) {
                    return LinkStateToPythonDict(*link);
                }
                return py::none();
            }, py::arg("robot_name"), py::arg("link_name"))
            .def_property_readonly("physics_state", [](const ObservationSceneSnapshot& s) -> py::object {
                if (!s.physics_state) {
                    return py::none();
                }
                return RuntimeStateToPythonDict(*s.physics_state, nullptr);
            });

    py::class_<RenderFrame, std::shared_ptr<RenderFrame>>(module, "RenderFrame")
            .def_property_readonly("frame_index", &RenderFrame::GetFrameIndex)
            .def_property_readonly("simulation_time", &RenderFrame::GetSimulationTime)
            .def_property_readonly("simulation_tick", &RenderFrame::GetSimulationTick)
            .def_property_readonly("simulation_epoch", &RenderFrame::GetSimulationEpoch)
            .def_property_readonly("environment_epoch", &RenderFrame::GetEnvironmentEpoch)
            .def_property_readonly("environment_id", &RenderFrame::GetEnvironmentId)
            .def_property_readonly("has_simulation_state", &RenderFrame::HasSimulationState)
            .def_property_readonly("frame_id", &RenderFrame::GetFrameId)
            .def_property_readonly("camera_name", &RenderFrame::GetCameraName)
            .def_property_readonly("camera_path", &RenderFrame::GetCameraPath)
            .def_property_readonly("stereo_baseline_m", &RenderFrame::GetStereoBaseline)
            .def_property_readonly("stereo_pair_id", &RenderFrame::GetStereoPairId)
            .def_property_readonly("intrinsics", [](const RenderFrame& frame) {
                return CameraIntrinsicsToPythonDict(frame.GetIntrinsics());
            })
            .def_property_readonly("extrinsics", [](const RenderFrame& frame) {
                return CameraExtrinsicsToPythonDict(frame.GetExtrinsics());
            })
            .def_property_readonly("instance_id_to_path", [](const RenderFrame& frame) {
                return IdMapToPython(frame.GetInstancePaths());
            })
            .def_property_readonly("semantic_id_to_label", [](const RenderFrame& frame) {
                return IdMapToPython(frame.GetSemanticLabels());
            })
            .def("keys", [](const RenderFrame& frame) {
                py::list result;
                for (const RenderOutputType output : frame.GetOutputs()) {
                    result.append(RenderOutputTypeName(output));
                }
                return result;
            })
            .def("__len__", [](const RenderFrame& frame) { return frame.GetOutputs().size(); })
            .def("__contains__", [](const RenderFrame& frame, const std::string& name) {
                try {
                    return frame.Contains(ParseRenderOutput(name));
                } catch (const std::invalid_argument&) {
                    return false;
                }
            })
            .def("__getitem__", [](const RenderFrame& frame, const std::string& name) {
                std::shared_ptr<RenderBuffer> buffer = frame.Get(ParseRenderOutput(name));
                if (buffer == nullptr) {
                    throw py::key_error(name);
                }
                return buffer;
            });

    py::class_<RenderProduct, std::shared_ptr<RenderProduct>>(module, "RenderProduct")
            .def_property_readonly("width", [](const RenderProduct& product) {
                return product.GetDesc().width;
            })
            .def_property_readonly("height", [](const RenderProduct& product) {
                return product.GetDesc().height;
            })
            .def_property_readonly("device", [](const RenderProduct& product) {
                return RenderDeviceName(product.GetDevice());
            });

    py::class_<CameraSensor, std::shared_ptr<CameraSensor>>(module, "_CameraSensor")
            .def(py::init([](const PyNodeHandle& camera_handle,
                             const py::object& root_object,
                             int width,
                             int height,
                             const std::vector<std::string>& output_names,
                             const std::string& device,
                             const std::string& mode,
                             std::size_t frame_slots) {
                EnsureRuntimeContext();
                auto* camera = Object::PointerCastTo<Camera3D>(camera_handle.Resolve());
                if (camera == nullptr) {
                    throw py::type_error("CameraSensor camera must reference a Camera3D node");
                }
                Node* root = root_object.is_none()
                                     ? ActiveSceneRoot()
                                     : py::cast<const PyNodeHandle&>(root_object).Resolve();
                if (root == nullptr) {
                    throw std::runtime_error("CameraSensor requires a scene root");
                }
                RenderProductDesc desc;
                desc.width = width;
                desc.height = height;
                desc.device = ParseRenderDevice(device);
                desc.mode = ParseRenderProductMode(mode);
                desc.frame_slots = frame_slots;
                desc.outputs.clear();
                for (const std::string& output_name : output_names) {
                    desc.outputs.push_back(ParseRenderOutput(output_name));
                }
                return std::make_shared<CameraSensor>(camera, root, std::move(desc));
            }),
            py::arg("camera"),
            py::arg("root") = py::none(),
            py::arg("width") = 640,
            py::arg("height") = 480,
            py::arg("outputs") = std::vector<std::string>{"rgb"},
            py::arg("device") = "auto",
            py::arg("mode") = "minimal",
            py::arg("frame_slots") = 3)
            .def_property_readonly("render_product", &CameraSensor::GetRenderProduct)
            .def("capture", [](CameraSensor& sensor,
                               const std::shared_ptr<ObservationSceneSnapshot>& snapshot) {
                EnsureRenderContext();
                return snapshot ? sensor.Capture(*snapshot) : sensor.Capture();
            }, py::arg("snapshot") = nullptr);

    py::class_<StereoCameraFrame>(module, "StereoCameraFrame")
            .def_readonly("left", &StereoCameraFrame::left)
            .def_readonly("right", &StereoCameraFrame::right)
            .def_readonly("simulation_time", &StereoCameraFrame::simulation_time)
            .def_readonly("simulation_tick", &StereoCameraFrame::simulation_tick)
            .def_readonly("simulation_epoch", &StereoCameraFrame::simulation_epoch)
            .def_readonly("environment_epoch", &StereoCameraFrame::environment_epoch)
            .def_readonly("environment_id", &StereoCameraFrame::environment_id)
            .def_readonly("has_simulation_state", &StereoCameraFrame::has_simulation_state)
            .def_readonly("pair_id", &StereoCameraFrame::pair_id)
            .def_readonly("baseline_m", &StereoCameraFrame::baseline_m)
            .def_property_readonly("left_from_right_optical", [](const StereoCameraFrame& frame) {
                return Matrix4dToNumpy(frame.left_from_right_optical);
            })
            .def_property_readonly("left_from_right_opencv", [](const StereoCameraFrame& frame) {
                return Matrix4dToNumpy(frame.left_from_right_opencv);
            });

    py::class_<StereoCameraSensor, std::shared_ptr<StereoCameraSensor>>(module, "_StereoCameraSensor")
            .def(py::init([](const PyNodeHandle& camera_handle,
                             const py::object& right_camera_object,
                             const py::object& root_object,
                             int width,
                             int height,
                             double baseline_override,
                             const std::vector<std::string>& output_names,
                             const std::string& device,
                             const std::string& mode,
                             std::size_t frame_slots) {
                EnsureRuntimeContext();
                auto* left_cam = Object::PointerCastTo<Camera3D>(camera_handle.Resolve());
                if (left_cam == nullptr) {
                    throw py::type_error("StereoCameraSensor camera must reference a Camera3D node");
                }
                Node* root = root_object.is_none()
                                     ? ActiveSceneRoot()
                                     : py::cast<const PyNodeHandle&>(root_object).Resolve();
                if (root == nullptr) {
                    throw std::runtime_error("StereoCameraSensor requires a scene root");
                }
                RenderProductDesc desc;
                desc.width = width;
                desc.height = height;
                desc.device = ParseRenderDevice(device);
                desc.mode = ParseRenderProductMode(mode);
                desc.frame_slots = frame_slots;
                desc.outputs.clear();
                for (const std::string& output_name : output_names) {
                    desc.outputs.push_back(ParseRenderOutput(output_name));
                }
                if (!right_camera_object.is_none()) {
                    auto* right_cam = Object::PointerCastTo<Camera3D>(
                            py::cast<const PyNodeHandle&>(right_camera_object).Resolve());
                    if (right_cam == nullptr) {
                        throw py::type_error("StereoCameraSensor right_camera must reference a Camera3D node");
                    }
                    return std::make_shared<StereoCameraSensor>(left_cam, right_cam, root, std::move(desc));
                }
                return std::make_shared<StereoCameraSensor>(left_cam, root, std::move(desc), baseline_override);
            }),
            py::arg("camera"),
            py::arg("right_camera") = py::none(),
            py::arg("root") = py::none(),
            py::arg("width") = 640,
            py::arg("height") = 480,
            py::arg("baseline") = -1.0,
            py::arg("outputs") = std::vector<std::string>{"rgb"},
            py::arg("device") = "auto",
            py::arg("mode") = "minimal",
            py::arg("frame_slots") = 3)
            .def_property_readonly("left_render_product", &StereoCameraSensor::GetLeftRenderProduct)
            .def_property_readonly("right_render_product", &StereoCameraSensor::GetRightRenderProduct)
            .def("capture", [](StereoCameraSensor& sensor,
                               const std::shared_ptr<ObservationSceneSnapshot>& snapshot) {
                EnsureRenderContext();
                return snapshot ? sensor.Capture(*snapshot) : sensor.Capture();
            }, py::arg("snapshot") = nullptr);

    module.def("_capture_observation_snapshot",
               [](const py::object& root_object,
                  double simulation_time,
                  std::uint64_t simulation_tick,
                  std::uint64_t simulation_epoch,
                  std::uint32_t environment_id,
                  bool has_simulation_state,
                  std::uint64_t environment_epoch) {
                   EnsureRuntimeContext();
                   Node* root = root_object.is_none()
                                        ? ActiveSceneRoot()
                                        : py::cast<const PyNodeHandle&>(root_object).Resolve();
                   if (root == nullptr) {
                       throw std::runtime_error("capture_observation_snapshot requires a scene root");
                   }
                   return std::make_shared<ObservationSceneSnapshot>(
                           CaptureObservationSnapshot(root,
                                                      simulation_time,
                                                      simulation_tick,
                                                      simulation_epoch,
                                                      environment_id,
                                                      has_simulation_state,
                                                      environment_epoch));
               },
               py::arg("root") = py::none(),
               py::arg("simulation_time") = 0.0,
               py::arg("simulation_tick") = 0,
               py::arg("simulation_epoch") = 0,
               py::arg("environment_id") = 0,
               py::arg("has_simulation_state") = false,
               py::arg("environment_epoch") = 0);

    module.def("_get_raster_settings", []() {
        EnsureRenderContext();
        const RasterRendererSettings settings =
                RenderServer::GetInstance()->GetSceneRendererSettings().raster;
        py::dict result;
        result["frustum_culling"] = settings.frustum_culling;
        result["anti_aliasing"] = RasterAntiAliasingName(settings.anti_aliasing);
        result["shadow_quality"] = RasterShadowQualityName(settings.shadow_quality);
        result["shadow_distance"] = settings.shadow_distance;
        return result;
    });
    module.def("_set_raster_settings", [](const py::dict& values) {
        EnsureRenderContext();
        SceneRendererSettings settings = RenderServer::GetInstance()->GetSceneRendererSettings();
        for (const auto& entry : values) {
            const std::string key = py::cast<std::string>(entry.first);
            if (key == "frustum_culling") {
                settings.raster.frustum_culling = py::cast<bool>(entry.second);
            } else if (key == "anti_aliasing") {
                settings.raster.anti_aliasing =
                        ParseRasterAntiAliasing(py::cast<std::string>(entry.second));
            } else if (key == "shadow_quality") {
                settings.raster.shadow_quality =
                        ParseRasterShadowQuality(py::cast<std::string>(entry.second));
            } else if (key == "shadow_distance") {
                settings.raster.shadow_distance = py::cast<RealType>(entry.second);
                if (!std::isfinite(settings.raster.shadow_distance) ||
                    settings.raster.shadow_distance <= 0.0) {
                    throw py::value_error("shadow_distance must be a finite positive number");
                }
            } else {
                throw py::key_error("unknown raster setting '" + key + "'");
            }
        }
        RenderServer::GetInstance()->SetSceneRendererSettings(settings);
    });

    module.def("set_project_path", [](const std::string& project_path) {
        EngineContext& context = GetActiveAppContext();
        if (IsSceneScriptRuntimeMutation() || context.IsScenePlayActive()) {
            throw std::runtime_error("cannot change project path while a scene play session is active");
        }
        if (!context.SetProjectPath(project_path)) {
            throw std::runtime_error("failed to set Gobot project path '" + project_path + "'");
        }
    });

    py::module_ app_module = module.def_submodule("app", "Gobot application runtime context.");
    app_module.def("context", []() {
        return std::shared_ptr<EngineContext>(&GetActiveAppContext(), [](EngineContext*) {});
    });
    app_module.def("create_context", []() {
        return CreateAppContext();
    });

    module.def("load_scene", [](const std::string& scene_path) {
        EnsureRuntimeContext();
        std::string resolved_source_path;
        {
            ProjectSettings::Scope project_scope(GetActiveAppContext().GetProjectSettings());
            resolved_source_path = ResolveAbsoluteResourcePath(scene_path);
            if (resolved_source_path.empty()) {
                const std::string normalized = NormalizeResourcePath(scene_path);
                resolved_source_path = normalized.empty() ? scene_path : normalized;
            }
        }
        return std::make_unique<PyScene>(LoadSceneRoot(scene_path), std::move(resolved_source_path));
    }, py::arg("scene_path"));

    module.def("create_node", [](const std::string& type_name, const std::string& name) {
        EnsureRuntimeContext();
        return MakeTypedNodeObject(CreateNode(type_name, name), PyNodeOwnership::DetachedOwned);
    }, py::arg("type_name"), py::arg("name") = "");

    module.def("transaction", [](const std::string& name) {
        EnsureRuntimeContext();
        return PySceneTransaction(name);
    }, py::arg("name") = "Scene Transaction");

    module.def("undo", []() {
        EnsureRuntimeContext();
        if (IsSceneScriptRuntimeMutation()) {
            return false;
        }
        return GetActiveAppContext().UndoSceneCommand();
    });

    module.def("redo", []() {
        EnsureRuntimeContext();
        if (IsSceneScriptRuntimeMutation()) {
            return false;
        }
        return GetActiveAppContext().RedoSceneCommand();
    });

    module.def("create_box_collision", [](const std::string& name,
                                          const py::handle& size,
                                          const py::handle& position) {
        EnsureRuntimeContext();
        return MakeCollisionShape3DHandle(CreateBoxCollision(name, PythonToVector3(size), PythonToVector3(position)),
                                          PyNodeOwnership::DetachedOwned);
    }, py::arg("name"), py::arg("size"), py::arg("position") = py::make_tuple(0.0, 0.0, 0.0),
       py::return_value_policy::move);

    module.def("create_box_visual", [](const std::string& name,
                                       const py::handle& size,
                                       const py::handle& position) {
        EnsureRuntimeContext();
        return MakeMeshInstance3DHandle(CreateBoxVisual(name, PythonToVector3(size), PythonToVector3(position)),
                                        PyNodeOwnership::DetachedOwned);
    }, py::arg("name"), py::arg("size"), py::arg("position") = py::make_tuple(0.0, 0.0, 0.0),
       py::return_value_policy::move);

    module.def("create_cylinder_collision", [](const std::string& name,
                                               RealType radius,
                                               RealType height,
                                               const py::handle& position) {
        EnsureRuntimeContext();
        return MakeCollisionShape3DHandle(
                CreateCylinderCollision(name, radius, height, PythonToVector3(position)),
                PyNodeOwnership::DetachedOwned);
    }, py::arg("name"), py::arg("radius"), py::arg("height"),
       py::arg("position") = py::make_tuple(0.0, 0.0, 0.0),
       py::return_value_policy::move);

    module.def("create_cylinder_visual", [](const std::string& name,
                                            RealType radius,
                                            RealType height,
                                            const py::handle& position,
                                            bool z_up) {
        EnsureRuntimeContext();
        return MakeMeshInstance3DHandle(
                CreateCylinderVisual(name, radius, height, PythonToVector3(position), z_up),
                PyNodeOwnership::DetachedOwned);
    }, py::arg("name"), py::arg("radius"), py::arg("height"),
       py::arg("position") = py::make_tuple(0.0, 0.0, 0.0), py::arg("z_up") = true,
       py::return_value_policy::move);

    module.def("create_sphere_collision", [](const std::string& name,
                                             RealType radius,
                                             const py::handle& position) {
        EnsureRuntimeContext();
        return MakeCollisionShape3DHandle(
                CreateSphereCollision(name, radius, PythonToVector3(position)),
                PyNodeOwnership::DetachedOwned);
    }, py::arg("name"), py::arg("radius"),
       py::arg("position") = py::make_tuple(0.0, 0.0, 0.0),
       py::return_value_policy::move);

    module.def("create_sphere_visual", [](const std::string& name,
                                          RealType radius,
                                          const py::handle& position) {
        EnsureRuntimeContext();
        return MakeMeshInstance3DHandle(
                CreateSphereVisual(name, radius, PythonToVector3(position)),
                PyNodeOwnership::DetachedOwned);
    }, py::arg("name"), py::arg("radius"),
       py::arg("position") = py::make_tuple(0.0, 0.0, 0.0),
       py::return_value_policy::move);

    module.def("create_plane_collision", [](const std::string& name,
                                            const py::handle& position) {
        EnsureRuntimeContext();
        return MakeCollisionShape3DHandle(
                CreatePlaneCollision(name, PythonToVector3(position)),
                PyNodeOwnership::DetachedOwned);
    }, py::arg("name"), py::arg("position") = py::make_tuple(0.0, 0.0, 0.0),
       py::return_value_policy::move);

    module.def("create_plane_visual", [](const std::string& name,
                                         const py::handle& size,
                                         const py::handle& position) {
        EnsureRuntimeContext();
        return MakeMeshInstance3DHandle(
                CreatePlaneVisual(name, PythonToVector2(size), PythonToVector3(position)),
                PyNodeOwnership::DetachedOwned);
    }, py::arg("name"), py::arg("size"),
       py::arg("position") = py::make_tuple(0.0, 0.0, 0.0),
       py::return_value_policy::move);

    module.def("save_scene", [](PyNodeHandle& root, const std::string& path, bool flatten) {
        EnsureRuntimeContext();
        std::string error;
        if (!SaveSceneRoot(root.Resolve(), path, flatten, &error)) {
            const std::string detail = error.empty() ? std::string{} : (": " + error);
            throw std::runtime_error("failed to save Gobot scene to '" + path + "'" + detail);
        }
    }, py::arg("root"), py::arg("path"), py::arg("flatten") = false);

    module.def("import_mjcf_scene", [](const std::string& xml_path,
                                       const std::string& scene_path,
                                       const std::optional<std::string>& name,
                                       const std::optional<std::string>& script,
                                       bool import_physics_settings) {
        EnsureRuntimeContext();
        ImportMJCFScene(xml_path, scene_path, name, script, import_physics_settings);
    }, py::arg("xml_path"),
       py::arg("scene_path"),
       py::arg("name") = py::none(),
       py::arg("script") = py::none(),
       py::arg("import_physics_settings") = false);

    module.def("load_resource", [](const std::string& path, const std::string& type_hint) {
        EnsureRuntimeContext();
        ProjectSettings::Scope project_scope(GetActiveAppContext().GetProjectSettings());
        return ResourceToPythonDict(ResourceLoader::Load(path, type_hint));
    }, py::arg("path"), py::arg("type_hint") = "");

    module.def("_node_from_id", [](std::uint64_t id, const py::object& context_object) -> py::object {
        EnsureRuntimeContext();
        auto* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(ObjectID(id)));
        if (node == nullptr || node->IsDeletedInUndo()) {
            return py::none();
        }
        if (IsSceneScriptRuntimeMutation() && !IsNodeAccessibleInActivePlayScript(node)) {
            return py::none();
        }
        EngineContext* context = context_object.is_none() ? nullptr : py::cast<EngineContext*>(context_object);
        EngineContext* handle_context = context != nullptr ? context : ContextForNode(node);
        return MakeTypedNodeObject(node,
                                   PyNodeOwnership::Borrowed,
                                   handle_context,
                                   SceneEpochForContext(handle_context));
    }, py::arg("id"), py::arg("context") = py::none());

    module.def("_capture_rgb",
               [](const py::object& root,
                  int width,
                  int height,
                  const py::handle& eye,
                  const py::handle& target,
                  const py::handle& up,
                  RealType fov_y,
                  RealType z_near,
                  RealType z_far,
                  const py::handle& debug_arrows) {
                   EnsureRuntimeContext();
                   return CaptureRgb(root, width, height, eye, target, up, fov_y, z_near, z_far, debug_arrows);
               },
               py::arg("root") = py::none(),
               py::arg("width") = 640,
               py::arg("height") = 480,
               py::arg("eye") = py::make_tuple(2.4, -3.0, 1.6),
               py::arg("target") = py::make_tuple(0.0, 0.0, 0.5),
               py::arg("up") = py::make_tuple(0.0, 0.0, 1.0),
               py::arg("fov_y") = 60.0,
               py::arg("z_near") = 0.05,
               py::arg("z_far") = 200.0,
               py::arg("debug_arrows") = py::none());

    auto set_debug_arrows = [](const py::handle& debug_arrows) {
        EnsureRuntimeContext();
        GetActiveAppContext().SetDebugArrows(PythonToDebugArrows(debug_arrows));
    };
    module.def("_set_debug_arrows", set_debug_arrows, py::arg("debug_arrows"));
    module.def("set_debug_arrows", set_debug_arrows, py::arg("debug_arrows"));

    auto clear_debug_arrows = []() {
        EnsureRuntimeContext();
        GetActiveAppContext().ClearDebugArrows();
    };
    module.def("_clear_debug_arrows", clear_debug_arrows);
    module.def("clear_debug_arrows", clear_debug_arrows);

    module.def("_shutdown_headless_render_context", []() {
        ShutdownHeadlessRenderContext();
    });

    module.def("create_test_scene", []() {
        EnsureRuntimeContext();
        return std::make_unique<PyScene>(CreateTestRobotScene());
    });

    module.def("backend_infos", []() {
        EnsureRuntimeContext();
        py::list infos;
        for (const PhysicsBackendInfo& info : PhysicsServer::GetBackendInfos()) {
            infos.append(ReflectedToPythonDict(info));
        }
        return infos;
    });

    module.def("get_build_real_precision", []() {
        return std::string(ReadOnlySceneExtractor::GetBuildRealPrecision());
    });

    module.def("extract_scene_descriptor",
               [](const std::string& scene_path,
                  bool require_double_precision,
                  bool include_compiled_mujoco_artifact,
                  bool fail_on_unresolved_overrides,
                  bool fail_on_compile_warnings,
                  bool require_authored_stable_ids) {
                   EnsureRuntimeContext();
                   ReadOnlySceneExportOptions options;
                   options.require_double_precision = require_double_precision;
                   options.include_compiled_mujoco_artifact = include_compiled_mujoco_artifact;
                   options.fail_on_unresolved_overrides = fail_on_unresolved_overrides;
                   options.fail_on_compile_warnings = fail_on_compile_warnings;
                   options.require_authored_stable_ids = require_authored_stable_ids;
                   const ReadOnlySceneExportResult result =
                           ReadOnlySceneExtractor::LoadAndExtractFromPath(scene_path, options);
                   if (!result.ok) {
                       throw std::runtime_error(
                               std::string("[") + ToString(result.error_code) + "] " + result.error);
                   }
                   const std::string json_text = ReadOnlySceneExtractor::ToJson(result.descriptor).dump();
                   return py::module_::import("json").attr("loads")(json_text);
               },
               py::arg("scene_path"),
               py::arg("require_double_precision") = true,
               py::arg("include_compiled_mujoco_artifact") = false,
               py::arg("fail_on_unresolved_overrides") = true,
               py::arg("fail_on_compile_warnings") = false,
               py::arg("require_authored_stable_ids") = false);

    module.def("validate_readonly_scene",
               [](const std::string& scene_path,
                  bool require_double_precision,
                  bool include_compiled_mujoco_artifact,
                  bool fail_on_unresolved_overrides,
                  bool fail_on_compile_warnings,
                  bool require_authored_stable_ids,
                  bool check_initial_self_contacts,
                  double initial_self_contact_penetration_threshold_m,
                  bool fail_on_initial_self_contact) {
                   EnsureRuntimeContext();
                   ReadOnlySceneExportOptions options;
                   options.require_double_precision = require_double_precision;
                   options.include_compiled_mujoco_artifact = include_compiled_mujoco_artifact;
                   options.fail_on_unresolved_overrides = fail_on_unresolved_overrides;
                   options.fail_on_compile_warnings = fail_on_compile_warnings;
                   options.require_authored_stable_ids = require_authored_stable_ids;
                   options.check_initial_self_contacts = check_initial_self_contacts;
                   options.initial_self_contact_penetration_threshold_m =
                           initial_self_contact_penetration_threshold_m;
                   options.fail_on_initial_self_contact = fail_on_initial_self_contact;
                   const SceneValidationReport report =
                           SceneBundleWorkflow::ValidateSceneFromPath(scene_path, options);
                   const std::string json_text = SceneBundleWorkflow::ToJson(report).dump();
                   return py::module_::import("json").attr("loads")(json_text);
               },
               py::arg("scene_path"),
               py::arg("require_double_precision") = true,
               py::arg("include_compiled_mujoco_artifact") = false,
               py::arg("fail_on_unresolved_overrides") = true,
               py::arg("fail_on_compile_warnings") = false,
               py::arg("require_authored_stable_ids") = false,
               py::arg("check_initial_self_contacts") = true,
               py::arg("initial_self_contact_penetration_threshold_m") = 0.001,
               py::arg("fail_on_initial_self_contact") = false);

    module.def("export_readonly_scene_bundle",
               [](const std::string& scene_path,
                  const std::string& output_dir,
                  bool require_double_precision,
                  bool include_compiled_mujoco_artifact,
                  bool fail_on_unresolved_overrides,
                  bool fail_on_compile_warnings,
                  bool overwrite,
                  bool require_authored_stable_ids,
                  bool check_initial_self_contacts,
                  double initial_self_contact_penetration_threshold_m,
                  bool fail_on_initial_self_contact) {
                   EnsureRuntimeContext();
                   ReadOnlySceneExportOptions options;
                   options.require_double_precision = require_double_precision;
                   options.include_compiled_mujoco_artifact = include_compiled_mujoco_artifact;
                   options.fail_on_unresolved_overrides = fail_on_unresolved_overrides;
                   options.fail_on_compile_warnings = fail_on_compile_warnings;
                   options.require_authored_stable_ids = require_authored_stable_ids;
                   options.check_initial_self_contacts = check_initial_self_contacts;
                   options.initial_self_contact_penetration_threshold_m =
                           initial_self_contact_penetration_threshold_m;
                   options.fail_on_initial_self_contact = fail_on_initial_self_contact;
                   ReadOnlySceneBundleWriteOptions write_options;
                   write_options.overwrite_existing = overwrite;
                   const SceneBundleExportReport report = SceneBundleWorkflow::ExportSceneBundleFromPath(
                           scene_path, output_dir, options, write_options);
                   if (!report.ok) {
                       throw std::runtime_error(
                               std::string("[") + ToString(report.error_code) + "] " + report.error);
                   }
                   const std::string json_text = SceneBundleWorkflow::ToJson(report).dump();
                   return py::module_::import("json").attr("loads")(json_text);
               },
               py::arg("scene_path"),
               py::arg("output_dir"),
               py::arg("require_double_precision") = true,
               py::arg("include_compiled_mujoco_artifact") = false,
               py::arg("fail_on_unresolved_overrides") = true,
               py::arg("fail_on_compile_warnings") = false,
               py::arg("overwrite") = false,
               py::arg("require_authored_stable_ids") = false,
               py::arg("check_initial_self_contacts") = true,
               py::arg("initial_self_contact_penetration_threshold_m") = 0.001,
               py::arg("fail_on_initial_self_contact") = false);

    module.def("verify_readonly_scene_bundle",
               [](const std::string& bundle_dir,
                  bool require_double_precision,
                  bool verify_sha256,
                  const std::string& against_project_dir,
                  const std::string& source_scene_override) {
                   EnsureRuntimeContext();
                   SceneBundleVerifyOptions options;
                   options.require_double_precision = require_double_precision;
                   options.verify_sha256 = verify_sha256;
                   options.against_project_dir = against_project_dir;
                   options.source_scene_override = source_scene_override;
                   const SceneBundleVerifyReport report =
                           SceneBundleWorkflow::VerifySceneBundle(bundle_dir, options);
                   const std::string json_text = SceneBundleWorkflow::ToJson(report).dump();
                   return py::module_::import("json").attr("loads")(json_text);
               },
               py::arg("bundle_dir"),
               py::arg("require_double_precision") = true,
               py::arg("verify_sha256") = true,
               py::arg("against_project_dir") = "",
               py::arg("source_scene_override") = "");

    module.def("run_scene_catalog_batch",
               [](const std::string& catalog_path,
                  const std::string& mode,
                  bool overwrite,
                  bool allow_f32_override,
                  bool fail_on_warnings_override,
                  bool require_authored_stable_ids_override,
                  bool fail_on_initial_self_contact_override) {
                   EnsureRuntimeContext();
                   SceneCatalogBatchOptions options;
                   if (mode == "validate") {
                       options.mode = SceneCatalogBatchMode::Validate;
                   } else if (mode == "export") {
                       options.mode = SceneCatalogBatchMode::Export;
                   } else if (mode == "verify") {
                       options.mode = SceneCatalogBatchMode::Verify;
                   } else {
                       throw std::invalid_argument(
                               "mode must be 'validate', 'export', or 'verify', got '" + mode + "'");
                   }
                   options.overwrite_existing = overwrite;
                   options.allow_f32_override = allow_f32_override;
                   options.fail_on_warnings_override = fail_on_warnings_override;
                   options.require_authored_stable_ids_override = require_authored_stable_ids_override;
                   options.fail_on_initial_self_contact_override = fail_on_initial_self_contact_override;
                   const SceneCatalogBatchReport report =
                           SceneBundleWorkflow::RunSceneCatalogBatch(catalog_path, options);
                   const std::string json_text = SceneBundleWorkflow::ToJson(report).dump();
                   return py::module_::import("json").attr("loads")(json_text);
               },
               py::arg("catalog_path"),
               py::arg("mode") = "validate",
               py::arg("overwrite") = false,
               py::arg("allow_f32_override") = false,
               py::arg("fail_on_warnings_override") = false,
               py::arg("require_authored_stable_ids_override") = false,
               py::arg("fail_on_initial_self_contact_override") = false);

    module.def("diff_readonly_scene_bundles",
               [](const std::string& before_bundle_dir,
                  const std::string& after_bundle_dir,
                  bool require_double_precision,
                  double position_tolerance_m,
                  double angle_tolerance_deg,
                  double mass_tolerance_kg,
                  double param_tolerance) {
                   EnsureRuntimeContext();
                   SceneBundleDiffOptions options;
                   options.require_double_precision = require_double_precision;
                   options.position_tolerance_m = position_tolerance_m;
                   options.angle_tolerance_deg = angle_tolerance_deg;
                   options.mass_tolerance_kg = mass_tolerance_kg;
                   options.param_tolerance = param_tolerance;
                   const SceneBundleDiffReport report = SceneBundleWorkflow::DiffSceneBundles(
                           before_bundle_dir, after_bundle_dir, options);
                   const std::string json_text = SceneBundleWorkflow::ToJson(report).dump();
                   return py::module_::import("json").attr("loads")(json_text);
               },
               py::arg("before_bundle_dir"),
               py::arg("after_bundle_dir"),
               py::arg("require_double_precision") = true,
               py::arg("position_tolerance_m") = 1e-6,
               py::arg("angle_tolerance_deg") = 1e-4,
               py::arg("mass_tolerance_kg") = 1e-6,
               py::arg("param_tolerance") = 1e-9);

}

} // namespace gobot::python
