#include "manual_bindings_internal.hpp"
#include "gobot/core/constraint_impedance.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gobot::python {

py::dict ResourceToPythonDict(const Ref<Resource>& resource) {
    py::dict result;
    if (!resource.IsValid()) {
        return result;
    }

    result["type"] = py::str(resource->GetClassStringName().data());
    result["path"] = resource->GetPath();
    result["name"] = resource->GetName();
    py::dict properties;
    Instance instance(resource.Get());
    const Type type = resource->GetType();
    for (const Property& property : type.get_properties()) {
        Variant value = property.get_value(instance);
        if (!value.is_valid()) {
            continue;
        }
        properties[py::str(property.get_name().data())] = VariantToPython(value);
    }
    result["properties"] = properties;
    for (const auto& item : properties) {
        result[item.first] = item.second;
    }
    return result;
}

Ref<PhysicsMaterial3D> PhysicsMaterialFromPython(const py::handle& value) {
    if (value.is_none()) {
        return {};
    }
    if (!py::isinstance<py::dict>(value)) {
        throw py::type_error("physics_material must be a dict or None");
    }

    py::dict source = py::reinterpret_borrow<py::dict>(value);
    if (source.contains("properties") && py::isinstance<py::dict>(source["properties"])) {
        source = py::reinterpret_borrow<py::dict>(source["properties"]);
    }

    Ref<PhysicsMaterial3D> material = MakeRef<PhysicsMaterial3D>();
    const auto set_if_present = [&source](const char* name, const auto& setter) {
        if (source.contains(name)) {
            setter(py::cast<RealType>(source[name]));
        }
    };
    set_if_present("sliding_friction", [&material](RealType v) { material->SetSlidingFriction(v); });
    set_if_present("torsional_friction", [&material](RealType v) { material->SetTorsionalFriction(v); });
    set_if_present("rolling_friction", [&material](RealType v) { material->SetRollingFriction(v); });
    set_if_present("restitution", [&material](RealType v) { material->SetRestitution(v); });
    set_if_present("contact_compliance", [&material](RealType v) { material->SetContactCompliance(v); });
    set_if_present("contact_damping", [&material](RealType v) { material->SetContactDamping(v); });
    if (source.contains("contact_impedance")) {
        const auto impedance = py::cast<std::vector<RealType>>(source["contact_impedance"]);
        if (!IsValidConstraintImpedance(impedance)) throw py::value_error("invalid contact_impedance curve");
        material->SetContactImpedance(impedance);
    }
    if (source.contains("contact_priority")) {
        material->SetContactPriority(py::cast<int>(source["contact_priority"]));
    }
    if (source.contains("contact_friction_mode")) {
        const auto mode = py::cast<std::string>(source["contact_friction_mode"]);
        if (mode != "auto" && mode != "frictionless" && mode != "sliding" &&
            mode != "sliding_torsional" && mode != "sliding_torsional_rolling") {
            throw py::value_error("invalid contact_friction_mode");
        }
        material->SetContactFrictionMode(mode);
    }
    return material;
}

Ref<JointActuatorConfig> JointActuatorConfigFromPython(const py::handle& value) {
    if (value.is_none()) {
        return {};
    }
    if (!py::isinstance<py::dict>(value)) {
        throw py::type_error("actuator_config must be a dict or None");
    }
    py::dict source = py::reinterpret_borrow<py::dict>(value);
    if (source.contains("properties") && py::isinstance<py::dict>(source["properties"])) {
        source = py::reinterpret_borrow<py::dict>(source["properties"]);
    }
    Ref<JointActuatorConfig> config = MakeRef<JointActuatorConfig>();
    if (source.contains("command_delay_steps")) {
        config->SetCommandDelaySteps(py::cast<std::uint32_t>(source["command_delay_steps"]));
    }
    const auto set_if_present = [&source](const char* name, const auto& setter) {
        if (source.contains(name)) {
            setter(py::cast<RealType>(source[name]));
        }
    };
    set_if_present("command_deadband", [&config](RealType v) { config->SetCommandDeadband(v); });
    set_if_present("command_slew_rate", [&config](RealType v) { config->SetCommandSlewRate(v); });
    set_if_present("strength_scale", [&config](RealType v) { config->SetStrengthScale(v); });
    set_if_present("motor_velocity_limit", [&config](RealType v) { config->SetMotorVelocityLimit(v); });
    set_if_present("motor_stall_effort", [&config](RealType v) { config->SetMotorStallEffort(v); });
    return config;
}

Ref<SensorNoiseModel> SensorNoiseModelFromPython(const py::handle& value) {
    if (value.is_none()) {
        return {};
    }
    if (!py::isinstance<py::dict>(value)) {
        throw py::type_error("noise_model must be a dict or None");
    }
    py::dict source = py::reinterpret_borrow<py::dict>(value);
    if (source.contains("properties") && py::isinstance<py::dict>(source["properties"])) {
        source = py::reinterpret_borrow<py::dict>(source["properties"]);
    }
    Ref<SensorNoiseModel> model = MakeRef<SensorNoiseModel>();
    const auto set_if_present = [&source](const char* name, const auto& setter) {
        if (source.contains(name)) {
            setter(py::cast<RealType>(source[name]));
        }
    };
    set_if_present("white_noise_stddev", [&model](RealType v) { model->SetWhiteNoiseStddev(v); });
    set_if_present("bias_mean", [&model](RealType v) { model->SetBiasMean(v); });
    set_if_present("bias_stddev", [&model](RealType v) { model->SetBiasStddev(v); });
    set_if_present("random_walk_stddev", [&model](RealType v) { model->SetRandomWalkStddev(v); });
    set_if_present("quantization_step", [&model](RealType v) { model->SetQuantizationStep(v); });
    set_if_present("clip_min", [&model](RealType v) { model->SetClipMin(v); });
    set_if_present("clip_max", [&model](RealType v) { model->SetClipMax(v); });
    if (source.contains("seed_offset")) {
        model->SetSeedOffset(py::cast<std::uint32_t>(source["seed_offset"]));
    }
    return model;
}

py::dict TransformToPythonDict(const Affine3& transform) {
    const Vector3 position = transform.translation();
    const Quaternion rotation(transform.linear());

    py::dict result;
    result["position"] = Vector3ToPython(position);
    result["quaternion"] = QuaternionWxyzToPython(rotation);
    result["matrix"] = Matrix4ToPython(transform.matrix());
    return result;
}

std::vector<double> PythonToFixedDoubleArray(const py::handle& object,
                                             py::ssize_t expected_size,
                                             const std::string& description) {
    if (py::isinstance<py::str>(object) || py::isinstance<py::bytes>(object)) {
        throw std::invalid_argument("expected a " + description);
    }

    py::array_t<double, py::array::c_style | py::array::forcecast> array =
            py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(object);
    if (!array) {
        throw std::invalid_argument("expected a " + description);
    }

    py::buffer_info info = array.request();
    if (info.ndim != 1 || info.shape[0] != expected_size) {
        throw std::invalid_argument("expected a " + description);
    }

    const auto* data = static_cast<const double*>(info.ptr);
    return std::vector<double>(data, data + expected_size);
}

Quaternion PythonToQuaternionWxyz(const py::handle& object) {
    std::vector<double> values = PythonToFixedDoubleArray(object,
                                                          4,
                                                          "4-element quaternion in [w, x, y, z] order");
    Quaternion quaternion(static_cast<RealType>(values[0]),
                          static_cast<RealType>(values[1]),
                          static_cast<RealType>(values[2]),
                          static_cast<RealType>(values[3]));
    if (quaternion.norm() <= CMP_EPSILON) {
        return Quaternion::Identity();
    }
    quaternion.normalize();
    return quaternion;
}

Vector2 PythonToVector2(const py::handle& object) {
    std::vector<double> values = PythonToFixedDoubleArray(object, 2, "2-element vector");
    return {static_cast<RealType>(values[0]), static_cast<RealType>(values[1])};
}

Color PythonToColor4(const py::handle& object) {
    py::sequence sequence = py::reinterpret_borrow<py::sequence>(object);
    if (sequence.size() != 4) {
        throw std::invalid_argument("expected a 4-element color");
    }
    return Color(static_cast<float>(py::cast<RealType>(sequence[0])),
                 static_cast<float>(py::cast<RealType>(sequence[1])),
                 static_cast<float>(py::cast<RealType>(sequence[2])),
                 static_cast<float>(py::cast<RealType>(sequence[3])));
}

py::tuple ColorToPython(const Color& color) {
    return py::make_tuple(color.red(), color.green(), color.blue(), color.alpha());
}

std::vector<Vector3> PythonToVector3List(const py::handle& object) {
    if (py::isinstance<py::str>(object) || py::isinstance<py::bytes>(object)) {
        throw std::invalid_argument("expected an N x 3 array of vectors");
    }

    py::array_t<double, py::array::c_style | py::array::forcecast> array =
            py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(object);
    if (!array) {
        throw std::invalid_argument("expected an N x 3 array of vectors");
    }
    py::buffer_info info = array.request();
    if (info.ndim != 2 || info.shape[1] != 3) {
        throw std::invalid_argument("expected an N x 3 array of vectors");
    }

    const auto* data = static_cast<const double*>(info.ptr);
    std::vector<Vector3> values;
    values.reserve(static_cast<std::size_t>(info.shape[0]));
    for (py::ssize_t row = 0; row < info.shape[0]; ++row) {
        const py::ssize_t offset = row * 3;
        values.emplace_back(static_cast<RealType>(data[offset]),
                            static_cast<RealType>(data[offset + 1]),
                            static_cast<RealType>(data[offset + 2]));
    }
    return values;
}

py::list Vector3ListToPython(const std::vector<Vector3>& values) {
    py::list result;
    for (const Vector3& value : values) {
        result.append(Vector3ToPython(value));
    }
    return result;
}

std::vector<DebugArrow> PythonToDebugArrows(const py::handle& object) {
    if (object.is_none()) {
        return {};
    }

    py::sequence sequence = py::reinterpret_borrow<py::sequence>(object);
    std::vector<DebugArrow> arrows;
    arrows.reserve(static_cast<std::size_t>(sequence.size()));
    for (py::handle item : sequence) {
        py::dict values = py::reinterpret_borrow<py::dict>(item);
        DebugArrow arrow;
        if (!values.contains("start")) {
            throw std::invalid_argument("debug arrow is missing 'start'");
        }
        if (!values.contains("vector")) {
            throw std::invalid_argument("debug arrow is missing 'vector'");
        }
        arrow.start = PythonToVector3(values["start"]);
        arrow.vector = PythonToVector3(values["vector"]);
        if (values.contains("color")) {
            arrow.color = PythonToColor4(values["color"]);
        }
        if (values.contains("scale")) {
            arrow.scale = py::cast<RealType>(values["scale"]);
        }
        if (values.contains("label")) {
            arrow.label = py::cast<std::string>(values["label"]);
        }
        if (values.contains("show_head")) {
            arrow.show_head = py::cast<bool>(values["show_head"]);
        }
        arrows.push_back(std::move(arrow));
    }
    return arrows;
}

Affine3 PythonToTransformWxyz(const py::handle& position, const py::handle& orientation) {
    Affine3 transform = Affine3::Identity();
    transform.translation() = PythonToVector3(position);
    transform.linear() = PythonToQuaternionWxyz(orientation).toRotationMatrix();
    return transform;
}

py::array_t<std::uint8_t> CaptureRgb(const py::handle& root_handle,
                                     int width,
                                     int height,
                                     const py::handle& eye,
                                     const py::handle& target,
                                     const py::handle& up,
                                     RealType fov_y,
                                     RealType z_near,
                                     RealType z_far,
                                     const py::handle& debug_arrows) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("capture size must be positive");
    }

    Node* root = nullptr;
    if (root_handle.is_none()) {
        root = ActiveSceneRoot();
    } else {
        const PyNodeHandle& handle = py::cast<const PyNodeHandle&>(root_handle);
        root = handle.Resolve();
    }
    if (root == nullptr) {
        throw std::runtime_error("cannot capture RGB without a scene root");
    }

    if (!RenderServer::HasInstance()) {
        HeadlessRenderContext& headless_context = EnsureHeadlessRenderContext();
        if (!headless_context.Initialize()) {
            throw std::runtime_error(headless_context.GetLastError());
        }
    }

    auto* render_server = RenderServer::GetInstance();
    if (render_server == nullptr) {
        throw std::runtime_error("Gobot RenderServer is not initialized");
    }

    Camera3D camera;
    camera.SetAspect(static_cast<RealType>(width) / static_cast<RealType>(height));
    camera.SetPerspective(fov_y, z_near, z_far);
    camera.SetViewMatrix(PythonToVector3(eye), PythonToVector3(target), PythonToVector3(up));

    py::array_t<std::uint8_t> array({height, width, 3});
    py::buffer_info info = array.request();
    const std::vector<DebugArrow> arrows = PythonToDebugArrows(debug_arrows);
    if (arrows.empty()) {
        RenderProductDesc desc;
        desc.width = width;
        desc.height = height;
        desc.outputs = {RenderOutputType::Rgb};
        desc.device = RenderDevice::Cpu;
        desc.mode = RenderProductMode::Minimal;
        RenderProduct product(std::move(desc));
        const std::shared_ptr<RenderFrame> frame = product.Capture(
                CaptureRenderSceneSnapshot(root), CaptureRenderViewSnapshot(camera));
        const std::shared_ptr<RenderBuffer> rgb = frame->Get(RenderOutputType::Rgb);
        if (rgb == nullptr ||
            !rgb->CopyToHost(info.ptr, static_cast<std::size_t>(width) * height * 3u)) {
            throw std::runtime_error("RGB render-product readback failed");
        }
        return array;
    }

    const RID capture_viewport = render_server->ViewportCreate();
    render_server->ViewportSetSize(capture_viewport, width, height);
    render_server->RenderSceneToViewport(capture_viewport, root, &camera);
    render_server->RenderDebugArrowsToViewport(capture_viewport, &camera, arrows);
    const std::vector<std::uint8_t> pixels =
            render_server->ReadViewportRgbPixels(capture_viewport, true);
    render_server->Free(capture_viewport);
    if (pixels.size() != static_cast<std::size_t>(width) * height * 3) {
        throw std::runtime_error("RGB capture readback returned an unexpected pixel buffer size");
    }
    std::copy(pixels.begin(), pixels.end(), static_cast<std::uint8_t*>(info.ptr));
    return array;
}

JointControllerGains JointControllerGainsFromPython(const py::handle& value) {
    if (py::isinstance<JointControllerGains>(value)) {
        return py::cast<JointControllerGains>(value);
    }
    if (py::isinstance<py::dict>(value)) {
        return DictToReflected<JointControllerGains>(py::reinterpret_borrow<py::dict>(value));
    }
    throw py::type_error("joint gains must be a JointControllerGains or dict");
}

JointControllerCommand JointControllerCommandFromPython(const py::handle& value) {
    if (py::isinstance<JointControllerCommand>(value)) {
        return py::cast<JointControllerCommand>(value);
    }
    if (!py::isinstance<py::dict>(value)) {
        throw py::type_error("joint command must be a JointControllerCommand or dict");
    }

    py::dict source = py::reinterpret_borrow<py::dict>(value);
    JointControllerCommand command;
    const auto cast_real = [](const py::handle& field_val, const char* field_name) -> RealType {
        if (py::isinstance<py::bool_>(field_val)) {
            throw py::value_error(std::string("joint command field '") + field_name + "' must be numeric");
        }
        return py::cast<RealType>(field_val);
    };

    for (const auto& item : source) {
        const std::string key = py::cast<std::string>(item.first);
        const py::handle field = item.second;
        if (key == "mode") {
            if (py::isinstance<PhysicsJointControlMode>(field)) {
                command.mode = py::cast<PhysicsJointControlMode>(field);
            } else if (py::isinstance<py::str>(field)) {
                std::string mode_str = py::cast<std::string>(field);
                std::transform(mode_str.begin(), mode_str.end(), mode_str.begin(),
                               [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
                if (mode_str == "passive") {
                    command.mode = PhysicsJointControlMode::Passive;
                } else if (mode_str == "position") {
                    command.mode = PhysicsJointControlMode::Position;
                } else if (mode_str == "velocity") {
                    command.mode = PhysicsJointControlMode::Velocity;
                } else if (mode_str == "effort") {
                    command.mode = PhysicsJointControlMode::Effort;
                } else {
                    throw py::value_error("unknown joint control mode '" + py::cast<std::string>(field) + "'");
                }
            } else {
                throw py::value_error("joint command field 'mode' must be a PhysicsJointControlMode or str");
            }
        } else if (key == "target_position") {
            command.target_position = cast_real(field, "target_position");
        } else if (key == "target_velocity") {
            command.target_velocity = cast_real(field, "target_velocity");
        } else if (key == "target_effort") {
            command.target_effort = cast_real(field, "target_effort");
        } else if (key == "compensate_bias") {
            if (!py::isinstance<py::bool_>(field)) {
                throw py::value_error("joint command field 'compensate_bias' must be a bool");
            }
            command.compensate_bias = py::cast<bool>(field);
        } else {
            throw py::value_error("unknown property '" + key + "' for JointControllerCommand");
        }
    }
    return command;
}

} // namespace gobot::python
