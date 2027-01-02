/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mujoco_bundle_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <Eigen/Geometry>
#include <fmt/format.h>

namespace gobot::mujoco_detail {

#ifdef GOBOT_HAS_MUJOCO
namespace {

constexpr double kQuaternionNormTolerance = 1.0e-3;

bool EqualsAsciiCaseInsensitive(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

bool IsXmlNameChar(char c) {
    const unsigned char uc = static_cast<unsigned char>(c);
    return std::isalnum(uc) || c == '_' || c == '-' || c == ':' || c == '.';
}

// Rejects external filesystem references (<include ...>, file=..., meshdir=..., texturedir=...,
// assetdir=..., modelfile=...) so mj_loadXML(..., &vfs, ...) stays strictly hermetic in memory.
bool ValidateHermeticSelfContainedXml(std::string_view xml, std::string* out_error) {
    const std::size_t n = xml.size();
    std::size_t i = 0;
    while (i < n) {
        const std::size_t lt = xml.find('<', i);
        if (lt == std::string_view::npos) {
            break;
        }
        if (lt + 3 < n && xml.substr(lt, 4) == "<!--") {
            const std::size_t end_comment = xml.find("-->", lt + 4);
            if (end_comment == std::string_view::npos) {
                if (out_error) *out_error = "Unterminated XML comment in compiled_model.xml.";
                return false;
            }
            i = end_comment + 3;
            continue;
        }
        if (lt + 1 >= n) {
            break;
        }
        const char next = xml[lt + 1];
        if (next == '?' || next == '!' || next == '/') {
            const std::size_t gt = xml.find('>', lt + 2);
            if (gt == std::string_view::npos) {
                break;
            }
            i = gt + 1;
            continue;
        }

        // Parse opening tag name.
        std::size_t pos = lt + 1;
        while (pos < n && IsXmlNameChar(xml[pos])) {
            ++pos;
        }
        const std::string_view tag_name = xml.substr(lt + 1, pos - (lt + 1));
        if (EqualsAsciiCaseInsensitive(tag_name, "include")) {
            if (out_error) {
                *out_error = "Compiled bundle XML must be self-contained and must not contain <include> elements.";
            }
            return false;
        }

        // Scan attributes inside this tag respecting quoted attribute values.
        while (pos < n) {
            while (pos < n && std::isspace(static_cast<unsigned char>(xml[pos]))) {
                ++pos;
            }
            if (pos >= n) {
                break;
            }
            if (xml[pos] == '>') {
                ++pos;
                break;
            }
            if (xml[pos] == '/' && pos + 1 < n && xml[pos + 1] == '>') {
                pos += 2;
                break;
            }
            const std::size_t attr_start = pos;
            while (pos < n && IsXmlNameChar(xml[pos])) {
                ++pos;
            }
            const std::string_view attr_name = xml.substr(attr_start, pos - attr_start);
            while (pos < n && std::isspace(static_cast<unsigned char>(xml[pos]))) {
                ++pos;
            }
            if (pos < n && xml[pos] == '=') {
                ++pos;
                while (pos < n && std::isspace(static_cast<unsigned char>(xml[pos]))) {
                    ++pos;
                }
                if (pos < n && (xml[pos] == '"' || xml[pos] == '\'')) {
                    const char quote = xml[pos++];
                    const std::size_t val_start = pos;
                    while (pos < n && xml[pos] != quote) {
                        ++pos;
                    }
                    const std::string_view attr_val = xml.substr(val_start, pos - val_start);
                    if (pos < n && xml[pos] == quote) {
                        ++pos;
                    }
                    if (!attr_val.empty() &&
                        (EqualsAsciiCaseInsensitive(attr_name, "file") ||
                         EqualsAsciiCaseInsensitive(attr_name, "modelfile") ||
                         EqualsAsciiCaseInsensitive(attr_name, "meshdir") ||
                         EqualsAsciiCaseInsensitive(attr_name, "texturedir") ||
                         EqualsAsciiCaseInsensitive(attr_name, "assetdir"))) {
                        if (out_error) {
                            *out_error = fmt::format(
                                    "Compiled bundle XML must be self-contained; disallowed external reference "
                                    "attribute '{}={}' on <{}>.",
                                    attr_name, attr_val, tag_name);
                        }
                        return false;
                    }
                }
            } else if (pos == attr_start) {
                ++pos;
            }
        }
        i = pos;
    }
    return true;
}

bool ValidateVirtualFilename(std::string_view name) {
    if (name.empty() || name.size() > 128) {
        return false;
    }
    for (char c : name) {
        const unsigned char uc = static_cast<unsigned char>(c);
        const bool ok = std::isalnum(uc) || c == '_' || c == '-' || c == '.';
        if (!ok) {
            return false;
        }
    }
    return name != "." && name != "..";
}

bool AllFiniteArray(const mjtNum* data, mjtSize count) {
    if (count <= 0) {
        return true;
    }
    if (data == nullptr) {
        return false;
    }
    for (mjtSize i = 0; i < count; ++i) {
        if (!std::isfinite(static_cast<double>(data[i]))) {
            return false;
        }
    }
    return true;
}

bool FiniteNear(double actual, double expected, double tol) {
    return std::isfinite(actual) && std::isfinite(expected) &&
           std::isfinite(tol) && tol >= 0.0 &&
           std::abs(actual - expected) <= tol;
}

double ScaledTolerance(double base_tol, double expected) {
    if (!std::isfinite(base_tol) || base_tol < 0.0) {
        return 0.0;
    }
    if (!std::isfinite(expected)) {
        return base_tol;
    }
    return base_tol * std::max(1.0, std::abs(expected));
}

bool MapSolverStringToMuJoCo(std::string_view solver, int* out_val) {
    if (solver == "pgs") {
        *out_val = mjSOL_PGS;
        return true;
    }
    if (solver == "cg") {
        *out_val = mjSOL_CG;
        return true;
    }
    if (solver == "newton") {
        *out_val = mjSOL_NEWTON;
        return true;
    }
    return false;
}

bool MapIntegratorStringToMuJoCo(std::string_view integrator, int* out_val) {
    if (integrator == "euler") {
        *out_val = mjINT_EULER;
        return true;
    }
    if (integrator == "rk4") {
        *out_val = mjINT_RK4;
        return true;
    }
    if (integrator == "implicit") {
        *out_val = mjINT_IMPLICIT;
        return true;
    }
    if (integrator == "implicitfast") {
        *out_val = mjINT_IMPLICITFAST;
        return true;
    }
    return false;
}

bool MapConeStringToMuJoCo(std::string_view cone, int* out_val) {
    if (cone == "pyramidal") {
        *out_val = mjCONE_PYRAMIDAL;
        return true;
    }
    if (cone == "elliptic") {
        *out_val = mjCONE_ELLIPTIC;
        return true;
    }
    return false;
}

bool MapJacobianStringToMuJoCo(std::string_view jacobian, int* out_val) {
    if (jacobian == "dense") {
        *out_val = mjJAC_DENSE;
        return true;
    }
    if (jacobian == "sparse") {
        *out_val = mjJAC_SPARSE;
        return true;
    }
    if (jacobian == "auto") {
        *out_val = mjJAC_AUTO;
        return true;
    }
    return false;
}

const char* MuJoCoBodyNameOrFallback(const mjModel* model, int body_id) {
    if (model == nullptr || body_id < 0 || body_id >= model->nbody) {
        return "<invalid>";
    }
    const char* name = mj_id2name(model, mjOBJ_BODY, body_id);
    return name != nullptr ? name : (body_id == 0 ? "world" : "<unnamed>");
}

bool ValidateModelNumericFiniteness(const mjModel* model, std::string* out_error) {
    auto check_scalar = [&](const char* name, double value) -> bool {
        if (!std::isfinite(value)) {
            if (out_error) {
                *out_error = fmt::format("Compiled MuJoCo model contains non-finite scalar parameter '{}'.", name);
            }
            return false;
        }
        return true;
    };
    auto check_arr = [&](const char* name, const mjtNum* ptr, mjtSize count) -> bool {
        if (!AllFiniteArray(ptr, count)) {
            if (out_error) {
                *out_error = fmt::format("Compiled MuJoCo model contains non-finite value in array '{}'.", name);
            }
            return false;
        }
        return true;
    };

    const mjOption& opt = model->opt;
    if (!check_scalar("opt.timestep", opt.timestep) ||
        !check_arr("opt.gravity", opt.gravity, 3) ||
        !check_arr("opt.wind", opt.wind, 3) ||
        !check_arr("opt.magnetic", opt.magnetic, 3) ||
        !check_scalar("opt.density", opt.density) ||
        !check_scalar("opt.viscosity", opt.viscosity) ||
        !check_scalar("opt.impratio", opt.impratio) ||
        !check_scalar("opt.tolerance", opt.tolerance) ||
        !check_scalar("opt.ls_tolerance", opt.ls_tolerance) ||
        !check_scalar("opt.noslip_tolerance", opt.noslip_tolerance) ||
        !check_scalar("opt.ccd_tolerance", opt.ccd_tolerance) ||
        !check_scalar("opt.o_margin", opt.o_margin) ||
        !check_arr("opt.o_solref", opt.o_solref, mjNREF) ||
        !check_arr("opt.o_solimp", opt.o_solimp, mjNIMP) ||
        !check_arr("opt.o_friction", opt.o_friction, 5)) {
        return false;
    }

    if (!check_arr("body_pos", model->body_pos, 3 * model->nbody) ||
        !check_arr("body_quat", model->body_quat, 4 * model->nbody) ||
        !check_arr("body_ipos", model->body_ipos, 3 * model->nbody) ||
        !check_arr("body_iquat", model->body_iquat, 4 * model->nbody) ||
        !check_arr("body_mass", model->body_mass, model->nbody) ||
        !check_arr("body_inertia", model->body_inertia, 3 * model->nbody) ||
        !check_arr("body_invweight0", model->body_invweight0, 2 * model->nbody) ||
        !check_arr("body_gravcomp", model->body_gravcomp, model->nbody) ||
        !check_arr("qpos0", model->qpos0, model->nq) ||
        !check_arr("jnt_pos", model->jnt_pos, 3 * model->njnt) ||
        !check_arr("jnt_axis", model->jnt_axis, 3 * model->njnt) ||
        !check_arr("jnt_range", model->jnt_range, 2 * model->njnt) ||
        !check_arr("jnt_actfrcrange", model->jnt_actfrcrange, 2 * model->njnt) ||
        !check_arr("jnt_solref", model->jnt_solref, static_cast<mjtSize>(mjNREF) * model->njnt) ||
        !check_arr("jnt_solimp", model->jnt_solimp, static_cast<mjtSize>(mjNIMP) * model->njnt) ||
        !check_arr("dof_armature", model->dof_armature, model->nv) ||
        !check_arr("dof_damping", model->dof_damping, model->nv) ||
        !check_arr("dof_frictionloss", model->dof_frictionloss, model->nv) ||
        !check_arr("dof_invweight0", model->dof_invweight0, model->nv) ||
        !check_arr("dof_M0", model->dof_M0, model->nv) ||
        !check_arr("geom_pos", model->geom_pos, 3 * model->ngeom) ||
        !check_arr("geom_quat", model->geom_quat, 4 * model->ngeom) ||
        !check_arr("geom_size", model->geom_size, 3 * model->ngeom) ||
        !check_arr("geom_friction", model->geom_friction, 3 * model->ngeom) ||
        !check_arr("geom_solref", model->geom_solref, static_cast<mjtSize>(mjNREF) * model->ngeom) ||
        !check_arr("geom_solimp", model->geom_solimp, static_cast<mjtSize>(mjNIMP) * model->ngeom) ||
        !check_arr("geom_margin", model->geom_margin, model->ngeom) ||
        !check_arr("geom_gap", model->geom_gap, model->ngeom) ||
        !check_arr("hfield_size", model->hfield_size, 4 * model->nhfield) ||
        !check_arr("site_pos", model->site_pos, 3 * model->nsite) ||
        !check_arr("site_quat", model->site_quat, 4 * model->nsite) ||
        !check_arr("eq_data", model->eq_data, static_cast<mjtSize>(mjNEQDATA) * model->neq) ||
        !check_arr("eq_solref", model->eq_solref, static_cast<mjtSize>(mjNREF) * model->neq) ||
        !check_arr("eq_solimp", model->eq_solimp, static_cast<mjtSize>(mjNIMP) * model->neq) ||
        !check_arr("actuator_gear", model->actuator_gear, 6 * model->nu) ||
        !check_arr("actuator_gainprm", model->actuator_gainprm, static_cast<mjtSize>(mjNGAIN) * model->nu) ||
        !check_arr("actuator_biasprm", model->actuator_biasprm, static_cast<mjtSize>(mjNBIAS) * model->nu) ||
        !check_arr("actuator_dynprm", model->actuator_dynprm, static_cast<mjtSize>(mjNDYN) * model->nu) ||
        !check_arr("actuator_ctrlrange", model->actuator_ctrlrange, 2 * model->nu) ||
        !check_arr("actuator_forcerange", model->actuator_forcerange, 2 * model->nu) ||
        !check_arr("actuator_actrange", model->actuator_actrange, 2 * model->nu) ||
        !check_arr("sensor_cutoff", model->sensor_cutoff, model->nsensor) ||
        !check_arr("sensor_noise", model->sensor_noise, model->nsensor) ||
        !check_arr("sensor_delay", model->sensor_delay, model->nsensor) ||
        !check_arr("sensor_interval", model->sensor_interval, 2 * model->nsensor)) {
        return false;
    }
    return true;
}

} // namespace

bool LoadAndVerifyBundleModel(const PhysicsBundleContract& contract,
                              std::unique_ptr<mjModel, ModelDeleter>* out_model,
                              std::unique_ptr<mjData, DataDeleter>* out_data,
                              PhysicsBundleVerificationReport* out_report,
                              std::vector<int>* out_dynamic_eq_ids) {
    PhysicsBundleVerificationReport report;
    auto fail = [&](const char* code, std::string msg) -> bool {
        report.ok = false;
        report.error_code = code;
        report.error = std::move(msg);
        if (out_report != nullptr) {
            *out_report = std::move(report);
        }
        return false;
    };

    if (contract.compiled_xml_bytes.empty()) {
        return fail("model_load_failed", "Compiled MuJoCo XML payload is empty.");
    }
    if (contract.compiled_xml_bytes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return fail("model_load_failed", "Compiled MuJoCo XML payload exceeds MuJoCo VFS buffer size limit.");
    }
    if (!ValidateVirtualFilename(contract.virtual_xml_name)) {
        return fail("model_load_failed",
                    "Invalid virtual XML filename '" + contract.virtual_xml_name + "' for in-memory VFS.");
    }
    {
        std::string hermetic_err;
        if (!ValidateHermeticSelfContainedXml(contract.compiled_xml_bytes, &hermetic_err)) {
            return fail("model_load_failed", std::move(hermetic_err));
        }
    }

    const double num_tol =
            (std::isfinite(contract.numeric_tolerance) && contract.numeric_tolerance > 0.0)
                    ? contract.numeric_tolerance
                    : 1.0e-12;
    const double key_tol =
            (std::isfinite(contract.keyframe_tolerance) && contract.keyframe_tolerance > 0.0)
                    ? contract.keyframe_tolerance
                    : num_tol;

    // 1. Load exclusively from the already SHA-256-verified in-memory XML bytes via mjVFS.
    mjVFS vfs;
    mj_defaultVFS(&vfs);
    struct VfsGuard {
        mjVFS* ptr{nullptr};
        ~VfsGuard() {
            if (ptr != nullptr) {
                mj_deleteVFS(ptr);
            }
        }
    } vfs_guard{&vfs};

    const int add_rc = mj_addBufferVFS(
            &vfs,
            contract.virtual_xml_name.c_str(),
            contract.compiled_xml_bytes.data(),
            static_cast<int>(contract.compiled_xml_bytes.size()));
    if (add_rc != 0) {
        return fail("model_load_failed",
                    fmt::format("mj_addBufferVFS failed with code {} for '{}'.",
                                add_rc, contract.virtual_xml_name));
    }

    char mj_err[kMuJoCoErrorBufferSize] = {};
    std::unique_ptr<mjModel, ModelDeleter> model(
            mj_loadXML(contract.virtual_xml_name.c_str(), &vfs, mj_err, static_cast<int>(sizeof(mj_err))));
    if (!model) {
        return fail("model_load_failed",
                    fmt::format("mj_loadXML failed on verified in-memory bundle XML: {}",
                                mj_err[0] != '\0' ? mj_err : "unknown MuJoCo XML parse error"));
    }

    report.nq = static_cast<std::size_t>(model->nq);
    report.nv = static_cast<std::size_t>(model->nv);
    report.nu = static_cast<std::size_t>(model->nu);
    report.nbody = static_cast<std::size_t>(model->nbody);
    report.njoint = static_cast<std::size_t>(model->njnt);
    report.ngeom = static_cast<std::size_t>(model->ngeom);
    report.nsensor = static_cast<std::size_t>(model->nsensor);
    report.nhfield = static_cast<std::size_t>(model->nhfield);

    // 2. Strict structural cross-check: dimensions, options, pools, bodies, joints, DOFs, actuators.
    auto check_dim = [&](const char* name, std::size_t actual, std::size_t expected) -> bool {
        if (actual != expected) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model dimension '{}' mismatch: model={}, descriptor={}.",
                                    name, actual, expected));
        }
        return true;
    };
    if (!check_dim("nq", report.nq, contract.nq) ||
        !check_dim("nv", report.nv, contract.nv) ||
        !check_dim("nu", report.nu, contract.nu) ||
        !check_dim("nbody", report.nbody, contract.nbody) ||
        !check_dim("njoint", report.njoint, contract.njoint) ||
        !check_dim("ngeom", report.ngeom, contract.ngeom) ||
        !check_dim("nsensor", report.nsensor, contract.nsensor) ||
        !check_dim("nhfield", report.nhfield, contract.nhfield)) {
        return false;
    }

    if (!std::isfinite(model->opt.timestep) || model->opt.timestep <= 0.0 ||
        !std::isfinite(contract.fixed_time_step_s) || contract.fixed_time_step_s <= 0.0 ||
        !FiniteNear(model->opt.timestep, contract.fixed_time_step_s, num_tol)) {
        return fail("model_descriptor_mismatch",
                    fmt::format("Compiled MuJoCo timestep ({:.17g}) disagrees with descriptor fixed_time_step_s ({:.17g}).",
                                model->opt.timestep, contract.fixed_time_step_s));
    }
    for (int k = 0; k < 3; ++k) {
        const double expected_g = contract.gravity_mps2[static_cast<std::size_t>(k)];
        if (!FiniteNear(model->opt.gravity[k], expected_g, ScaledTolerance(num_tol, expected_g))) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo gravity[{}] ({:.17g}) disagrees with descriptor ({:.17g}).",
                                    k, model->opt.gravity[k], expected_g));
        }
    }
    const bool model_disable_gravity = (model->opt.disableflags & mjDSBL_GRAVITY) != 0;
    if (model_disable_gravity != contract.disable_gravity) {
        return fail("model_descriptor_mismatch",
                    fmt::format("Compiled MuJoCo disable_gravity ({}) disagrees with descriptor ({}).",
                                model_disable_gravity ? "true" : "false",
                                contract.disable_gravity ? "true" : "false"));
    }

    int expected_solver = mjSOL_NEWTON;
    int expected_integrator = mjINT_EULER;
    int expected_cone = mjCONE_PYRAMIDAL;
    int expected_jacobian = mjJAC_AUTO;
    if (!MapSolverStringToMuJoCo(contract.solver, &expected_solver) ||
        !MapIntegratorStringToMuJoCo(contract.integrator, &expected_integrator) ||
        !MapConeStringToMuJoCo(contract.cone, &expected_cone) ||
        !MapJacobianStringToMuJoCo(contract.jacobian, &expected_jacobian)) {
        return fail("model_descriptor_mismatch",
                    fmt::format("Descriptor specifies unsupported MuJoCo solver/integrator/cone/jacobian "
                                "('{}', '{}', '{}', '{}').",
                                contract.solver, contract.integrator, contract.cone, contract.jacobian));
    }
    if (model->opt.solver != expected_solver) {
        return fail("model_descriptor_mismatch",
                    fmt::format("Compiled MuJoCo solver ({}) disagrees with descriptor solver '{}' (expected {}).",
                                model->opt.solver, contract.solver, expected_solver));
    }
    if (model->opt.integrator != expected_integrator) {
        return fail("model_descriptor_mismatch",
                    fmt::format("Compiled MuJoCo integrator ({}) disagrees with descriptor integrator '{}' (expected {}).",
                                model->opt.integrator, contract.integrator, expected_integrator));
    }
    if (model->opt.cone != expected_cone) {
        return fail("model_descriptor_mismatch",
                    fmt::format("Compiled MuJoCo cone ({}) disagrees with descriptor cone '{}' (expected {}).",
                                model->opt.cone, contract.cone, expected_cone));
    }
    if (model->opt.jacobian != expected_jacobian) {
        return fail("model_descriptor_mismatch",
                    fmt::format("Compiled MuJoCo jacobian ({}) disagrees with descriptor jacobian '{}' (expected {}).",
                                model->opt.jacobian, contract.jacobian, expected_jacobian));
    }
    if (model->opt.iterations != contract.solver_iterations ||
        model->opt.ls_iterations != contract.line_search_iterations ||
        model->opt.noslip_iterations != contract.no_slip_iterations ||
        model->opt.ccd_iterations != contract.convex_collision_iterations) {
        return fail("model_descriptor_mismatch",
                    fmt::format("Compiled MuJoCo solver iteration counts ({}, {}, {}, {}) disagree with "
                                "descriptor ({}, {}, {}, {}).",
                                model->opt.iterations, model->opt.ls_iterations,
                                model->opt.noslip_iterations, model->opt.ccd_iterations,
                                contract.solver_iterations, contract.line_search_iterations,
                                contract.no_slip_iterations, contract.convex_collision_iterations));
    }
    if (!FiniteNear(model->opt.tolerance, contract.solver_tolerance,
                    ScaledTolerance(num_tol, contract.solver_tolerance)) ||
        !FiniteNear(model->opt.ls_tolerance, contract.line_search_tolerance,
                    ScaledTolerance(num_tol, contract.line_search_tolerance)) ||
        !FiniteNear(model->opt.noslip_tolerance, contract.no_slip_tolerance,
                    ScaledTolerance(num_tol, contract.no_slip_tolerance)) ||
        !FiniteNear(model->opt.ccd_tolerance, contract.convex_collision_tolerance,
                    ScaledTolerance(num_tol, contract.convex_collision_tolerance)) ||
        !FiniteNear(model->opt.impratio, contract.impedance_ratio,
                    ScaledTolerance(num_tol, contract.impedance_ratio))) {
        return fail("model_descriptor_mismatch",
                    "Compiled MuJoCo solver tolerances or impratio disagree with descriptor physics_settings.");
    }
    const bool model_enable_multiccd = (model->opt.disableflags & mjDSBL_MULTICCD) == 0;
    const bool model_disable_nativeccd = (model->opt.disableflags & mjDSBL_NATIVECCD) != 0;
    const bool model_enable_sleep = (model->opt.enableflags & mjENBL_SLEEP) != 0;
    const bool model_enable_override = (model->opt.enableflags & mjENBL_OVERRIDE) != 0;
    if (model_enable_multiccd != contract.enable_multiccd ||
        model_disable_nativeccd != contract.disable_nativeccd ||
        model_enable_sleep != contract.enable_sleep ||
        model_enable_override != contract.enable_contact_override) {
        return fail("model_descriptor_mismatch",
                    "Compiled MuJoCo solver enable/disable flags disagree with descriptor physics_settings.");
    }

    {
        std::string finite_err;
        if (!ValidateModelNumericFiniteness(model.get(), &finite_err)) {
            return fail("model_descriptor_mismatch", std::move(finite_err));
        }
    }

    std::vector<int> dynamic_eq_ids;
    dynamic_eq_ids.reserve(contract.dynamic_weld_slot_count + contract.dynamic_connect_slot_count);
    for (std::size_t i = 0; i < contract.dynamic_weld_slot_count; ++i) {
        const std::string eq_name = fmt::format("gobot_dyn_weld_{}", i);
        const int eq_id = mj_name2id(model.get(), mjOBJ_EQUALITY, eq_name.c_str());
        if (eq_id < 0 || model->eq_type[eq_id] != mjEQ_WELD) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model is missing dynamic Weld pool slot '{}'.", eq_name));
        }
        dynamic_eq_ids.push_back(eq_id);
    }
    for (std::size_t i = 0; i < contract.dynamic_connect_slot_count; ++i) {
        const std::string eq_name = fmt::format("gobot_dyn_connect_{}", i);
        const int eq_id = mj_name2id(model.get(), mjOBJ_EQUALITY, eq_name.c_str());
        if (eq_id < 0 || model->eq_type[eq_id] != mjEQ_CONNECT) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model is missing dynamic Connect pool slot '{}'.", eq_name));
        }
        dynamic_eq_ids.push_back(eq_id);
    }

    // Verify exact 1:1 physical body coverage, parent-child topology, relative rest poses, and pad hosts.
    std::vector<std::uint8_t> covered_body(static_cast<std::size_t>(std::max<mjtSize>(0, model->nbody)), 0);
    if (!covered_body.empty()) {
        covered_body[0] = 1; // world body
    }
    std::unordered_map<std::string, int> body_id_by_runtime_name;
    struct VerifiedBodyTopologyCheck {
        std::string robot_name;
        const PhysicsBundlePhysicalLinkContract* link{nullptr};
        int body_id{-1};
    };
    std::vector<VerifiedBodyTopologyCheck> topology_checks;
    std::vector<std::tuple<std::string, std::string, std::string, int>> verified_bodies;

    for (const PhysicsBundleRobotContract& robot : contract.robots) {
        if (!robot.physical_links.empty()) {
            for (const PhysicsBundlePhysicalLinkContract& link : robot.physical_links) {
                const int body_id = mj_name2id(model.get(), mjOBJ_BODY, link.runtime_body_name.c_str());
                if (body_id <= 0 || body_id >= model->nbody) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Compiled MuJoCo model is missing physical body '{}' for '{}::{}'.",
                                            link.runtime_body_name, robot.name, link.link_name));
                }
                if (covered_body[static_cast<std::size_t>(body_id)] != 0) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Duplicate physical body mapping '{}' (id={}) for '{}::{}'.",
                                            link.runtime_body_name, body_id, robot.name, link.link_name));
                }
                covered_body[static_cast<std::size_t>(body_id)] = 1;
                body_id_by_runtime_name.emplace(link.runtime_body_name, body_id);
                topology_checks.push_back({robot.name, &link, body_id});
                verified_bodies.emplace_back(robot.name, link.link_name, link.runtime_body_name, body_id);
            }
        } else {
            for (const std::string& link_name : robot.physical_link_names) {
                const std::string runtime_body = robot.runtime_prefix + link_name;
                const int body_id = mj_name2id(model.get(), mjOBJ_BODY, runtime_body.c_str());
                if (body_id <= 0 || body_id >= model->nbody) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Compiled MuJoCo model is missing physical body '{}' for '{}::{}'.",
                                            runtime_body, robot.name, link_name));
                }
                if (covered_body[static_cast<std::size_t>(body_id)] != 0) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Duplicate physical body mapping '{}' (id={}) for '{}::{}'.",
                                            runtime_body, body_id, robot.name, link_name));
                }
                covered_body[static_cast<std::size_t>(body_id)] = 1;
                body_id_by_runtime_name.emplace(runtime_body, body_id);
                verified_bodies.emplace_back(robot.name, link_name, runtime_body, body_id);
            }
        }
        for (const std::string& host_link : robot.attachment_pad_host_links) {
            const std::string runtime_body = robot.runtime_prefix + host_link;
            const int body_id = mj_name2id(model.get(), mjOBJ_BODY, runtime_body.c_str());
            if (body_id <= 0 || body_id >= model->nbody) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Compiled MuJoCo model is missing attachment pad host body '{}' for '{}::{}'.",
                                        runtime_body, robot.name, host_link));
            }
        }
    }

    for (int bid = 1; bid < model->nbody; ++bid) {
        if (covered_body[static_cast<std::size_t>(bid)] == 0) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model contains extra body '{}' (id={}) absent from descriptor.",
                                    MuJoCoBodyNameOrFallback(model.get(), bid), bid));
        }
    }

    for (const VerifiedBodyTopologyCheck& tc : topology_checks) {
        const PhysicsBundlePhysicalLinkContract& link = *tc.link;
        int expected_parent_body_id = 0; // world
        if (!link.expected_parent_runtime_body_name.empty()) {
            const auto pit = body_id_by_runtime_name.find(link.expected_parent_runtime_body_name);
            if (pit == body_id_by_runtime_name.end() || pit->second <= 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Physical body '{}' for '{}::{}' expects unknown parent body '{}'.",
                                        link.runtime_body_name, tc.robot_name, link.link_name,
                                        link.expected_parent_runtime_body_name));
            }
            expected_parent_body_id = pit->second;
        }
        const int actual_parent_body_id = model->body_parentid[tc.body_id];
        if (actual_parent_body_id != expected_parent_body_id) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Body '{}' ('{}::{}') parent mismatch: model parent is '{}' (id={}), "
                                    "descriptor expects '{}' (id={}).",
                                    link.runtime_body_name, tc.robot_name, link.link_name,
                                    MuJoCoBodyNameOrFallback(model.get(), actual_parent_body_id),
                                    actual_parent_body_id,
                                    MuJoCoBodyNameOrFallback(model.get(), expected_parent_body_id),
                                    expected_parent_body_id));
        }
        for (int k = 0; k < 3; ++k) {
            const double expected_p = link.expected_local_pos_m[static_cast<std::size_t>(k)];
            if (!FiniteNear(model->body_pos[3 * tc.body_id + k], expected_p,
                            ScaledTolerance(num_tol, expected_p))) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Body '{}' ('{}::{}') local pos[{}] ({:.17g}) disagrees with "
                                        "descriptor relative pose ({:.17g}).",
                                        link.runtime_body_name, tc.robot_name, link.link_name, k,
                                        model->body_pos[3 * tc.body_id + k], expected_p));
            }
        }
        const double* actual_q = model->body_quat + 4 * tc.body_id;
        bool pos_sign_match = true;
        bool neg_sign_match = true;
        for (int k = 0; k < 4; ++k) {
            const double eq = link.expected_local_quat_wxyz[static_cast<std::size_t>(k)];
            if (!FiniteNear(actual_q[k], eq, num_tol)) {
                pos_sign_match = false;
            }
            if (!FiniteNear(actual_q[k], -eq, num_tol)) {
                neg_sign_match = false;
            }
        }
        if (!pos_sign_match && !neg_sign_match) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Body '{}' ('{}::{}') local quat ({:.17g}, {:.17g}, {:.17g}, {:.17g}) "
                                    "disagrees with descriptor relative pose ({:.17g}, {:.17g}, {:.17g}, {:.17g}).",
                                    link.runtime_body_name, tc.robot_name, link.link_name,
                                    actual_q[0], actual_q[1], actual_q[2], actual_q[3],
                                    link.expected_local_quat_wxyz[0], link.expected_local_quat_wxyz[1],
                                    link.expected_local_quat_wxyz[2], link.expected_local_quat_wxyz[3]));
        }
    }

    // Verify exact 1:1 coverage of all joints, qpos coordinates, and qvel DOFs.
    std::vector<std::uint8_t> covered_jnt(static_cast<std::size_t>(std::max<mjtSize>(0, model->njnt)), 0);
    std::vector<std::uint8_t> covered_qpos(static_cast<std::size_t>(std::max<mjtSize>(0, model->nq)), 0);
    std::vector<std::uint8_t> covered_qvel(static_cast<std::size_t>(std::max<mjtSize>(0, model->nv)), 0);

    struct ResolvedFloatingBase {
        int qadr{-1};
        int dadr{-1};
        const PhysicsBundleFloatingBaseContract* spec{nullptr};
        Eigen::Quaterniond canonical_quat{1.0, 0.0, 0.0, 0.0};
    };
    struct ResolvedScalarJoint {
        int qadr{-1};
        int dadr{-1};
        const PhysicsBundleJointContract* spec{nullptr};
    };
    std::vector<ResolvedFloatingBase> resolved_fbs;
    resolved_fbs.reserve(contract.floating_bases.size());
    std::vector<ResolvedScalarJoint> resolved_joints;
    resolved_joints.reserve(contract.joints.size());

    for (const PhysicsBundleFloatingBaseContract& fb : contract.floating_bases) {
        const int jid = mj_name2id(model.get(), mjOBJ_JOINT, fb.runtime_joint_name.c_str());
        if (jid < 0 || jid >= model->njnt) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model is missing floating-base joint '{}' for '{}::{}'.",
                                    fb.runtime_joint_name, fb.robot_name, fb.joint_name));
        }
        if (model->jnt_type[jid] != mjJNT_FREE) {
            return fail("model_descriptor_mismatch",
                        fmt::format("MuJoCo joint '{}' has type {}, expected mjJNT_FREE.",
                                    fb.runtime_joint_name, model->jnt_type[jid]));
        }
        if (!fb.expected_body_name.empty()) {
            const auto bit = body_id_by_runtime_name.find(fb.expected_body_name);
            if (bit == body_id_by_runtime_name.end() || bit->second <= 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Floating-base joint '{}' expects unknown host body '{}'.",
                                        fb.runtime_joint_name, fb.expected_body_name));
            }
            const int actual_body_id = model->jnt_bodyid[jid];
            if (actual_body_id != bit->second) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Floating-base joint '{}' belongs to body '{}' (id={}), "
                                        "descriptor expects '{}' (id={}).",
                                        fb.runtime_joint_name,
                                        MuJoCoBodyNameOrFallback(model.get(), actual_body_id), actual_body_id,
                                        fb.expected_body_name, bit->second));
            }
            if (model->body_parentid[actual_body_id] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Floating-base host body '{}' must be a direct child of world, "
                                        "actual parent is '{}' (id={}).",
                                        fb.expected_body_name,
                                        MuJoCoBodyNameOrFallback(model.get(), model->body_parentid[actual_body_id]),
                                        model->body_parentid[actual_body_id]));
            }
        }
        if (covered_jnt[static_cast<std::size_t>(jid)] != 0) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Duplicate floating-base joint mapping '{}'.", fb.runtime_joint_name));
        }
        const int qadr = model->jnt_qposadr[jid];
        const int dadr = model->jnt_dofadr[jid];
        if (qadr < 0 || qadr + 6 >= model->nq || dadr < 0 || dadr + 5 >= model->nv) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Floating-base joint '{}' has out-of-range qpos/dof addresses ({}, {}).",
                                    fb.runtime_joint_name, qadr, dadr));
        }
        covered_jnt[static_cast<std::size_t>(jid)] = 1;
        for (int k = 0; k < 7; ++k) {
            if (covered_qpos[static_cast<std::size_t>(qadr + k)] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Overlapping qpos address {} on floating-base joint '{}'.",
                                        qadr + k, fb.runtime_joint_name));
            }
            covered_qpos[static_cast<std::size_t>(qadr + k)] = 1;
        }
        for (int k = 0; k < 6; ++k) {
            if (covered_qvel[static_cast<std::size_t>(dadr + k)] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Overlapping qvel address {} on floating-base joint '{}'.",
                                        dadr + k, fb.runtime_joint_name));
            }
            covered_qvel[static_cast<std::size_t>(dadr + k)] = 1;
        }

        for (int k = 0; k < 3; ++k) {
            if (!std::isfinite(fb.position_m[static_cast<std::size_t>(k)]) ||
                !std::isfinite(fb.linear_velocity_world_mps[static_cast<std::size_t>(k)]) ||
                !std::isfinite(fb.angular_velocity_world_radps[static_cast<std::size_t>(k)])) {
                return fail("initial_state_mismatch",
                            fmt::format("Floating-base '{}' has non-finite initial position or velocity.",
                                        fb.runtime_joint_name));
            }
        }
        Eigen::Quaterniond q(fb.quaternion_wxyz[0], fb.quaternion_wxyz[1],
                             fb.quaternion_wxyz[2], fb.quaternion_wxyz[3]);
        const double qnorm = q.norm();
        if (!q.coeffs().allFinite() || !std::isfinite(qnorm) ||
            std::abs(qnorm - 1.0) > kQuaternionNormTolerance) {
            return fail("initial_state_mismatch",
                        fmt::format("Floating-base '{}' has non-unit initial quaternion (norm={:.17g}).",
                                    fb.runtime_joint_name, qnorm));
        }
        q.normalize();
        if (q.w() < 0.0 ||
            (q.w() == 0.0 && (q.x() < 0.0 || (q.x() == 0.0 && (q.y() < 0.0 || (q.y() == 0.0 && q.z() < 0.0)))))) {
            q.coeffs() = -q.coeffs();
        }
        resolved_fbs.push_back({qadr, dadr, &fb, q});
    }

    for (const PhysicsBundleJointContract& jc : contract.joints) {
        const int jid = mj_name2id(model.get(), mjOBJ_JOINT, jc.runtime_joint_name.c_str());
        if (jid < 0 || jid >= model->njnt) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model is missing scalar joint '{}' for '{}::{}'.",
                                    jc.runtime_joint_name, jc.robot_name, jc.joint_name));
        }
        const int expected_mj_type =
                (jc.joint_type == "prismatic")
                        ? mjJNT_SLIDE
                        : ((jc.joint_type == "revolute" || jc.joint_type == "continuous")
                                   ? mjJNT_HINGE
                                   : -1);
        if (expected_mj_type < 0 || model->jnt_type[jid] != expected_mj_type) {
            return fail("model_descriptor_mismatch",
                        fmt::format("MuJoCo joint '{}' type mismatch: model={}, descriptor='{}'.",
                                    jc.runtime_joint_name, model->jnt_type[jid], jc.joint_type));
        }
        if (!jc.expected_child_body_name.empty()) {
            const auto bit = body_id_by_runtime_name.find(jc.expected_child_body_name);
            if (bit == body_id_by_runtime_name.end() || bit->second <= 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Scalar joint '{}' expects unknown child body '{}'.",
                                        jc.runtime_joint_name, jc.expected_child_body_name));
            }
            const int actual_body_id = model->jnt_bodyid[jid];
            if (actual_body_id != bit->second) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Scalar joint '{}' belongs to body '{}' (id={}), "
                                        "descriptor expects child link body '{}' (id={}).",
                                        jc.runtime_joint_name,
                                        MuJoCoBodyNameOrFallback(model.get(), actual_body_id), actual_body_id,
                                        jc.expected_child_body_name, bit->second));
            }
        }
        if (covered_jnt[static_cast<std::size_t>(jid)] != 0) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Duplicate scalar joint mapping '{}'.", jc.runtime_joint_name));
        }
        const int qadr = model->jnt_qposadr[jid];
        const int dadr = model->jnt_dofadr[jid];
        if (qadr < 0 || qadr >= model->nq || dadr < 0 || dadr >= model->nv) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Scalar joint '{}' has out-of-range qpos/dof addresses ({}, {}).",
                                    jc.runtime_joint_name, qadr, dadr));
        }
        if (covered_qpos[static_cast<std::size_t>(qadr)] != 0 ||
            covered_qvel[static_cast<std::size_t>(dadr)] != 0) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Overlapping qpos/qvel address on scalar joint '{}'.", jc.runtime_joint_name));
        }
        covered_jnt[static_cast<std::size_t>(jid)] = 1;
        covered_qpos[static_cast<std::size_t>(qadr)] = 1;
        covered_qvel[static_cast<std::size_t>(dadr)] = 1;

        if (!std::isfinite(jc.reference_position) || !std::isfinite(jc.initial_position) ||
            !std::isfinite(jc.initial_velocity)) {
            return fail("initial_state_mismatch",
                        fmt::format("Scalar joint '{}' contains non-finite reference/initial state.",
                                    jc.runtime_joint_name));
        }
        // Invariant: model->qpos0 must preserve reference_position and never be mutated to initial_position.
        if (!FiniteNear(model->qpos0[qadr], jc.reference_position, ScaledTolerance(num_tol, jc.reference_position))) {
            return fail("model_descriptor_mismatch",
                        fmt::format("MuJoCo joint '{}' qpos0 ({:.17g}) disagrees with descriptor reference_position ({:.17g}).",
                                    jc.runtime_joint_name, model->qpos0[qadr], jc.reference_position));
        }

        // Verify transformed joint axis and anchor position in child body local frame.
        {
            const Eigen::Vector3d expected_axis(
                    jc.expected_axis_in_child_frame[0],
                    jc.expected_axis_in_child_frame[1],
                    jc.expected_axis_in_child_frame[2]);
            const double expected_norm = expected_axis.norm();
            if (!expected_axis.allFinite() || !std::isfinite(expected_norm) ||
                std::abs(expected_norm - 1.0) > 1.0e-3) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Descriptor joint '{}' expected child-frame axis is non-unit or non-finite.",
                                        jc.runtime_joint_name));
            }
            for (int k = 0; k < 3; ++k) {
                if (!FiniteNear(model->jnt_axis[3 * jid + k], jc.expected_axis_in_child_frame[static_cast<std::size_t>(k)], num_tol)) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("MuJoCo joint '{}' axis ({:.17g}, {:.17g}, {:.17g}) disagrees with "
                                            "descriptor child-frame axis ({:.17g}, {:.17g}, {:.17g}).",
                                            jc.runtime_joint_name,
                                            model->jnt_axis[3 * jid + 0], model->jnt_axis[3 * jid + 1], model->jnt_axis[3 * jid + 2],
                                            jc.expected_axis_in_child_frame[0], jc.expected_axis_in_child_frame[1],
                                            jc.expected_axis_in_child_frame[2]));
                }
            }
            for (int k = 0; k < 3; ++k) {
                const double expected_p = jc.expected_pos_in_child_frame[static_cast<std::size_t>(k)];
                if (!FiniteNear(model->jnt_pos[3 * jid + k], expected_p, ScaledTolerance(num_tol, expected_p))) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("MuJoCo joint '{}' anchor pos[{}] ({:.17g}) disagrees with descriptor ({:.17g}).",
                                            jc.runtime_joint_name, k, model->jnt_pos[3 * jid + k], expected_p));
                }
            }
        }

        if (jc.joint_type == "continuous") {
            if (model->jnt_limited[jid] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Continuous joint '{}' is unexpectedly limited in compiled MuJoCo model.",
                                        jc.runtime_joint_name));
            }
        } else if (jc.has_range_limits) {
            if (model->jnt_limited[jid] == 0 ||
                !FiniteNear(model->jnt_range[2 * jid + 0], jc.lower_limit, ScaledTolerance(num_tol, jc.lower_limit)) ||
                !FiniteNear(model->jnt_range[2 * jid + 1], jc.upper_limit, ScaledTolerance(num_tol, jc.upper_limit))) {
                return fail("model_descriptor_mismatch",
                            fmt::format("MuJoCo joint '{}' range limits mismatch descriptor [{:.17g}, {:.17g}].",
                                        jc.runtime_joint_name, jc.lower_limit, jc.upper_limit));
            }
        } else if (model->jnt_limited[jid] != 0) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Unbounded joint '{}' is unexpectedly limited in compiled MuJoCo model.",
                                    jc.runtime_joint_name));
        }

        if (jc.has_force_range) {
            if (model->jnt_actfrclimited[jid] == 0 ||
                !FiniteNear(model->jnt_actfrcrange[2 * jid + 0], jc.force_lower_limit,
                            ScaledTolerance(num_tol, jc.force_lower_limit)) ||
                !FiniteNear(model->jnt_actfrcrange[2 * jid + 1], jc.force_upper_limit,
                            ScaledTolerance(num_tol, jc.force_upper_limit))) {
                return fail("model_descriptor_mismatch",
                            fmt::format("MuJoCo joint '{}' actuatorfrcrange mismatches descriptor [{:.17g}, {:.17g}].",
                                        jc.runtime_joint_name, jc.force_lower_limit, jc.force_upper_limit));
            }
        } else if (jc.effort_limit > 0.0) {
            if (model->jnt_actfrclimited[jid] == 0 ||
                !FiniteNear(model->jnt_actfrcrange[2 * jid + 0], -jc.effort_limit,
                            ScaledTolerance(num_tol, jc.effort_limit)) ||
                !FiniteNear(model->jnt_actfrcrange[2 * jid + 1], jc.effort_limit,
                            ScaledTolerance(num_tol, jc.effort_limit))) {
                return fail("model_descriptor_mismatch",
                            fmt::format("MuJoCo joint '{}' effort-derived actuatorfrcrange mismatches descriptor.",
                                        jc.runtime_joint_name));
            }
        } else if (model->jnt_actfrclimited[jid] != 0) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Unbounded joint '{}' unexpectedly has actuatorfrclimited enabled.",
                                    jc.runtime_joint_name));
        }

        if (!FiniteNear(model->dof_damping[dadr], jc.damping, ScaledTolerance(num_tol, jc.damping)) ||
            !FiniteNear(model->dof_armature[dadr], jc.armature, ScaledTolerance(num_tol, jc.armature)) ||
            !FiniteNear(model->dof_frictionloss[dadr], jc.friction_loss, ScaledTolerance(num_tol, jc.friction_loss))) {
            return fail("model_descriptor_mismatch",
                        fmt::format("MuJoCo joint '{}' dynamics (damping={:.17g}, armature={:.17g}, "
                                    "frictionloss={:.17g}) disagree with descriptor ({:.17g}, {:.17g}, {:.17g}).",
                                    jc.runtime_joint_name,
                                    model->dof_damping[dadr], model->dof_armature[dadr], model->dof_frictionloss[dadr],
                                    jc.damping, jc.armature, jc.friction_loss));
        }

        resolved_joints.push_back({qadr, dadr, &jc});
    }

    for (int jid = 0; jid < model->njnt; ++jid) {
        if (covered_jnt[static_cast<std::size_t>(jid)] == 0) {
            const char* name = mj_id2name(model.get(), mjOBJ_JOINT, jid);
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model contains extra joint '{}' (id={}) absent from descriptor initial_state.",
                                    name ? name : "<unnamed>", jid));
        }
    }
    for (int k = 0; k < model->nq; ++k) {
        if (covered_qpos[static_cast<std::size_t>(k)] == 0) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model has unaccounted qpos index {}.", k));
        }
    }
    for (int k = 0; k < model->nv; ++k) {
        if (covered_qvel[static_cast<std::size_t>(k)] == 0) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model has unaccounted qvel index {}.", k));
        }
    }

    // Verify exact 1:1 actuator control_index, name, target joint, and limit correspondence.
    if (contract.actuators.size() != static_cast<std::size_t>(model->nu)) {
        return fail("model_descriptor_mismatch",
                    fmt::format("Actuator count mismatch: model nu={}, descriptor actuators={}.",
                                model->nu, contract.actuators.size()));
    }
    std::vector<std::uint8_t> covered_ctrl(static_cast<std::size_t>(std::max<mjtSize>(0, model->nu)), 0);
    for (const PhysicsBundleActuatorContract& act : contract.actuators) {
        if (act.control_index < 0 || act.control_index >= model->nu) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Actuator '{}' control_index {} is out of range [0, {}).",
                                    act.actuator_name, act.control_index, model->nu));
        }
        const int idx = act.control_index;
        if (covered_ctrl[static_cast<std::size_t>(idx)] != 0) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Duplicate actuator control_index {} for '{}'.", idx, act.actuator_name));
        }
        covered_ctrl[static_cast<std::size_t>(idx)] = 1;

        const char* mj_act_name = mj_id2name(model.get(), mjOBJ_ACTUATOR, idx);
        const std::string actual_act_name = mj_act_name != nullptr ? mj_act_name : std::string{};
        if (actual_act_name != act.actuator_name) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Actuator[{}] name mismatch: model='{}', descriptor='{}'.",
                                    idx, actual_act_name, act.actuator_name));
        }
        if (model->actuator_trntype[idx] != mjTRN_JOINT &&
            model->actuator_trntype[idx] != mjTRN_JOINTINPARENT) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Actuator '{}' does not use joint transmission (trntype={}).",
                                    act.actuator_name, model->actuator_trntype[idx]));
        }
        const int target_jid = model->actuator_trnid[2 * idx];
        const char* mj_jname = (target_jid >= 0 && target_jid < model->njnt)
                                       ? mj_id2name(model.get(), mjOBJ_JOINT, target_jid)
                                       : nullptr;
        const std::string actual_jname = mj_jname != nullptr ? mj_jname : std::string{};
        if (actual_jname != act.runtime_joint_name) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Actuator '{}' targets joint '{}', expected '{}'.",
                                    act.actuator_name, actual_jname, act.runtime_joint_name));
        }

        // Verify actuator dynamics/gain/bias types, gainprm, biasprm, and gear semantics.
        if (model->actuator_dyntype[idx] != mjDYN_NONE) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Actuator '{}' has unexpected dyntype {} (expected mjDYN_NONE).",
                                    act.actuator_name, model->actuator_dyntype[idx]));
        }
        if (model->actuator_gaintype[idx] != mjGAIN_FIXED) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Actuator '{}' has unexpected gaintype {} (expected mjGAIN_FIXED).",
                                    act.actuator_name, model->actuator_gaintype[idx]));
        }
        const int expected_biastype =
                (act.kind == PhysicsBundleActuatorKind::Motor) ? mjBIAS_NONE : mjBIAS_AFFINE;
        if (model->actuator_biastype[idx] != expected_biastype) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Actuator '{}' biastype ({}) disagrees with descriptor actuator kind (expected {}).",
                                    act.actuator_name, model->actuator_biastype[idx], expected_biastype));
        }

        const mjtNum* gainprm = model->actuator_gainprm + static_cast<std::size_t>(idx) * static_cast<std::size_t>(mjNGAIN);
        const mjtNum* biasprm = model->actuator_biasprm + static_cast<std::size_t>(idx) * static_cast<std::size_t>(mjNBIAS);
        if (!FiniteNear(gainprm[0], act.expected_gain0, ScaledTolerance(num_tol, act.expected_gain0)) ||
            !FiniteNear(gainprm[1], 0.0, num_tol) ||
            !FiniteNear(gainprm[2], 0.0, num_tol)) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Actuator '{}' gainprm[0..2] ({:.17g}, {:.17g}, {:.17g}) disagrees with "
                                    "descriptor expected gain0 ({:.17g}).",
                                    act.actuator_name, gainprm[0], gainprm[1], gainprm[2], act.expected_gain0));
        }
        for (int k = 0; k < 3; ++k) {
            const double expected_b = act.expected_biasprm[static_cast<std::size_t>(k)];
            if (!FiniteNear(biasprm[k], expected_b, ScaledTolerance(num_tol, expected_b))) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Actuator '{}' biasprm[{}] ({:.17g}) disagrees with descriptor ({:.17g}).",
                                        act.actuator_name, k, biasprm[k], expected_b));
            }
        }
        for (int k = 0; k < 6; ++k) {
            const double expected_gear = act.gear[static_cast<std::size_t>(k)];
            if (!FiniteNear(model->actuator_gear[6 * idx + k], expected_gear, ScaledTolerance(num_tol, expected_gear))) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Actuator '{}' gear[{}] ({:.17g}) disagrees with descriptor ({:.17g}).",
                                        act.actuator_name, k, model->actuator_gear[6 * idx + k], expected_gear));
            }
        }

        const bool is_affine = (act.kind == PhysicsBundleActuatorKind::Affine);
        const bool is_position = (act.kind == PhysicsBundleActuatorKind::Position);
        if (is_affine) {
            if (model->actuator_forcelimited[idx] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Affine actuator '{}' unexpectedly has actuator force limits enabled.",
                                        act.actuator_name));
            }
            if (act.has_control_range) {
                if (model->actuator_ctrllimited[idx] == 0 ||
                    !FiniteNear(model->actuator_ctrlrange[2 * idx + 0], act.control_lower_limit,
                                ScaledTolerance(num_tol, act.control_lower_limit)) ||
                    !FiniteNear(model->actuator_ctrlrange[2 * idx + 1], act.control_upper_limit,
                                ScaledTolerance(num_tol, act.control_upper_limit))) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Affine actuator '{}' ctrlrange disagrees with descriptor.",
                                            act.actuator_name));
                }
            } else if (act.affine_inherit_range <= 0.0 && model->actuator_ctrllimited[idx] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Unbounded affine actuator '{}' unexpectedly has ctrllimited enabled.",
                                        act.actuator_name));
            }
        } else {
            if (act.has_control_range) {
                if (model->actuator_ctrllimited[idx] == 0 ||
                    !FiniteNear(model->actuator_ctrlrange[2 * idx + 0], act.control_lower_limit,
                                ScaledTolerance(num_tol, act.control_lower_limit)) ||
                    !FiniteNear(model->actuator_ctrlrange[2 * idx + 1], act.control_upper_limit,
                                ScaledTolerance(num_tol, act.control_upper_limit))) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Actuator '{}' ctrlrange disagrees with descriptor [{:.17g}, {:.17g}].",
                                            act.actuator_name, act.control_lower_limit, act.control_upper_limit));
                }
            } else if (!is_position && act.effort_limit > 0.0) {
                if (model->actuator_ctrllimited[idx] == 0 ||
                    !FiniteNear(model->actuator_ctrlrange[2 * idx + 0], -act.effort_limit,
                                ScaledTolerance(num_tol, act.effort_limit)) ||
                    !FiniteNear(model->actuator_ctrlrange[2 * idx + 1], act.effort_limit,
                                ScaledTolerance(num_tol, act.effort_limit))) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Actuator '{}' effort-derived ctrlrange disagrees with descriptor.",
                                            act.actuator_name));
                }
            } else if (model->actuator_ctrllimited[idx] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Unbounded actuator '{}' unexpectedly has ctrllimited enabled.",
                                        act.actuator_name));
            }

            if (act.has_force_range) {
                if (model->actuator_forcelimited[idx] == 0 ||
                    !FiniteNear(model->actuator_forcerange[2 * idx + 0], act.force_lower_limit,
                                ScaledTolerance(num_tol, act.force_lower_limit)) ||
                    !FiniteNear(model->actuator_forcerange[2 * idx + 1], act.force_upper_limit,
                                ScaledTolerance(num_tol, act.force_upper_limit))) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Actuator '{}' forcerange disagrees with descriptor [{:.17g}, {:.17g}].",
                                            act.actuator_name, act.force_lower_limit, act.force_upper_limit));
                }
            } else if (act.effort_limit > 0.0) {
                if (model->actuator_forcelimited[idx] == 0 ||
                    !FiniteNear(model->actuator_forcerange[2 * idx + 0], -act.effort_limit,
                                ScaledTolerance(num_tol, act.effort_limit)) ||
                    !FiniteNear(model->actuator_forcerange[2 * idx + 1], act.effort_limit,
                                ScaledTolerance(num_tol, act.effort_limit))) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Actuator '{}' effort-derived forcerange disagrees with descriptor.",
                                            act.actuator_name));
                }
            } else if (model->actuator_forcelimited[idx] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Unbounded actuator '{}' unexpectedly has forcelimited enabled.",
                                        act.actuator_name));
            }
        }
        if (!std::isfinite(act.initial_ctrl)) {
            return fail("initial_state_mismatch",
                        fmt::format("Actuator '{}' has non-finite initial_ctrl.", act.actuator_name));
        }
    }

    // 2e. Verify exact 1:1 MJCF sensor coverage, types, dims, intervals, noise==0, cutoff,
    //     delay/history==0, and bound host body / site identity and relative pose.
    {
        if (contract.sensors.size() != static_cast<std::size_t>(model->nsensor)) {
            return fail("model_descriptor_mismatch",
                        fmt::format("Compiled MuJoCo model sensor count ({}) disagrees with descriptor sensor "
                                    "component contract count ({}).",
                                    model->nsensor, contract.sensors.size()));
        }
        std::vector<std::uint8_t> covered_sensor(
                static_cast<std::size_t>(std::max<mjtSize>(0, model->nsensor)), 0);
        auto map_sensor_kind = [](PhysicsBundleSensorKind kind) -> int {
            switch (kind) {
                case PhysicsBundleSensorKind::ImuOrientation: return mjSENS_FRAMEQUAT;
                case PhysicsBundleSensorKind::ImuAngularVelocity: return mjSENS_GYRO;
                case PhysicsBundleSensorKind::ImuLinearVelocity: return mjSENS_VELOCIMETER;
                case PhysicsBundleSensorKind::ImuLinearAcceleration: return mjSENS_ACCELEROMETER;
                case PhysicsBundleSensorKind::AngularMomentum: return mjSENS_SUBTREEANGMOM;
                case PhysicsBundleSensorKind::ContactTouch: return mjSENS_TOUCH;
            }
            return -1;
        };

        for (const PhysicsBundleSensorContract& sc : contract.sensors) {
            const int sid = mj_name2id(model.get(), mjOBJ_SENSOR, sc.runtime_sensor_name.c_str());
            if (sid < 0 || sid >= model->nsensor) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Compiled MuJoCo model is missing sensor '{}' for '{}::{}::{}'.",
                                        sc.runtime_sensor_name, sc.robot_name, sc.link_name, sc.sensor_name));
            }
            if (covered_sensor[static_cast<std::size_t>(sid)] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Duplicate MJCF sensor mapping '{}'.", sc.runtime_sensor_name));
            }
            covered_sensor[static_cast<std::size_t>(sid)] = 1;

            const int expected_mj_type = map_sensor_kind(sc.kind);
            if (expected_mj_type < 0 || model->sensor_type[sid] != expected_mj_type) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Sensor '{}' type mismatch: model={}, expected={}.",
                                        sc.runtime_sensor_name, model->sensor_type[sid], expected_mj_type));
            }
            if (model->sensor_dim[sid] != static_cast<int>(sc.expected_dim) ||
                model->sensor_adr[sid] < 0 ||
                model->sensor_adr[sid] + model->sensor_dim[sid] > model->nsensordata) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Sensor '{}' dim/adr mismatch: model dim={} adr={}, expected dim={}.",
                                        sc.runtime_sensor_name, model->sensor_dim[sid], model->sensor_adr[sid],
                                        sc.expected_dim));
            }
            if (model->sensor_reftype[sid] != mjOBJ_UNKNOWN || model->sensor_refid[sid] != -1) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Sensor '{}' unexpectedly specifies a non-global reference frame "
                                        "(reftype={}, refid={}).",
                                        sc.runtime_sensor_name, model->sensor_reftype[sid],
                                        model->sensor_refid[sid]));
            }
            if (!FiniteNear(model->sensor_noise[sid], 0.0, num_tol)) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Sensor '{}' must have MJCF sensor_noise == 0 (found {:.17g}); "
                                        "deterministic noise is applied by Gobot.",
                                        sc.runtime_sensor_name, model->sensor_noise[sid]));
            }
            if (!FiniteNear(model->sensor_delay[sid], 0.0, num_tol) ||
                model->sensor_history[2 * sid + 0] != 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Sensor '{}' unexpectedly specifies non-zero MJCF delay ({:.17g}) "
                                        "or history nsample ({}).",
                                        sc.runtime_sensor_name, model->sensor_delay[sid],
                                        model->sensor_history[2 * sid + 0]));
            }
            const double expected_period = std::max(0.0, sc.expected_interval_period_s);
            if (!FiniteNear(model->sensor_interval[2 * sid + 0], expected_period,
                            ScaledTolerance(num_tol, expected_period)) ||
                !FiniteNear(model->sensor_interval[2 * sid + 1], 0.0, num_tol)) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Sensor '{}' interval ({:.17g}, {:.17g}) disagrees with descriptor "
                                        "sensor_period_s ({:.17g}).",
                                        sc.runtime_sensor_name,
                                        model->sensor_interval[2 * sid + 0],
                                        model->sensor_interval[2 * sid + 1],
                                        expected_period));
            }
            if (sc.has_expected_cutoff) {
                if (!FiniteNear(model->sensor_cutoff[sid], sc.expected_cutoff,
                                ScaledTolerance(num_tol, sc.expected_cutoff))) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Sensor '{}' cutoff ({:.17g}) disagrees with descriptor ({:.17g}).",
                                            sc.runtime_sensor_name, model->sensor_cutoff[sid],
                                            sc.expected_cutoff));
                }
            }

            const auto host_bit = body_id_by_runtime_name.find(sc.expected_host_body_name);
            if (host_bit == body_id_by_runtime_name.end() || host_bit->second <= 0) {
                return fail("model_descriptor_mismatch",
                            fmt::format("Sensor '{}' expects unknown host body '{}'.",
                                        sc.runtime_sensor_name, sc.expected_host_body_name));
            }
            const int expected_host_body_id = host_bit->second;

            if (sc.binding_target == PhysicsBundleSensorBindingTarget::Body) {
                if (model->sensor_objtype[sid] != mjOBJ_BODY ||
                    model->sensor_objid[sid] != expected_host_body_id) {
                    const char* actual_obj_name =
                            (model->sensor_objtype[sid] == mjOBJ_BODY)
                                    ? MuJoCoBodyNameOrFallback(model.get(), model->sensor_objid[sid])
                                    : "<non-body>";
                    return fail("model_descriptor_mismatch",
                                fmt::format("Body sensor '{}' binds objtype={} objid={} ('{}'), "
                                            "descriptor expects host body '{}' (id={}).",
                                            sc.runtime_sensor_name, model->sensor_objtype[sid],
                                            model->sensor_objid[sid], actual_obj_name,
                                            sc.expected_host_body_name, expected_host_body_id));
                }
            } else {
                const int expected_site_id =
                        mj_name2id(model.get(), mjOBJ_SITE, sc.expected_site_name.c_str());
                if (expected_site_id < 0 || expected_site_id >= model->nsite) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Site sensor '{}' is missing expected MJCF site '{}'.",
                                            sc.runtime_sensor_name, sc.expected_site_name));
                }
                if (model->sensor_objtype[sid] != mjOBJ_SITE ||
                    model->sensor_objid[sid] != expected_site_id) {
                    const char* actual_site_name =
                            (model->sensor_objtype[sid] == mjOBJ_SITE &&
                             model->sensor_objid[sid] >= 0 && model->sensor_objid[sid] < model->nsite)
                                    ? mj_id2name(model.get(), mjOBJ_SITE, model->sensor_objid[sid])
                                    : nullptr;
                    return fail("model_descriptor_mismatch",
                                fmt::format("Site sensor '{}' binds objtype={} objid={} ('{}'), "
                                            "descriptor expects site '{}' (id={}).",
                                            sc.runtime_sensor_name, model->sensor_objtype[sid],
                                            model->sensor_objid[sid],
                                            actual_site_name != nullptr ? actual_site_name : "<unnamed>",
                                            sc.expected_site_name, expected_site_id));
                }
                const int actual_site_body_id = model->site_bodyid[expected_site_id];
                if (actual_site_body_id != expected_host_body_id) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Sensor site '{}' belongs to body '{}' (id={}), "
                                            "descriptor expects host body '{}' (id={}).",
                                            sc.expected_site_name,
                                            MuJoCoBodyNameOrFallback(model.get(), actual_site_body_id),
                                            actual_site_body_id,
                                            sc.expected_host_body_name, expected_host_body_id));
                }
                for (int k = 0; k < 3; ++k) {
                    const double expected_p = sc.expected_site_pos_m[static_cast<std::size_t>(k)];
                    if (!FiniteNear(model->site_pos[3 * expected_site_id + k], expected_p,
                                    ScaledTolerance(num_tol, expected_p))) {
                        return fail("model_descriptor_mismatch",
                                    fmt::format("Sensor site '{}' pos[{}] ({:.17g}) disagrees with "
                                                "descriptor relative pose ({:.17g}).",
                                                sc.expected_site_name, k,
                                                model->site_pos[3 * expected_site_id + k], expected_p));
                    }
                }
                const double* actual_q = model->site_quat + 4 * expected_site_id;
                bool pos_sign_match = true;
                bool neg_sign_match = true;
                for (int k = 0; k < 4; ++k) {
                    const double eq = sc.expected_site_quat_wxyz[static_cast<std::size_t>(k)];
                    if (!FiniteNear(actual_q[k], eq, num_tol)) {
                        pos_sign_match = false;
                    }
                    if (!FiniteNear(actual_q[k], -eq, num_tol)) {
                        neg_sign_match = false;
                    }
                }
                if (!pos_sign_match && !neg_sign_match) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Sensor site '{}' quat ({:.17g}, {:.17g}, {:.17g}, {:.17g}) "
                                            "disagrees with descriptor relative pose ({:.17g}, {:.17g}, {:.17g}, {:.17g}).",
                                            sc.expected_site_name,
                                            actual_q[0], actual_q[1], actual_q[2], actual_q[3],
                                            sc.expected_site_quat_wxyz[0], sc.expected_site_quat_wxyz[1],
                                            sc.expected_site_quat_wxyz[2], sc.expected_site_quat_wxyz[3]));
                }
                if (model->site_type[expected_site_id] != mjGEOM_SPHERE) {
                    return fail("model_descriptor_mismatch",
                                fmt::format("Sensor site '{}' has type {}, expected mjGEOM_SPHERE.",
                                            sc.expected_site_name, model->site_type[expected_site_id]));
                }
                if (sc.has_expected_site_radius) {
                    if (!FiniteNear(model->site_size[3 * expected_site_id + 0],
                                    sc.expected_site_radius_m,
                                    ScaledTolerance(num_tol, sc.expected_site_radius_m))) {
                        return fail("model_descriptor_mismatch",
                                    fmt::format("Sensor site '{}' radius ({:.17g}) disagrees with descriptor ({:.17g}).",
                                                sc.expected_site_name,
                                                model->site_size[3 * expected_site_id + 0],
                                                sc.expected_site_radius_m));
                    }
                }
            }
        }

        for (int sid = 0; sid < model->nsensor; ++sid) {
            if (covered_sensor[static_cast<std::size_t>(sid)] == 0) {
                const char* extra_name = mj_id2name(model.get(), mjOBJ_SENSOR, sid);
                return fail("model_descriptor_mismatch",
                            fmt::format("Compiled MuJoCo model contains extra sensor '{}' (id={}) absent from descriptor.",
                                        extra_name != nullptr ? extra_name : "<unnamed>", sid));
            }
        }
    }

    // 3. Allocate mjData, preserve untouched qpos0, reset runtime state, and apply authoritative initial_state.
    std::unique_ptr<mjData, DataDeleter> data(mj_makeData(model.get()));
    if (!data) {
        return fail("model_load_failed", "MuJoCo failed to allocate mjData for verified bundle model.");
    }

    if (model->nq > 0 && model->qpos0 != nullptr) {
        report.qpos0.assign(model->qpos0, model->qpos0 + model->nq);
    }

    mj_resetData(model.get(), data.get());
    data->time = 0.0;
    for (int eq_id : dynamic_eq_ids) {
        data->eq_active[eq_id] = 0;
    }
    if (model->nbody > 0) {
        std::fill_n(data->xfrc_applied, static_cast<std::size_t>(6) * static_cast<std::size_t>(model->nbody), 0.0);
    }
    if (model->nv > 0) {
        std::fill_n(data->qfrc_applied, static_cast<std::size_t>(model->nv), 0.0);
    }
    if (model->nu > 0) {
        std::fill_n(data->ctrl, static_cast<std::size_t>(model->nu), 0.0);
    }
    if (model->na > 0) {
        std::fill_n(data->act, static_cast<std::size_t>(model->na), 0.0);
    }

    for (const ResolvedFloatingBase& fb : resolved_fbs) {
        const auto& s = *fb.spec;
        data->qpos[fb.qadr + 0] = s.position_m[0];
        data->qpos[fb.qadr + 1] = s.position_m[1];
        data->qpos[fb.qadr + 2] = s.position_m[2];
        data->qpos[fb.qadr + 3] = fb.canonical_quat.w();
        data->qpos[fb.qadr + 4] = fb.canonical_quat.x();
        data->qpos[fb.qadr + 5] = fb.canonical_quat.y();
        data->qpos[fb.qadr + 6] = fb.canonical_quat.z();
        data->qvel[fb.dadr + 0] = s.linear_velocity_world_mps[0];
        data->qvel[fb.dadr + 1] = s.linear_velocity_world_mps[1];
        data->qvel[fb.dadr + 2] = s.linear_velocity_world_mps[2];
        const Eigen::Vector3d ang_world(
                s.angular_velocity_world_radps[0],
                s.angular_velocity_world_radps[1],
                s.angular_velocity_world_radps[2]);
        const Eigen::Vector3d ang_body = fb.canonical_quat.conjugate() * ang_world;
        data->qvel[fb.dadr + 3] = ang_body.x();
        data->qvel[fb.dadr + 4] = ang_body.y();
        data->qvel[fb.dadr + 5] = ang_body.z();
    }
    for (const ResolvedScalarJoint& j : resolved_joints) {
        data->qpos[j.qadr] = j.spec->initial_position;
        data->qvel[j.dadr] = j.spec->initial_velocity;
    }
    for (const PhysicsBundleActuatorContract& act : contract.actuators) {
        data->ctrl[act.control_index] = act.initial_ctrl;
    }

    // 4. Defense-in-depth cross-check against MJCF <key name="initial_state"> when present.
    const int key_id = mj_name2id(model.get(), mjOBJ_KEY, "initial_state");
    if (key_id >= 0) {
        report.has_initial_state_keyframe = true;
        if (!std::isfinite(model->key_time[key_id]) || std::abs(model->key_time[key_id]) > key_tol) {
            return fail("initial_state_mismatch",
                        fmt::format("MJCF keyframe 'initial_state' time ({:.17g}) must be 0.0.",
                                    model->key_time[key_id]));
        }
        const mjtNum* kqpos = model->key_qpos + static_cast<std::size_t>(key_id) * static_cast<std::size_t>(model->nq);
        const mjtNum* kqvel = model->key_qvel + static_cast<std::size_t>(key_id) * static_cast<std::size_t>(model->nv);
        const mjtNum* kctrl = model->key_ctrl + static_cast<std::size_t>(key_id) * static_cast<std::size_t>(model->nu);
        double max_qpos_diff = 0.0;
        double max_qvel_diff = 0.0;
        double max_ctrl_diff = 0.0;
        for (int i = 0; i < model->nq; ++i) {
            if (!std::isfinite(kqpos[i])) {
                return fail("initial_state_mismatch",
                            fmt::format("MJCF keyframe 'initial_state' contains non-finite qpos[{}].", i));
            }
            max_qpos_diff = std::max(max_qpos_diff, std::abs(data->qpos[i] - kqpos[i]));
        }
        for (int i = 0; i < model->nv; ++i) {
            if (!std::isfinite(kqvel[i])) {
                return fail("initial_state_mismatch",
                            fmt::format("MJCF keyframe 'initial_state' contains non-finite qvel[{}].", i));
            }
            max_qvel_diff = std::max(max_qvel_diff, std::abs(data->qvel[i] - kqvel[i]));
        }
        for (int i = 0; i < model->nu; ++i) {
            if (!std::isfinite(kctrl[i])) {
                return fail("initial_state_mismatch",
                            fmt::format("MJCF keyframe 'initial_state' contains non-finite ctrl[{}].", i));
            }
            max_ctrl_diff = std::max(max_ctrl_diff, std::abs(data->ctrl[i] - kctrl[i]));
        }
        report.max_keyframe_qpos_diff = max_qpos_diff;
        report.max_keyframe_qvel_diff = max_qvel_diff;
        report.max_keyframe_ctrl_diff = max_ctrl_diff;
        if (!FiniteNear(max_qpos_diff, 0.0, key_tol) ||
            !FiniteNear(max_qvel_diff, 0.0, key_tol) ||
            !FiniteNear(max_ctrl_diff, 0.0, key_tol)) {
            return fail("initial_state_mismatch",
                        fmt::format("MJCF keyframe 'initial_state' disagrees with authoritative descriptor "
                                    "initial_state beyond tolerance {:.3e} (qpos_diff={:.3e}, qvel_diff={:.3e}, "
                                    "ctrl_diff={:.3e}).",
                                    key_tol, max_qpos_diff, max_qvel_diff, max_ctrl_diff));
        }
    }

    // 5. Run mj_forward() at t=0 without advancing simulation time and validate all runtime outputs.
    mj_forward(model.get(), data.get());
    if (!std::isfinite(data->time) || data->time != 0.0) {
        return fail("initial_state_mismatch",
                    fmt::format("mj_forward() advanced or corrupted simulation time (time={:.17g}).", data->time));
    }
    if (data->warning[mjWARN_BADQPOS].number != 0 ||
        data->warning[mjWARN_BADQVEL].number != 0 ||
        data->warning[mjWARN_BADQACC].number != 0 ||
        data->warning[mjWARN_BADCTRL].number != 0) {
        return fail("initial_state_mismatch",
                    fmt::format("mj_forward() reported MuJoCo bad-number warnings (qpos={}, qvel={}, qacc={}, ctrl={}).",
                                data->warning[mjWARN_BADQPOS].number,
                                data->warning[mjWARN_BADQVEL].number,
                                data->warning[mjWARN_BADQACC].number,
                                data->warning[mjWARN_BADCTRL].number));
    }
    auto check_runtime_finite = [&](const char* name, const mjtNum* ptr, mjtSize count) -> bool {
        if (!AllFiniteArray(ptr, count)) {
            return fail("initial_state_mismatch",
                        fmt::format("mj_forward() produced non-finite values in runtime output '{}'.", name));
        }
        return true;
    };
    if (!check_runtime_finite("qpos", data->qpos, model->nq) ||
        !check_runtime_finite("qvel", data->qvel, model->nv) ||
        !check_runtime_finite("qacc", data->qacc, model->nv) ||
        !check_runtime_finite("qacc_smooth", data->qacc_smooth, model->nv) ||
        !check_runtime_finite("act", data->act, model->na) ||
        !check_runtime_finite("act_dot", data->act_dot, model->na) ||
        !check_runtime_finite("ctrl", data->ctrl, model->nu) ||
        !check_runtime_finite("xpos", data->xpos, 3 * model->nbody) ||
        !check_runtime_finite("xquat", data->xquat, 4 * model->nbody) ||
        !check_runtime_finite("xmat", data->xmat, 9 * model->nbody) ||
        !check_runtime_finite("xipos", data->xipos, 3 * model->nbody) ||
        !check_runtime_finite("cvel", data->cvel, 6 * model->nbody) ||
        !check_runtime_finite("qfrc_bias", data->qfrc_bias, model->nv) ||
        !check_runtime_finite("qfrc_passive", data->qfrc_passive, model->nv) ||
        !check_runtime_finite("qfrc_actuator", data->qfrc_actuator, model->nv) ||
        !check_runtime_finite("qfrc_constraint", data->qfrc_constraint, model->nv) ||
        !check_runtime_finite("qfrc_smooth", data->qfrc_smooth, model->nv) ||
        !check_runtime_finite("actuator_force", data->actuator_force, model->nu) ||
        !check_runtime_finite("sensordata", data->sensordata, model->nsensordata)) {
        return false;
    }
    for (int ci = 0; ci < data->ncon; ++ci) {
        const mjContact& con = data->contact[ci];
        if (!std::isfinite(static_cast<double>(con.dist)) ||
            !AllFiniteArray(con.pos, 3) ||
            !AllFiniteArray(con.frame, 9)) {
            return fail("initial_state_mismatch",
                        fmt::format("mj_forward() produced non-finite contact geometry at contact[{}].", ci));
        }
    }

    if (model->nq > 0 && data->qpos != nullptr) {
        report.initial_qpos.assign(data->qpos, data->qpos + model->nq);
    }
    if (model->nv > 0 && data->qvel != nullptr) {
        report.initial_qvel.assign(data->qvel, data->qvel + model->nv);
    }
    if (model->nu > 0 && data->ctrl != nullptr) {
        report.initial_ctrl.assign(data->ctrl, data->ctrl + model->nu);
    }
    report.contact_count = static_cast<std::uint64_t>(std::max<mjtSize>(0, data->ncon));

    report.link_world_poses.reserve(verified_bodies.size());
    for (const auto& [robot_name, link_name, runtime_body, body_id] : verified_bodies) {
        PhysicsBundleVerifiedLinkPose lp;
        lp.robot_name = robot_name;
        lp.link_name = link_name;
        lp.runtime_body_name = runtime_body;
        lp.position_m = {
                data->xpos[3 * body_id + 0],
                data->xpos[3 * body_id + 1],
                data->xpos[3 * body_id + 2]};
        lp.quaternion_wxyz = {
                data->xquat[4 * body_id + 0],
                data->xquat[4 * body_id + 1],
                data->xquat[4 * body_id + 2],
                data->xquat[4 * body_id + 3]};
        report.link_world_poses.push_back(std::move(lp));
    }

    report.ok = true;
    report.error_code = "ok";
    report.error.clear();
    if (out_model != nullptr) {
        *out_model = std::move(model);
    }
    if (out_data != nullptr) {
        *out_data = std::move(data);
    }
    if (out_report != nullptr) {
        *out_report = std::move(report);
    }
    if (out_dynamic_eq_ids != nullptr) {
        *out_dynamic_eq_ids = std::move(dynamic_eq_ids);
    }
    return true;
}
#endif

bool VerifyCompiledBundle(const PhysicsBundleContract& contract,
                          PhysicsBundleVerificationReport* out_report) {
#ifdef GOBOT_HAS_MUJOCO
    return LoadAndVerifyBundleModel(contract, nullptr, nullptr, out_report);
#else
    (void)contract;
    if (out_report != nullptr) {
        *out_report = {};
        out_report->ok = false;
        out_report->error_code = "backend_unavailable";
        out_report->error = "MuJoCo CPU support is not compiled into this build.";
    }
    return false;
#endif
}

} // namespace gobot::mujoco_detail
