#include "gobot/core/constraint_impedance.hpp"
/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/physics/backends/mujoco_scene_compiler.hpp"
#include "mujoco_compiled_model.hpp"
#include "gobot/log.hpp"

#include <array>
#include <iterator>
#include <set>
#include <type_traits>
#include <unordered_map>

namespace gobot {
#ifdef GOBOT_HAS_MUJOCO
namespace mujoco_detail {
namespace {
std::string ArtifactDigest(std::string_view content) {
    std::uint64_t digest = 14695981039346656037ULL;
    for (const unsigned char byte : content) {
        digest ^= byte;
        digest *= 1099511628211ULL;
    }
    return fmt::format("fnv1a64:{:016x}", digest);
}

bool AppendLosslessDouble(double value, std::string* out, std::string* error_message) {
    if (!std::isfinite(value)) {
        if (error_message != nullptr) {
            *error_message = "MuJoCo high-precision MJCF serializer encountered a non-finite double value.";
        }
        return false;
    }
    if (value == 0.0) {
        value = 0.0;
    }
    fmt::format_to(std::back_inserter(*out), "{}", value);
    return true;
}

bool AppendLosslessFloat(float value, std::string* out, std::string* error_message) {
    if (!std::isfinite(value)) {
        if (error_message != nullptr) {
            *error_message = "MuJoCo high-precision MJCF serializer encountered a non-finite float value.";
        }
        return false;
    }
    if (value == 0.0f) {
        value = 0.0f;
    }
    fmt::format_to(std::back_inserter(*out), "{}", value);
    return true;
}

std::size_t CountWhitespaceTokens(std::string_view text) {
    std::size_t count = 0;
    std::size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i])) != 0) {
            ++i;
        }
        if (i < text.size()) {
            ++count;
            while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i])) == 0) {
                ++i;
            }
        }
    }
    return count;
}

std::string DecodeXmlEntities(std::string_view text) {
    std::string decoded;
    decoded.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '&') {
            const std::size_t semi = text.find(';', i + 1);
            if (semi != std::string_view::npos) {
                const std::string_view entity = text.substr(i + 1, semi - i - 1);
                if (entity == "amp") {
                    decoded.push_back('&');
                    i = semi;
                    continue;
                }
                if (entity == "lt") {
                    decoded.push_back('<');
                    i = semi;
                    continue;
                }
                if (entity == "gt") {
                    decoded.push_back('>');
                    i = semi;
                    continue;
                }
                if (entity == "quot") {
                    decoded.push_back('"');
                    i = semi;
                    continue;
                }
                if (entity == "apos") {
                    decoded.push_back('\'');
                    i = semi;
                    continue;
                }
            }
        }
        decoded.push_back(text[i]);
    }
    return decoded;
}

template <typename Scalar>
bool FormatScalarSlice(const Scalar* values,
                       std::size_t count,
                       std::string* out,
                       std::string* error_message) {
    out->clear();
    if (values == nullptr || count == 0) {
        return false;
    }
    out->reserve(count * 16);
    for (std::size_t i = 0; i < count; ++i) {
        if (i > 0) {
            out->push_back(' ');
        }
        if constexpr (std::is_same_v<Scalar, float>) {
            if (!AppendLosslessFloat(values[i], out, error_message)) {
                return false;
            }
        } else {
            if (!AppendLosslessDouble(static_cast<double>(values[i]), out, error_message)) {
                return false;
            }
        }
    }
    return true;
}

template <typename Scalar>
bool FormatMatchingArrayAttribute(const Scalar* values,
                                  std::size_t capacity,
                                  std::string_view raw_value,
                                  std::string* out,
                                  bool* rewritten,
                                  std::string* error_message) {
    const std::size_t token_count = CountWhitespaceTokens(raw_value);
    if (token_count == 0 || token_count > capacity) {
        *rewritten = false;
        return true;
    }
    if (!FormatScalarSlice(values, token_count, out, error_message)) {
        return false;
    }
    *rewritten = true;
    return true;
}

template <typename Scalar>
bool FormatVectorAttribute(const std::vector<Scalar>* vec,
                           std::string* out,
                           bool* rewritten,
                           std::string* error_message) {
    if (vec == nullptr || vec->empty()) {
        *rewritten = false;
        return true;
    }
    if (!FormatScalarSlice(vec->data(), vec->size(), out, error_message)) {
        return false;
    }
    *rewritten = true;
    return true;
}

bool FormatHFieldElevationAttribute(const mjsHField* hfield,
                                    std::string* out,
                                    bool* rewritten,
                                    std::string* error_message) {
    if (hfield == nullptr || hfield->userdata == nullptr || hfield->nrow <= 0 || hfield->ncol <= 0) {
        *rewritten = false;
        return true;
    }
    const std::size_t nrow = static_cast<std::size_t>(hfield->nrow);
    const std::size_t ncol = static_cast<std::size_t>(hfield->ncol);
    if (hfield->userdata->size() != nrow * ncol) {
        *rewritten = false;
        return true;
    }
    out->clear();
    out->reserve(nrow * ncol * 12);
    // MuJoCo serializes MJCF <hfield elevation="..."/> with rows ordered from (nrow - 1) down to 0.
    for (std::size_t r_rev = 0; r_rev < nrow; ++r_rev) {
        const std::size_t row = nrow - 1 - r_rev;
        out->append("\n            ");
        for (std::size_t col = 0; col < ncol; ++col) {
            if (col > 0) {
                out->push_back(' ');
            }
            if (!AppendLosslessFloat((*hfield->userdata)[row * ncol + col], out, error_message)) {
                return false;
            }
        }
    }
    *rewritten = true;
    return true;
}

struct XmlAttrView {
    std::string_view name;
    std::string_view value;
    char quote{'"'};
};

bool RewriteSpecElementAttribute(const mjSpec* spec,
                                 std::string_view tag,
                                 std::string_view parent_tag,
                                 const mjsBody* parent_body,
                                 const std::string& decoded_name,
                                 std::string_view attr_name,
                                 std::string_view raw_value,
                                 std::string* replacement,
                                 bool* rewritten,
                                 std::string* error_message) {
    *rewritten = false;
    const auto find_elem = [&](mjtObj type) -> mjsElement* {
        if (decoded_name.empty()) {
            return nullptr;
        }
        return mjs_findElement(spec, type, decoded_name.c_str());
    };

    if (tag == "option" && parent_tag == "mujoco") {
        const mjOption& opt = spec->option;
        if (attr_name == "timestep") return FormatMatchingArrayAttribute(&opt.timestep, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "gravity") return FormatMatchingArrayAttribute(opt.gravity, 3, raw_value, replacement, rewritten, error_message);
        if (attr_name == "tolerance") return FormatMatchingArrayAttribute(&opt.tolerance, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "ls_tolerance") return FormatMatchingArrayAttribute(&opt.ls_tolerance, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "noslip_tolerance") return FormatMatchingArrayAttribute(&opt.noslip_tolerance, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "ccd_tolerance") return FormatMatchingArrayAttribute(&opt.ccd_tolerance, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "impratio") return FormatMatchingArrayAttribute(&opt.impratio, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "o_margin") return FormatMatchingArrayAttribute(&opt.o_margin, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "o_solref") return FormatMatchingArrayAttribute(opt.o_solref, mjNREF, raw_value, replacement, rewritten, error_message);
        if (attr_name == "o_solimp") return FormatMatchingArrayAttribute(opt.o_solimp, mjNIMP, raw_value, replacement, rewritten, error_message);
        if (attr_name == "o_friction") return FormatMatchingArrayAttribute(opt.o_friction, 5, raw_value, replacement, rewritten, error_message);
        if (attr_name == "density") return FormatMatchingArrayAttribute(&opt.density, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "viscosity") return FormatMatchingArrayAttribute(&opt.viscosity, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "wind") return FormatMatchingArrayAttribute(opt.wind, 3, raw_value, replacement, rewritten, error_message);
        if (attr_name == "magnetic") return FormatMatchingArrayAttribute(opt.magnetic, 3, raw_value, replacement, rewritten, error_message);
        return true;
    }

    if (tag == "mesh" && parent_tag == "asset") {
        const mjsMesh* mesh = mjs_asMesh(find_elem(mjOBJ_MESH));
        if (mesh == nullptr) return true;
        if (attr_name == "vertex") return FormatVectorAttribute(mesh->uservert, replacement, rewritten, error_message);
        if (attr_name == "normal") return FormatVectorAttribute(mesh->usernormal, replacement, rewritten, error_message);
        if (attr_name == "texcoord") return FormatVectorAttribute(mesh->usertexcoord, replacement, rewritten, error_message);
        if (attr_name == "refpos") return FormatMatchingArrayAttribute(mesh->refpos, 3, raw_value, replacement, rewritten, error_message);
        if (attr_name == "refquat") return FormatMatchingArrayAttribute(mesh->refquat, 4, raw_value, replacement, rewritten, error_message);
        if (attr_name == "scale") return FormatMatchingArrayAttribute(mesh->scale, 3, raw_value, replacement, rewritten, error_message);
        return true;
    }

    if (tag == "hfield" && parent_tag == "asset") {
        const mjsHField* hfield = mjs_asHField(find_elem(mjOBJ_HFIELD));
        if (hfield == nullptr) return true;
        if (attr_name == "size") return FormatMatchingArrayAttribute(hfield->size, 4, raw_value, replacement, rewritten, error_message);
        if (attr_name == "elevation") return FormatHFieldElevationAttribute(hfield, replacement, rewritten, error_message);
        return true;
    }

    if (tag == "body" && (parent_tag == "worldbody" || parent_tag == "body")) {
        const mjsBody* body = mjs_asBody(find_elem(mjOBJ_BODY));
        if (body == nullptr) return true;
        if (attr_name == "pos") return FormatMatchingArrayAttribute(body->pos, 3, raw_value, replacement, rewritten, error_message);
        if (attr_name == "quat" && body->alt.type == mjORIENTATION_QUAT) {
            return FormatMatchingArrayAttribute(body->quat, 4, raw_value, replacement, rewritten, error_message);
        }
        if (attr_name == "gravcomp") return FormatMatchingArrayAttribute(&body->gravcomp, 1, raw_value, replacement, rewritten, error_message);
        return true;
    }

    if (tag == "inertial" && parent_tag == "body") {
        if (parent_body == nullptr) return true;
        if (attr_name == "pos") return FormatMatchingArrayAttribute(parent_body->ipos, 3, raw_value, replacement, rewritten, error_message);
        if (attr_name == "quat" && parent_body->ialt.type == mjORIENTATION_QUAT) {
            return FormatMatchingArrayAttribute(parent_body->iquat, 4, raw_value, replacement, rewritten, error_message);
        }
        if (attr_name == "mass") return FormatMatchingArrayAttribute(&parent_body->mass, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "diaginertia") return FormatMatchingArrayAttribute(parent_body->inertia, 3, raw_value, replacement, rewritten, error_message);
        if (attr_name == "fullinertia") return FormatMatchingArrayAttribute(parent_body->fullinertia, 6, raw_value, replacement, rewritten, error_message);
        return true;
    }

    if (tag == "joint" && parent_tag == "body") {
        const mjsJoint* joint = mjs_asJoint(find_elem(mjOBJ_JOINT));
        if (joint == nullptr) return true;
        if (attr_name == "pos") return FormatMatchingArrayAttribute(joint->pos, 3, raw_value, replacement, rewritten, error_message);
        if (attr_name == "axis") return FormatMatchingArrayAttribute(joint->axis, 3, raw_value, replacement, rewritten, error_message);
        if (attr_name == "ref") return FormatMatchingArrayAttribute(&joint->ref, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "range") return FormatMatchingArrayAttribute(joint->range, 2, raw_value, replacement, rewritten, error_message);
        if (attr_name == "actuatorfrcrange") return FormatMatchingArrayAttribute(joint->actfrcrange, 2, raw_value, replacement, rewritten, error_message);
        if (attr_name == "armature") return FormatMatchingArrayAttribute(&joint->armature, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "damping") return FormatMatchingArrayAttribute(joint->damping, mjNPOLY + 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "frictionloss") return FormatMatchingArrayAttribute(&joint->frictionloss, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "margin") return FormatMatchingArrayAttribute(&joint->margin, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "solreflimit") return FormatMatchingArrayAttribute(joint->solref_limit, mjNREF, raw_value, replacement, rewritten, error_message);
        if (attr_name == "solimplimit") return FormatMatchingArrayAttribute(joint->solimp_limit, mjNIMP, raw_value, replacement, rewritten, error_message);
        if (attr_name == "solreffriction") return FormatMatchingArrayAttribute(joint->solref_friction, mjNREF, raw_value, replacement, rewritten, error_message);
        if (attr_name == "solimpfriction") return FormatMatchingArrayAttribute(joint->solimp_friction, mjNIMP, raw_value, replacement, rewritten, error_message);
        if (attr_name == "stiffness") return FormatMatchingArrayAttribute(joint->stiffness, mjNPOLY + 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "springref") return FormatMatchingArrayAttribute(&joint->springref, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "springdamper") return FormatMatchingArrayAttribute(joint->springdamper, 2, raw_value, replacement, rewritten, error_message);
        return true;
    }

    if (tag == "geom" && (parent_tag == "worldbody" || parent_tag == "body")) {
        const mjsGeom* geom = mjs_asGeom(find_elem(mjOBJ_GEOM));
        if (geom == nullptr) return true;
        if (attr_name == "pos") return FormatMatchingArrayAttribute(geom->pos, 3, raw_value, replacement, rewritten, error_message);
        if (attr_name == "quat" && geom->alt.type == mjORIENTATION_QUAT) {
            return FormatMatchingArrayAttribute(geom->quat, 4, raw_value, replacement, rewritten, error_message);
        }
        if (attr_name == "fromto") return FormatMatchingArrayAttribute(geom->fromto, 6, raw_value, replacement, rewritten, error_message);
        if (attr_name == "size") return FormatMatchingArrayAttribute(geom->size, 3, raw_value, replacement, rewritten, error_message);
        if (attr_name == "friction") return FormatMatchingArrayAttribute(geom->friction, 3, raw_value, replacement, rewritten, error_message);
        if (attr_name == "solmix") return FormatMatchingArrayAttribute(&geom->solmix, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "solref") return FormatMatchingArrayAttribute(geom->solref, mjNREF, raw_value, replacement, rewritten, error_message);
        if (attr_name == "solimp") return FormatMatchingArrayAttribute(geom->solimp, mjNIMP, raw_value, replacement, rewritten, error_message);
        if (attr_name == "margin") return FormatMatchingArrayAttribute(&geom->margin, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "gap") return FormatMatchingArrayAttribute(&geom->gap, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "mass") return FormatMatchingArrayAttribute(&geom->mass, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "density") return FormatMatchingArrayAttribute(&geom->density, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "rgba") return FormatMatchingArrayAttribute(geom->rgba, 4, raw_value, replacement, rewritten, error_message);
        if (attr_name == "fitscale") return FormatMatchingArrayAttribute(&geom->fitscale, 1, raw_value, replacement, rewritten, error_message);
        return true;
    }

    if (tag == "site" && (parent_tag == "worldbody" || parent_tag == "body")) {
        const mjsSite* site = mjs_asSite(find_elem(mjOBJ_SITE));
        if (site == nullptr) return true;
        if (attr_name == "pos") return FormatMatchingArrayAttribute(site->pos, 3, raw_value, replacement, rewritten, error_message);
        if (attr_name == "quat" && site->alt.type == mjORIENTATION_QUAT) {
            return FormatMatchingArrayAttribute(site->quat, 4, raw_value, replacement, rewritten, error_message);
        }
        if (attr_name == "fromto") return FormatMatchingArrayAttribute(site->fromto, 6, raw_value, replacement, rewritten, error_message);
        if (attr_name == "size") return FormatMatchingArrayAttribute(site->size, 3, raw_value, replacement, rewritten, error_message);
        if (attr_name == "rgba") return FormatMatchingArrayAttribute(site->rgba, 4, raw_value, replacement, rewritten, error_message);
        return true;
    }

    if (parent_tag == "equality") {
        const mjsEquality* eq = mjs_asEquality(find_elem(mjOBJ_EQUALITY));
        if (eq == nullptr) return true;
        if (attr_name == "solref") return FormatMatchingArrayAttribute(eq->solref, mjNREF, raw_value, replacement, rewritten, error_message);
        if (attr_name == "solimp") return FormatMatchingArrayAttribute(eq->solimp, mjNIMP, raw_value, replacement, rewritten, error_message);
        if (attr_name == "polycoef") return FormatMatchingArrayAttribute(eq->data, 5, raw_value, replacement, rewritten, error_message);
        if (attr_name == "anchor") return FormatMatchingArrayAttribute(eq->data, 3, raw_value, replacement, rewritten, error_message);
        if (attr_name == "relpose") return FormatMatchingArrayAttribute(eq->data + 3, 7, raw_value, replacement, rewritten, error_message);
        if (attr_name == "torquescale") return FormatMatchingArrayAttribute(eq->data + 10, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "distance") return FormatMatchingArrayAttribute(eq->data, 1, raw_value, replacement, rewritten, error_message);
        return true;
    }

    if (parent_tag == "actuator") {
        const mjsActuator* act = mjs_asActuator(find_elem(mjOBJ_ACTUATOR));
        if (act == nullptr) return true;
        if (attr_name == "ctrlrange") return FormatMatchingArrayAttribute(act->ctrlrange, 2, raw_value, replacement, rewritten, error_message);
        if (attr_name == "forcerange") return FormatMatchingArrayAttribute(act->forcerange, 2, raw_value, replacement, rewritten, error_message);
        if (attr_name == "actrange") return FormatMatchingArrayAttribute(act->actrange, 2, raw_value, replacement, rewritten, error_message);
        if (attr_name == "lengthrange") return FormatMatchingArrayAttribute(act->lengthrange, 2, raw_value, replacement, rewritten, error_message);
        if (attr_name == "velrange") return FormatMatchingArrayAttribute(act->velrange, 2, raw_value, replacement, rewritten, error_message);
        if (attr_name == "ffrange") return FormatMatchingArrayAttribute(act->ffrange, 2, raw_value, replacement, rewritten, error_message);
        if (attr_name == "gear") return FormatMatchingArrayAttribute(act->gear, 6, raw_value, replacement, rewritten, error_message);
        if (attr_name == "gainprm") return FormatMatchingArrayAttribute(act->gainprm, mjNGAIN, raw_value, replacement, rewritten, error_message);
        if (attr_name == "biasprm") return FormatMatchingArrayAttribute(act->biasprm, mjNBIAS, raw_value, replacement, rewritten, error_message);
        if (attr_name == "dynprm") return FormatMatchingArrayAttribute(act->dynprm, mjNDYN, raw_value, replacement, rewritten, error_message);
        if (attr_name == "inheritrange") return FormatMatchingArrayAttribute(&act->inheritrange, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "damping") return FormatMatchingArrayAttribute(act->damping, mjNPOLY + 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "armature") return FormatMatchingArrayAttribute(&act->armature, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "cranklength") return FormatMatchingArrayAttribute(&act->cranklength, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "delay") return FormatMatchingArrayAttribute(&act->delay, 1, raw_value, replacement, rewritten, error_message);
        return true;
    }

    if (parent_tag == "sensor") {
        const mjsSensor* sensor = mjs_asSensor(find_elem(mjOBJ_SENSOR));
        if (sensor == nullptr) return true;
        if (attr_name == "noise") return FormatMatchingArrayAttribute(&sensor->noise, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "cutoff") return FormatMatchingArrayAttribute(&sensor->cutoff, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "delay") return FormatMatchingArrayAttribute(&sensor->delay, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "interval") return FormatMatchingArrayAttribute(sensor->interval, 2, raw_value, replacement, rewritten, error_message);
        return true;
    }

    if (tag == "key" && parent_tag == "keyframe") {
        const mjsKey* key = mjs_asKey(find_elem(mjOBJ_KEY));
        if (key == nullptr) return true;
        if (attr_name == "time") return FormatMatchingArrayAttribute(&key->time, 1, raw_value, replacement, rewritten, error_message);
        if (attr_name == "qpos") return FormatVectorAttribute(key->qpos, replacement, rewritten, error_message);
        if (attr_name == "qvel") return FormatVectorAttribute(key->qvel, replacement, rewritten, error_message);
        if (attr_name == "act") return FormatVectorAttribute(key->act, replacement, rewritten, error_message);
        if (attr_name == "mpos") return FormatVectorAttribute(key->mpos, replacement, rewritten, error_message);
        if (attr_name == "mquat") return FormatVectorAttribute(key->mquat, replacement, rewritten, error_message);
        if (attr_name == "ctrl") return FormatVectorAttribute(key->ctrl, replacement, rewritten, error_message);
        return true;
    }

    return true;
}

bool HasXmlAttr(const std::vector<XmlAttrView>& attrs, std::string_view name) {
    for (const XmlAttrView& attr : attrs) {
        if (attr.name == name) {
            return true;
        }
    }
    return false;
}

bool HasXmlOrientationAttr(const std::vector<XmlAttrView>& attrs) {
    for (const XmlAttrView& attr : attrs) {
        if (attr.name == "quat" || attr.name == "euler" || attr.name == "axisangle" ||
            attr.name == "xyaxes" || attr.name == "zaxis") {
            return true;
        }
    }
    return false;
}

bool IsExactZero3(const double v[3]) {
    return v[0] == 0.0 && v[1] == 0.0 && v[2] == 0.0;
}

bool IsExactIdentityQuat(const double q[4]) {
    return q[0] == 1.0 && q[1] == 0.0 && q[2] == 0.0 && q[3] == 0.0;
}

bool IsExactDefaultAxis(const double a[3]) {
    return a[0] == 0.0 && a[1] == 0.0 && a[2] == 1.0;
}

bool AppendExactDoubleAttr(std::string_view attr_name,
                           const double* values,
                           std::size_t count,
                           std::string* out_xml,
                           std::string* error_message) {
    std::string formatted;
    if (!FormatScalarSlice(values, count, &formatted, error_message)) {
        return false;
    }
    out_xml->push_back(' ');
    out_xml->append(attr_name);
    out_xml->append("=\"");
    out_xml->append(formatted);
    out_xml->push_back('"');
    return true;
}

// MuJoCo's mj_saveXMLString omits pos/quat/axis attributes when they fall within an internal
// coarse tolerance of defaults (e.g. ~1e-16 quat residuals from frame composition), which can
// still perturb flat-face contact manifolds. Preserve any non-exact-default pose/axis explicitly
// so reloaded MJCF models match the in-memory compiled mjModel bit-for-bit.
bool AppendOmittedNearDefaultAttributes(const mjSpec* spec,
                                        std::string_view tag,
                                        std::string_view parent_tag,
                                        const mjsBody* parent_body,
                                        const std::string& decoded_name,
                                        const std::vector<XmlAttrView>& attrs,
                                        std::string* out_xml,
                                        std::string* error_message) {
    const auto find_elem = [&](mjtObj type) -> mjsElement* {
        if (decoded_name.empty()) {
            return nullptr;
        }
        return mjs_findElement(spec, type, decoded_name.c_str());
    };

    if (tag == "body" && (parent_tag == "worldbody" || parent_tag == "body")) {
        const mjsBody* body = mjs_asBody(find_elem(mjOBJ_BODY));
        if (body == nullptr) return true;
        if (!HasXmlAttr(attrs, "pos") && !IsExactZero3(body->pos)) {
            if (!AppendExactDoubleAttr("pos", body->pos, 3, out_xml, error_message)) return false;
        }
        if (!HasXmlOrientationAttr(attrs) && body->alt.type == mjORIENTATION_QUAT &&
            !IsExactIdentityQuat(body->quat)) {
            if (!AppendExactDoubleAttr("quat", body->quat, 4, out_xml, error_message)) return false;
        }
        return true;
    }

    if (tag == "inertial" && parent_tag == "body") {
        if (parent_body == nullptr) return true;
        if (!HasXmlAttr(attrs, "pos") && !IsExactZero3(parent_body->ipos)) {
            if (!AppendExactDoubleAttr("pos", parent_body->ipos, 3, out_xml, error_message)) return false;
        }
        if (!HasXmlOrientationAttr(attrs) && parent_body->ialt.type == mjORIENTATION_QUAT &&
            !IsExactIdentityQuat(parent_body->iquat)) {
            if (!AppendExactDoubleAttr("quat", parent_body->iquat, 4, out_xml, error_message)) return false;
        }
        return true;
    }

    if (tag == "geom" && (parent_tag == "worldbody" || parent_tag == "body")) {
        const mjsGeom* geom = mjs_asGeom(find_elem(mjOBJ_GEOM));
        if (geom == nullptr || HasXmlAttr(attrs, "fromto")) return true;
        if (!HasXmlAttr(attrs, "pos") && !IsExactZero3(geom->pos)) {
            if (!AppendExactDoubleAttr("pos", geom->pos, 3, out_xml, error_message)) return false;
        }
        if (!HasXmlOrientationAttr(attrs) && geom->alt.type == mjORIENTATION_QUAT &&
            !IsExactIdentityQuat(geom->quat)) {
            if (!AppendExactDoubleAttr("quat", geom->quat, 4, out_xml, error_message)) return false;
        }
        return true;
    }

    if (tag == "site" && (parent_tag == "worldbody" || parent_tag == "body")) {
        const mjsSite* site = mjs_asSite(find_elem(mjOBJ_SITE));
        if (site == nullptr || HasXmlAttr(attrs, "fromto")) return true;
        if (!HasXmlAttr(attrs, "pos") && !IsExactZero3(site->pos)) {
            if (!AppendExactDoubleAttr("pos", site->pos, 3, out_xml, error_message)) return false;
        }
        if (!HasXmlOrientationAttr(attrs) && site->alt.type == mjORIENTATION_QUAT &&
            !IsExactIdentityQuat(site->quat)) {
            if (!AppendExactDoubleAttr("quat", site->quat, 4, out_xml, error_message)) return false;
        }
        return true;
    }

    if (tag == "joint" && parent_tag == "body") {
        const mjsJoint* joint = mjs_asJoint(find_elem(mjOBJ_JOINT));
        if (joint == nullptr) return true;
        if (joint->type != mjJNT_FREE && !HasXmlAttr(attrs, "pos") && !IsExactZero3(joint->pos)) {
            if (!AppendExactDoubleAttr("pos", joint->pos, 3, out_xml, error_message)) return false;
        }
        if ((joint->type == mjJNT_HINGE || joint->type == mjJNT_SLIDE) &&
            !HasXmlAttr(attrs, "axis") && !IsExactDefaultAxis(joint->axis)) {
            if (!AppendExactDoubleAttr("axis", joint->axis, 3, out_xml, error_message)) return false;
        }
        return true;
    }

    return true;
}

// Rewrites floating-point attributes in MuJoCo's canonical mj_saveXMLString output directly from
// the authoritative mjSpec using shortest exact IEEE-754 decimal round-trip formatting (full 64-bit
// double precision and 32-bit float precision for mesh/hfield/rgba buffers). Preserves MuJoCo's
// canonical XML schema, element ordering, and attribute omission rules without extra dependencies.
bool RewriteMuJoCoXmlHighPrecision(const mjSpec* spec,
                                   std::string_view canonical_xml,
                                   std::string* out_xml,
                                   std::string* error_message) {
    out_xml->clear();
    out_xml->reserve(canonical_xml.size() + canonical_xml.size() / 2);

    std::vector<std::string_view> tag_stack;
    std::vector<const mjsBody*> body_stack;
    std::vector<XmlAttrView> attrs;
    std::string formatted_value;

    std::size_t pos = 0;
    const std::size_t n = canonical_xml.size();
    while (pos < n) {
        const std::size_t lt = canonical_xml.find('<', pos);
        if (lt == std::string_view::npos) {
            out_xml->append(canonical_xml.substr(pos));
            break;
        }
        out_xml->append(canonical_xml.substr(pos, lt - pos));

        if (lt + 3 < n && canonical_xml.substr(lt, 4) == "<!--") {
            const std::size_t end = canonical_xml.find("-->", lt + 4);
            if (end == std::string_view::npos) {
                if (error_message != nullptr) {
                    *error_message = "Unterminated XML comment in MuJoCo serialized MJCF.";
                }
                return false;
            }
            out_xml->append(canonical_xml.substr(lt, end + 3 - lt));
            pos = end + 3;
            continue;
        }
        if (lt + 1 < n && (canonical_xml[lt + 1] == '?' || canonical_xml[lt + 1] == '!')) {
            const std::size_t end = canonical_xml.find('>', lt + 2);
            if (end == std::string_view::npos) {
                if (error_message != nullptr) {
                    *error_message = "Unterminated XML declaration in MuJoCo serialized MJCF.";
                }
                return false;
            }
            out_xml->append(canonical_xml.substr(lt, end + 1 - lt));
            pos = end + 1;
            continue;
        }

        // Closing tag: </tag>
        if (lt + 1 < n && canonical_xml[lt + 1] == '/') {
            const std::size_t gt = canonical_xml.find('>', lt + 2);
            if (gt == std::string_view::npos) {
                if (error_message != nullptr) {
                    *error_message = "Unterminated closing XML tag in MuJoCo serialized MJCF.";
                }
                return false;
            }
            std::string_view close_tag = canonical_xml.substr(lt + 2, gt - (lt + 2));
            while (!close_tag.empty() && std::isspace(static_cast<unsigned char>(close_tag.back())) != 0) {
                close_tag.remove_suffix(1);
            }
            if (!tag_stack.empty() && tag_stack.back() == close_tag) {
                tag_stack.pop_back();
                if (close_tag == "body" && !body_stack.empty()) {
                    body_stack.pop_back();
                }
            }
            out_xml->append(canonical_xml.substr(lt, gt + 1 - lt));
            pos = gt + 1;
            continue;
        }

        // Opening or self-closing tag: <tag attr="val" ...> or <tag .../>
        std::size_t cursor = lt + 1;
        while (cursor < n &&
               std::isspace(static_cast<unsigned char>(canonical_xml[cursor])) == 0 &&
               canonical_xml[cursor] != '>' &&
               canonical_xml[cursor] != '/') {
            ++cursor;
        }
        const std::string_view tag = canonical_xml.substr(lt + 1, cursor - (lt + 1));
        if (tag.empty()) {
            if (error_message != nullptr) {
                *error_message = "Empty XML tag name in MuJoCo serialized MJCF.";
            }
            return false;
        }

        attrs.clear();
        bool self_closing = false;
        bool found_gt = false;
        while (cursor < n) {
            while (cursor < n && std::isspace(static_cast<unsigned char>(canonical_xml[cursor])) != 0) {
                ++cursor;
            }
            if (cursor >= n) {
                break;
            }
            if (canonical_xml[cursor] == '>') {
                found_gt = true;
                ++cursor;
                break;
            }
            if (canonical_xml[cursor] == '/' && cursor + 1 < n && canonical_xml[cursor + 1] == '>') {
                self_closing = true;
                found_gt = true;
                cursor += 2;
                break;
            }
            const std::size_t attr_start = cursor;
            while (cursor < n &&
                   canonical_xml[cursor] != '=' &&
                   std::isspace(static_cast<unsigned char>(canonical_xml[cursor])) == 0 &&
                   canonical_xml[cursor] != '>' &&
                   canonical_xml[cursor] != '/') {
                ++cursor;
            }
            const std::string_view attr_name = canonical_xml.substr(attr_start, cursor - attr_start);
            while (cursor < n && std::isspace(static_cast<unsigned char>(canonical_xml[cursor])) != 0) {
                ++cursor;
            }
            if (cursor >= n || canonical_xml[cursor] != '=') {
                if (error_message != nullptr) {
                    *error_message = "Malformed XML attribute in MuJoCo serialized MJCF.";
                }
                return false;
            }
            ++cursor;
            while (cursor < n && std::isspace(static_cast<unsigned char>(canonical_xml[cursor])) != 0) {
                ++cursor;
            }
            if (cursor >= n || (canonical_xml[cursor] != '"' && canonical_xml[cursor] != '\'')) {
                if (error_message != nullptr) {
                    *error_message = "Malformed quoted XML attribute value in MuJoCo serialized MJCF.";
                }
                return false;
            }
            const char quote = canonical_xml[cursor++];
            const std::size_t val_start = cursor;
            const std::size_t val_end = canonical_xml.find(quote, val_start);
            if (val_end == std::string_view::npos) {
                if (error_message != nullptr) {
                    *error_message = "Unterminated XML attribute value in MuJoCo serialized MJCF.";
                }
                return false;
            }
            attrs.push_back({attr_name, canonical_xml.substr(val_start, val_end - val_start), quote});
            cursor = val_end + 1;
        }
        if (!found_gt) {
            if (error_message != nullptr) {
                *error_message = "Unterminated opening XML tag in MuJoCo serialized MJCF.";
            }
            return false;
        }

        const std::string_view parent_tag = tag_stack.empty() ? std::string_view{} : tag_stack.back();
        const mjsBody* parent_body = body_stack.empty() ? nullptr : body_stack.back();

        std::string decoded_name;
        for (const XmlAttrView& attr : attrs) {
            if (attr.name == "name") {
                decoded_name = DecodeXmlEntities(attr.value);
                break;
            }
        }

        out_xml->push_back('<');
        out_xml->append(tag);
        for (const XmlAttrView& attr : attrs) {
            bool rewritten = false;
            if (!RewriteSpecElementAttribute(spec,
                                             tag,
                                             parent_tag,
                                             parent_body,
                                             decoded_name,
                                             attr.name,
                                             attr.value,
                                             &formatted_value,
                                             &rewritten,
                                             error_message)) {
                return false;
            }
            out_xml->push_back(' ');
            out_xml->append(attr.name);
            out_xml->push_back('=');
            out_xml->push_back(attr.quote);
            out_xml->append(rewritten ? std::string_view(formatted_value) : attr.value);
            out_xml->push_back(attr.quote);
        }
        if (!AppendOmittedNearDefaultAttributes(
                    spec, tag, parent_tag, parent_body, decoded_name, attrs, out_xml, error_message)) {
            return false;
        }
        if (self_closing) {
            out_xml->append("/>");
        } else {
            out_xml->push_back('>');
            tag_stack.push_back(tag);
            if (tag == "body") {
                const mjsBody* this_body =
                        decoded_name.empty()
                                ? nullptr
                                : mjs_asBody(mjs_findElement(spec, mjOBJ_BODY, decoded_name.c_str()));
                body_stack.push_back(this_body);
            }
        }
        pos = cursor;
    }

    return true;
}

std::size_t EstimateMuJoCoSpecXmlBytes(const mjSpec* spec) {
    constexpr std::size_t kMinBufferBytes = 64u * 1024u;
    constexpr std::size_t kMaxInitialBufferBytes = 256u * 1024u * 1024u;
    if (spec == nullptr) {
        return kMinBufferBytes;
    }

    std::size_t estimated = kMinBufferBytes;
    const auto add_clamped = [&](std::size_t bytes) {
        if (estimated >= kMaxInitialBufferBytes) {
            return;
        }
        const std::size_t headroom = kMaxInitialBufferBytes - estimated;
        estimated += std::min(bytes, headroom);
    };

    for (mjsElement* elem = mjs_firstElement(spec, mjOBJ_MESH);
         elem != nullptr;
         elem = mjs_nextElement(spec, elem)) {
        add_clamped(512u);
        if (const mjsMesh* mesh = mjs_asMesh(elem)) {
            if (mesh->uservert != nullptr) add_clamped(mesh->uservert->size() * 14u);
            if (mesh->usernormal != nullptr) add_clamped(mesh->usernormal->size() * 14u);
            if (mesh->usertexcoord != nullptr) add_clamped(mesh->usertexcoord->size() * 14u);
            if (mesh->userface != nullptr) add_clamped(mesh->userface->size() * 8u);
        }
    }
    for (mjsElement* elem = mjs_firstElement(spec, mjOBJ_HFIELD);
         elem != nullptr;
         elem = mjs_nextElement(spec, elem)) {
        add_clamped(512u);
        if (const mjsHField* hfield = mjs_asHField(elem)) {
            if (hfield->nrow > 0 && hfield->ncol > 0) {
                const std::size_t nrow = static_cast<std::size_t>(hfield->nrow);
                const std::size_t ncol = static_cast<std::size_t>(hfield->ncol);
                add_clamped(nrow * ncol * 14u + nrow * 16u);
            }
        }
    }

    constexpr std::array<mjtObj, 8> kCountedTypes{
            mjOBJ_BODY, mjOBJ_JOINT, mjOBJ_GEOM, mjOBJ_SITE,
            mjOBJ_ACTUATOR, mjOBJ_EQUALITY, mjOBJ_SENSOR, mjOBJ_EXCLUDE};
    for (const mjtObj type : kCountedTypes) {
        for (mjsElement* elem = mjs_firstElement(spec, type);
             elem != nullptr;
             elem = mjs_nextElement(spec, elem)) {
            add_clamped(512u);
        }
    }

    // Add 25% safety headroom so mj_saveXMLString succeeds on the first call for nearly all scenes.
    add_clamped(estimated / 4u);
    const std::size_t max_int_bytes = static_cast<std::size_t>(std::numeric_limits<int>::max() - 1);
    return std::min(std::max(estimated, kMinBufferBytes), std::min(kMaxInitialBufferBytes, max_int_bytes));
}

bool InjectInitialStateKeyframeXml(const InitialStateKeyframeData& keyframe,
                                   std::string* xml,
                                   std::string* error_message) {
    if (!keyframe.valid || xml == nullptr) {
        if (error_message != nullptr) {
            *error_message = "Cannot inject invalid initial_state keyframe into serialized MJCF.";
        }
        return false;
    }
    if (xml->find("<keyframe>") != std::string::npos) {
        if (error_message != nullptr) {
            *error_message = "Serialized MJCF unexpectedly already contains a <keyframe> section.";
        }
        return false;
    }
    if (xml->rfind("</mujoco>") == std::string::npos) {
        if (error_message != nullptr) {
            *error_message = "Serialized MJCF is missing a closing </mujoco> tag.";
        }
        return false;
    }

    // Preserve MuJoCo's canonical <size ... nkey="1"/> header declaration so single-compile
    // serialized MJCF stays byte-identical to double-compile mj_saveXMLString output.
    const std::size_t asset_pos = xml->find("\n  <asset>");
    const std::size_t worldbody_pos = xml->find("\n  <worldbody>");
    const std::size_t header_limit = std::min(asset_pos, worldbody_pos);
    const std::string_view header_view(
            xml->data(), header_limit == std::string::npos ? xml->size() : header_limit);
    const std::size_t size_pos = header_view.find("\n  <size ");
    if (size_pos != std::string_view::npos) {
        const std::size_t size_close = header_view.find("/>", size_pos);
        if (size_close == std::string_view::npos) {
            if (error_message != nullptr) {
                *error_message = "Serialized MJCF contains a malformed <size> element.";
            }
            return false;
        }
        const std::string_view size_tag = header_view.substr(size_pos, size_close - size_pos);
        if (size_tag.find("nkey=") == std::string_view::npos) {
            xml->insert(size_close, " nkey=\"1\"");
        }
    } else {
        std::size_t insert_pos = std::string::npos;
        if (const std::size_t option_end = header_view.find("\n  </option>");
            option_end != std::string_view::npos) {
            insert_pos = option_end + std::string_view("\n  </option>").size();
        } else if (const std::size_t option_pos = header_view.find("\n  <option ");
                   option_pos != std::string_view::npos) {
            const std::size_t option_close = header_view.find("/>", option_pos);
            if (option_close != std::string_view::npos) {
                insert_pos = option_close + 2u;
            }
        } else if (const std::size_t compiler_pos = header_view.find("\n  <compiler ");
                   compiler_pos != std::string_view::npos) {
            const std::size_t compiler_close = header_view.find("/>", compiler_pos);
            if (compiler_close != std::string_view::npos) {
                insert_pos = compiler_close + 2u;
            }
        } else if (const std::size_t mujoco_end = header_view.find('>');
                   mujoco_end != std::string_view::npos) {
            insert_pos = mujoco_end + 1u;
        }
        if (insert_pos != std::string::npos) {
            xml->insert(insert_pos, "\n\n  <size nkey=\"1\"/>");
        }
    }

    const std::size_t closing_pos = xml->rfind("</mujoco>");
    if (closing_pos == std::string::npos) {
        if (error_message != nullptr) {
            *error_message = "Serialized MJCF is missing a closing </mujoco> tag.";
        }
        return false;
    }

    std::string key_block;
    key_block.reserve(128u +
                      (keyframe.emit_qpos ? keyframe.qpos.size() * 20u : 0u) +
                      (keyframe.emit_qvel ? keyframe.qvel.size() * 20u : 0u) +
                      (keyframe.emit_ctrl ? keyframe.ctrl.size() * 20u : 0u));
    key_block.append("\n  <keyframe>\n    <key name=\"initial_state\"");

    std::string formatted;
    if (keyframe.emit_qpos && !keyframe.qpos.empty()) {
        if (!FormatScalarSlice(keyframe.qpos.data(), keyframe.qpos.size(), &formatted, error_message)) {
            return false;
        }
        key_block.append(" qpos=\"");
        key_block.append(formatted);
        key_block.push_back('"');
    }
    if (keyframe.emit_qvel && !keyframe.qvel.empty()) {
        if (!FormatScalarSlice(keyframe.qvel.data(), keyframe.qvel.size(), &formatted, error_message)) {
            return false;
        }
        key_block.append(" qvel=\"");
        key_block.append(formatted);
        key_block.push_back('"');
    }
    if (keyframe.emit_ctrl && !keyframe.ctrl.empty()) {
        if (!FormatScalarSlice(keyframe.ctrl.data(), keyframe.ctrl.size(), &formatted, error_message)) {
            return false;
        }
        key_block.append(" ctrl=\"");
        key_block.append(formatted);
        key_block.push_back('"');
    }
    key_block.append("/>\n  </keyframe>\n");

    xml->insert(closing_pos, key_block);
    return true;
}

bool SerializeMuJoCoSpec(const mjSpec* spec,
                         const InitialStateKeyframeData& keyframe,
                         std::string* xml,
                         std::string* error_message) {
    if (spec == nullptr || xml == nullptr) {
        if (error_message != nullptr) {
            *error_message = "MuJoCo spec serializer requires a non-null spec and output string.";
        }
        return false;
    }

    std::array<char, kMuJoCoErrorBufferSize> error{};
    std::vector<char> buffer(EstimateMuJoCoSpecXmlBytes(spec) + 1u, '\0');
    int save_status = mj_saveXMLString(
            spec, buffer.data(), static_cast<int>(buffer.size()), error.data(), error.size());
    if (save_status > 0) {
        // Initial estimate was smaller than MuJoCo's canonical XML; resize to exact required length.
        buffer.assign(static_cast<std::size_t>(save_status) + 1u, '\0');
        error.fill('\0');
        save_status = mj_saveXMLString(
                spec, buffer.data(), static_cast<int>(buffer.size()), error.data(), error.size());
    }
    if (save_status != 0) {
        if (error_message != nullptr) {
            *error_message = error.data()[0] != '\0'
                                     ? error.data()
                                     : "MuJoCo failed to serialize the compiled scene.";
        }
        return false;
    }

    if (!RewriteMuJoCoXmlHighPrecision(spec, std::string_view(buffer.data()), xml, error_message)) {
        return false;
    }
    return InjectInitialStateKeyframeXml(keyframe, xml, error_message);
}

std::vector<const PhysicsJointSnapshot*> FindParentJointsForLink(
        const PhysicsRobotSnapshot& robot,
        const std::string& link_name) {
    std::vector<const PhysicsJointSnapshot*> result;
    for (const PhysicsJointSnapshot& joint : robot.joints) {
        if (joint.child_link == link_name) {
            result.push_back(&joint);
        }
    }
    return result;
}

void SetMuJoCoArray(double* target, const std::vector<RealType>& value, int max_count) {
    if (!target) {
        return;
    }
    const int count = std::min<int>(static_cast<int>(value.size()), max_count);
    for (int index = 0; index < count; ++index) {
        target[index] = value[index];
    }
}

void SetMuJoCoQuaternion(double* target, const Matrix3& rotation) {
    const Quaternion quaternion(rotation);
    target[0] = quaternion.w();
    target[1] = quaternion.x();
    target[2] = quaternion.y();
    target[3] = quaternion.z();
}

void SetMuJoCoQuaternion(double* target, const Quaternion& quaternion) {
    Quaternion normalized = quaternion;
    if (normalized.norm() <= CMP_EPSILON) {
        normalized = Quaternion::Identity();
    } else {
        normalized.normalize();
    }
    target[0] = normalized.w();
    target[1] = normalized.x();
    target[2] = normalized.y();
    target[3] = normalized.z();
}

void SetMuJoCoPose(mjsBody* body, const Affine3& local_transform) {
    if (!body) {
        return;
    }
    SetMuJoCoVector3(body->pos, local_transform.translation());
    SetMuJoCoQuaternion(body->quat, local_transform.linear());
}

void SetMuJoCoGeomPose(mjsGeom* geom, const Affine3& local_transform) {
    if (!geom) {
        return;
    }
    SetMuJoCoVector3(geom->pos, local_transform.translation());
    SetMuJoCoQuaternion(geom->quat, local_transform.linear());
}

Affine3 RelativeTransform(const Affine3& parent, const Affine3& child) {
    return parent.inverse() * child;
}

std::string SensorSiteName(const std::string& prefix, const PhysicsSensorSnapshot& sensor) {
    return prefix + sensor.link_name + "_" + sensor.name + "_site";
}

mjsSite* AddSensorSiteToBody(mjsBody* body,
                             const PhysicsSensorSnapshot& sensor,
                             const PhysicsLinkSnapshot& link,
                             const std::string& site_name) {
    if (!body || !sensor.enabled) {
        return nullptr;
    }

    mjsSite* site = mjs_addSite(body, nullptr);
    if (!site) {
        return nullptr;
    }

    mjs_setName(site->element, site_name.c_str());
    SetMuJoCoVector3(site->pos, RelativeTransform(link.global_transform, sensor.global_transform).translation());
    SetMuJoCoQuaternion(site->quat, RelativeTransform(link.global_transform, sensor.global_transform).linear());
    site->type = mjGEOM_SPHERE;
    const double radius = sensor.radius > 0.0 ? static_cast<double>(sensor.radius) : 0.01;
    site->size[0] = radius;
    site->size[1] = radius;
    site->size[2] = radius;
    site->rgba[0] = 0.1f;
    site->rgba[1] = 0.55f;
    site->rgba[2] = 0.95f;
    site->rgba[3] = sensor.visualize_debug ? 1.0f : 0.0f;
    return site;
}

mjsSensor* AddSiteSensor(mjSpec* spec,
                         const std::string& sensor_name,
                         mjtSensor type,
                         const std::string& site_name,
                         const PhysicsSensorSnapshot& sensor) {
    if (!spec) {
        return nullptr;
    }

    mjsSensor* mujoco_sensor = mjs_addSensor(spec);
    if (!mujoco_sensor) {
        return nullptr;
    }

    mjs_setName(mujoco_sensor->element, sensor_name.c_str());
    mujoco_sensor->type = type;
    mujoco_sensor->objtype = mjOBJ_SITE;
    mjs_setString(mujoco_sensor->objname, site_name.c_str());
    mujoco_sensor->noise = 0.0;
    if (sensor.sensor_period > 0.0) {
        mujoco_sensor->interval[0] = sensor.sensor_period;
    }
    return mujoco_sensor;
}

mjsSensor* AddBodySensor(mjSpec* spec,
                         const std::string& sensor_name,
                         mjtSensor type,
                         const std::string& body_name,
                         const PhysicsSensorSnapshot& sensor) {
    if (!spec) {
        return nullptr;
    }

    mjsSensor* mujoco_sensor = mjs_addSensor(spec);
    if (!mujoco_sensor) {
        return nullptr;
    }

    mjs_setName(mujoco_sensor->element, sensor_name.c_str());
    mujoco_sensor->type = type;
    mujoco_sensor->objtype = mjOBJ_BODY;
    mjs_setString(mujoco_sensor->objname, body_name.c_str());
    mujoco_sensor->noise = 0.0;
    if (sensor.sensor_period > 0.0) {
        mujoco_sensor->interval[0] = sensor.sensor_period;
    }
    return mujoco_sensor;
}

void AddSensorToSpec(mjSpec* spec,
                     mjsBody* body,
                     const PhysicsSensorSnapshot& sensor,
                     const PhysicsLinkSnapshot& link,
                     const std::string& prefix) {
    if (!spec || !body || !sensor.enabled || sensor.type == PhysicsSensorType::Unknown) {
        return;
    }

    const std::string site_name = SensorSiteName(prefix, sensor);
    if (sensor.type != PhysicsSensorType::AngularMomentum &&
        sensor.type != PhysicsSensorType::RayCast &&
        sensor.type != PhysicsSensorType::TerrainHeight &&
        sensor.type != PhysicsSensorType::HeightScanner) {
        if (AddSensorSiteToBody(body, sensor, link, site_name) == nullptr) {
            return;
        }
    }

    switch (sensor.type) {
        case PhysicsSensorType::IMU:
            AddSiteSensor(spec, SensorComponentName(prefix, sensor, "orientation"), mjSENS_FRAMEQUAT, site_name, sensor);
            AddSiteSensor(spec, SensorComponentName(prefix, sensor, "angular_velocity"), mjSENS_GYRO, site_name, sensor);
            AddSiteSensor(spec, SensorComponentName(prefix, sensor, "linear_velocity"), mjSENS_VELOCIMETER, site_name, sensor);
            AddSiteSensor(spec, SensorComponentName(prefix, sensor, "linear_acceleration"), mjSENS_ACCELEROMETER,
                          site_name, sensor);
            break;
        case PhysicsSensorType::AngularMomentum:
            AddBodySensor(spec,
                          SensorComponentName(prefix, sensor, "angular_momentum"),
                          mjSENS_SUBTREEANGMOM,
                          prefix + link.name,
                          sensor);
            break;
        case PhysicsSensorType::Contact:
            if (mjsSensor* touch_sensor =
                        AddSiteSensor(spec, SensorComponentName(prefix, sensor, "contact"), mjSENS_TOUCH, site_name, sensor)) {
                if (sensor.max_threshold > 0.0) {
                    touch_sensor->cutoff = static_cast<double>(sensor.max_threshold);
                }
            }
            break;
        case PhysicsSensorType::RayCast:
            break;
        case PhysicsSensorType::TerrainHeight:
            break;
        case PhysicsSensorType::HeightScanner:
            break;
        case PhysicsSensorType::Unknown:
            break;
    }
}

bool IsControllableMuJoCoJoint(const PhysicsJointSnapshot& joint) {
    const auto type = static_cast<JointType>(joint.joint_type);
    return type == JointType::Revolute ||
           type == JointType::Continuous ||
           type == JointType::Prismatic;
}

bool IsFixedMuJoCoJoint(const PhysicsJointSnapshot& joint) {
    return static_cast<JointType>(joint.joint_type) == JointType::Fixed;
}

double PositiveOrDefault(RealType value, double fallback) {
    return value > 0.0 ? static_cast<double>(value) : fallback;
}

bool HasControlRange(const PhysicsJointSnapshot& joint) {
    return joint.control_upper_limit > joint.control_lower_limit;
}

bool HasForceRange(const PhysicsJointSnapshot& joint) {
    return joint.force_upper_limit > joint.force_lower_limit;
}

bool HasUsableAuthoredModel(const PhysicsRobotSnapshot& robot) {
    return !robot.links.empty() || !robot.joints.empty();
}

int ContactDimension(const PhysicsMaterialSnapshot& material) {
    if (material.contact_friction_mode == "frictionless") return 1;
    if (material.contact_friction_mode == "sliding") return 3;
    if (material.contact_friction_mode == "sliding_torsional") return 4;
    if (material.contact_friction_mode == "sliding_torsional_rolling") return 6;
    if (material.rolling_friction > 0.0) {
        return 6;
    }
    if (material.torsional_friction > 0.0) {
        return 4;
    }
    return material.sliding_friction > 0.0 ? 3 : 1;
}

void ConfigureMaterialContact(mjsGeom* geom,
                              const PhysicsMaterialSnapshot& material,
                              std::uint32_t collision_layer,
                              std::uint32_t collision_mask,
                              RealType contact_offset,
                              RealType rest_offset) {
    if (!geom) {
        return;
    }

    geom->contype = static_cast<int>(collision_layer);
    geom->conaffinity = static_cast<int>(collision_mask);
    geom->condim = ContactDimension(material);
    geom->friction[0] = material.sliding_friction;
    geom->friction[1] = material.torsional_friction;
    geom->friction[2] = material.rolling_friction;

    const RealType compliance_time = material.contact_compliance > 0.0
            ? std::max<RealType>(0.001, std::sqrt(material.contact_compliance))
            : 0.02;
    const RealType restitution_damping = std::max<RealType>(
            0.001, material.contact_damping * (1.0 - material.restitution));
    std::copy(material.contact_impedance.begin(), material.contact_impedance.end(), geom->solimp);
    geom->solref[0] = compliance_time;
    geom->solref[1] = restitution_damping;
    geom->margin = contact_offset;
    geom->gap = std::max<RealType>(0.0, contact_offset - rest_offset);
    geom->priority = material.contact_priority;
}

void ConfigureGeomContact(mjsGeom* geom, const PhysicsShapeSnapshot& shape) {
    ConfigureMaterialContact(geom,
                             shape.material,
                             shape.collision_layer,
                             shape.collision_mask,
                             shape.contact_offset,
                             shape.rest_offset);
}

void ConfigureGeomContact(mjsGeom* geom, const PhysicsTerrainSnapshot& terrain) {
    if (!geom) {
        return;
    }

    ConfigureMaterialContact(geom,
                             terrain.material,
                             terrain.collision_layer,
                             terrain.collision_mask,
                             terrain.contact_offset,
                             terrain.rest_offset);
    geom->group = kGobotTerrainGeomGroup;
}

void SetMuJoCoGeomColor(mjsGeom* geom, const Color& color) {
    if (!geom) {
        return;
    }
    geom->rgba[0] = color.red();
    geom->rgba[1] = color.green();
    geom->rgba[2] = color.blue();
    geom->rgba[3] = color.alpha();
}

bool IsValidTriangleMesh(const std::vector<Vector3>& vertices,
                         const std::vector<std::uint32_t>& indices) {
    if (vertices.empty() || indices.size() < 3 || indices.size() % 3 != 0) {
        return false;
    }

    return std::all_of(indices.begin(), indices.end(),
                       [&vertices](std::uint32_t index) { return index < vertices.size(); });
}

bool SetMuJoCoMeshData(mjsMesh* mesh,
                       const std::vector<Vector3>& mesh_vertices,
                       const std::vector<std::uint32_t>& mesh_indices) {
    if (!mesh || !IsValidTriangleMesh(mesh_vertices, mesh_indices)) {
        return false;
    }

    std::vector<float> vertices;
    vertices.reserve(mesh_vertices.size() * 3);
    for (const Vector3& vertex : mesh_vertices) {
        vertices.push_back(static_cast<float>(vertex.x()));
        vertices.push_back(static_cast<float>(vertex.y()));
        vertices.push_back(static_cast<float>(vertex.z()));
    }

    std::vector<int> indices;
    indices.reserve(mesh_indices.size());
    for (std::uint32_t index : mesh_indices) {
        indices.push_back(static_cast<int>(index));
    }

    const int vertex_count = static_cast<int>(mesh_vertices.size());
    const int face_count = static_cast<int>(indices.size() / 3);
    if (vertex_count <= 0 || face_count <= 0) {
        return false;
    }

    mjs_setFloat(mesh->uservert, vertices.data(), static_cast<int>(vertices.size()));
    mjs_setInt(mesh->userface, indices.data(), static_cast<int>(indices.size()));
    return true;
}

bool SetMuJoCoMeshData(mjsMesh* mesh,
                       const PhysicsTerrainMeshPatchSnapshot& mesh_patch) {
    return SetMuJoCoMeshData(mesh, mesh_patch.vertices, mesh_patch.indices);
}

bool IsSupportedShapeType(PhysicsShapeType type) {
    switch (type) {
        case PhysicsShapeType::Box:
        case PhysicsShapeType::Sphere:
        case PhysicsShapeType::Cylinder:
        case PhysicsShapeType::Capsule:
        case PhysicsShapeType::Mesh:
        case PhysicsShapeType::Plane:
            return true;
        case PhysicsShapeType::Unknown:
            return false;
    }
    return false;
}

bool AddShapeMeshAsset(mjSpec* spec,
                       const PhysicsShapeSnapshot& shape,
                       const std::string& geom_name,
                       std::string* mesh_name) {
    mesh_name->clear();
    if (shape.type != PhysicsShapeType::Mesh) {
        return true;
    }
    if (!spec || !IsValidTriangleMesh(shape.vertices, shape.indices)) {
        return false;
    }

    mjsMesh* mesh = mjs_addMesh(spec, nullptr);
    if (!mesh) {
        return false;
    }
    *mesh_name = geom_name + "_mesh";
    mjs_setName(mesh->element, mesh_name->c_str());
    return SetMuJoCoMeshData(mesh, shape.vertices, shape.indices);
}

bool ConfigureShapeGeometry(mjsGeom* geom,
                            const PhysicsShapeSnapshot& shape,
                            const std::string& mesh_name) {
    if (!geom) {
        return false;
    }
    switch (shape.type) {
        case PhysicsShapeType::Plane:
            geom->type = mjGEOM_PLANE;
            geom->size[0] = geom->size[1] = 0.0;
            geom->size[2] = 0.05;
            return true;
        case PhysicsShapeType::Box:
            geom->type = mjGEOM_BOX;
            geom->size[0] = shape.box_size.x() * 0.5;
            geom->size[1] = shape.box_size.y() * 0.5;
            geom->size[2] = shape.box_size.z() * 0.5;
            return true;
        case PhysicsShapeType::Sphere:
            geom->type = mjGEOM_SPHERE;
            geom->size[0] = shape.radius;
            return true;
        case PhysicsShapeType::Cylinder:
            geom->type = mjGEOM_CYLINDER;
            geom->size[0] = shape.radius;
            geom->size[1] = shape.height * 0.5;
            return true;
        case PhysicsShapeType::Capsule:
            geom->type = mjGEOM_CAPSULE;
            geom->size[0] = shape.radius;
            geom->size[1] = shape.height * 0.5;
            return true;
        case PhysicsShapeType::Mesh:
            if (mesh_name.empty()) {
                return false;
            }
            geom->type = mjGEOM_MESH;
            mjs_setString(geom->meshname, mesh_name.c_str());
            return true;
        case PhysicsShapeType::Unknown:
            return false;
    }
    return false;
}

std::vector<float> NormalizeHeightFieldData(const PhysicsTerrainHeightFieldSnapshot& heightfield,
                                            RealType* min_height,
                                            RealType* height_range) {
    std::vector<float> data;
    const std::size_t expected_count = static_cast<std::size_t>(heightfield.rows) *
                                       static_cast<std::size_t>(heightfield.cols);
    data.resize(expected_count, 0.0f);

    if (expected_count == 0) {
        if (min_height) {
            *min_height = 0.0;
        }
        if (height_range) {
            *height_range = CMP_EPSILON;
        }
        return data;
    }

    RealType min_value = 0.0;
    RealType max_value = 0.0;
    if (!heightfield.heights.empty()) {
        const auto minmax = std::minmax_element(heightfield.heights.begin(), heightfield.heights.end());
        min_value = *minmax.first;
        max_value = *minmax.second;
    }
    const RealType range = std::max<RealType>(max_value - min_value, CMP_EPSILON);
    const bool has_normalized_elevation =
            heightfield.normalized_elevation.size() == expected_count;

    for (int row = 0; row < heightfield.rows; ++row) {
        const int source_row = heightfield.rows - 1 - row;
        for (int col = 0; col < heightfield.cols; ++col) {
            const std::size_t destination_index =
                    static_cast<std::size_t>(row * heightfield.cols + col);
            const std::size_t source_index =
                    static_cast<std::size_t>(source_row * heightfield.cols + col);
            if (has_normalized_elevation) {
                data[destination_index] = static_cast<float>(std::clamp<RealType>(
                        heightfield.normalized_elevation[source_index], 0.0, 1.0));
            } else {
                const RealType value = source_index < heightfield.heights.size()
                                               ? heightfield.heights[source_index]
                                               : min_value;
                data[destination_index] = static_cast<float>((value - min_value) / range);
            }
        }
    }

    if (min_height) {
        *min_height = min_value + heightfield.z_offset;
    }
    if (height_range) {
        *height_range = range;
    }
    return data;
}

void AddShapeGeomToBody(mjSpec* spec,
                        mjsBody* body,
                        const PhysicsShapeSnapshot& shape,
                        const PhysicsLinkSnapshot& link,
                        const std::string& name) {
    if (!spec || !body || shape.disabled || !IsSupportedShapeType(shape.type)) {
        return;
    }

    std::string mesh_name;
    if (!AddShapeMeshAsset(spec, shape, name, &mesh_name)) {
        return;
    }

    mjsGeom* geom = mjs_addGeom(body, nullptr);
    if (!geom) {
        return;
    }

    mjs_setName(geom->element, name.c_str());
    if (!ConfigureShapeGeometry(geom, shape, mesh_name)) {
        return;
    }
    SetMuJoCoGeomPose(geom, RelativeTransform(link.global_transform, shape.global_transform));
    ConfigureGeomContact(geom, shape);
    geom->rgba[0] = 0.72f;
    geom->rgba[1] = 0.78f;
    geom->rgba[2] = 0.84f;
    geom->rgba[3] = 1.0f;
}

void ConfigureBodyInertial(mjsBody* body, const PhysicsLinkSnapshot& link, bool allow_massless = false) {
    if (!body || link.role == PhysicsLinkRole::VirtualRoot) {
        return;
    }

    if (allow_massless && link.mass == 0.0 && link.inertia_diagonal.isZero()) {
        body->mass = 0.0;
        std::fill_n(body->inertia, 3, 0.0);
        body->explicitinertial = true;
        return;
    }
    const double mass = PositiveOrDefault(link.mass, 1.0);
    body->mass = mass;
    SetMuJoCoVector3(body->ipos, link.center_of_mass);
    SetMuJoCoQuaternion(body->iquat, link.inertia_orientation);
    body->inertia[0] = PositiveOrDefault(link.inertia_diagonal.x(), mass * 0.01);
    body->inertia[1] = PositiveOrDefault(link.inertia_diagonal.y(), mass * 0.01);
    body->inertia[2] = PositiveOrDefault(link.inertia_diagonal.z(), mass * 0.01);
    body->explicitinertial = true;
}

void AddJointToBody(mjsBody* body,
                    const PhysicsJointSnapshot& joint,
                    const Affine3& child_link_global_transform,
                    const std::string& prefixed_name) {
    if (!body || IsFixedMuJoCoJoint(joint)) {
        return;
    }

    if (static_cast<JointType>(joint.joint_type) == JointType::Floating) {
        mjsJoint* free_joint = mjs_addFreeJoint(body);
        if (free_joint) {
            mjs_setName(free_joint->element, prefixed_name.c_str());
        }
        return;
    }

    mjsJoint* mujoco_joint = mjs_addJoint(body, nullptr);
    if (!mujoco_joint) {
        return;
    }

    mjs_setName(mujoco_joint->element, prefixed_name.c_str());
    const auto type = static_cast<JointType>(joint.joint_type);
    if (type == JointType::Ball) {
        mujoco_joint->type = mjJNT_BALL;
    } else if (type == JointType::Prismatic) {
        mujoco_joint->type = mjJNT_SLIDE;
    } else {
        mujoco_joint->type = mjJNT_HINGE;
    }
    SetMuJoCoVector3(mujoco_joint->pos,
                     RelativeTransform(child_link_global_transform, joint.global_transform).translation());
    if (type != JointType::Ball) {
        const Vector3 world_axis = joint.global_transform.linear() * joint.axis;
        SetMuJoCoVector3(mujoco_joint->axis, child_link_global_transform.linear().transpose() * world_axis);
        mujoco_joint->ref = static_cast<double>(joint.joint_reference_position);
    }
    if (type == JointType::Revolute || type == JointType::Prismatic) {
        mujoco_joint->limited = joint.upper_limit > joint.lower_limit ? mjLIMITED_TRUE : mjLIMITED_FALSE;
        mujoco_joint->range[0] = joint.lower_limit;
        mujoco_joint->range[1] = joint.upper_limit;
    }
    if (HasForceRange(joint)) {
        mujoco_joint->actfrclimited = mjLIMITED_TRUE;
        mujoco_joint->actfrcrange[0] = joint.force_lower_limit;
        mujoco_joint->actfrcrange[1] = joint.force_upper_limit;
    } else if (joint.effort_limit > 0.0) {
        mujoco_joint->actfrclimited = mjLIMITED_TRUE;
        mujoco_joint->actfrcrange[0] = -joint.effort_limit;
        mujoco_joint->actfrcrange[1] = joint.effort_limit;
    }
    mujoco_joint->damping[0] = static_cast<double>(joint.damping);
    mujoco_joint->armature = static_cast<double>(joint.armature);
    mujoco_joint->frictionloss = static_cast<double>(joint.friction_loss);
    std::copy(joint.limit_impedance.begin(), joint.limit_impedance.end(), mujoco_joint->solimp_limit);
    if (joint.limit_stiffness > 0 || joint.limit_damping > 0) {
        mujoco_joint->solref_limit[0] = -joint.limit_stiffness;
        mujoco_joint->solref_limit[1] = -joint.limit_damping;
    } else {
        mujoco_joint->solref_limit[0] = joint.limit_compliance > 0 ? std::sqrt(joint.limit_compliance) : 0.02;
        mujoco_joint->solref_limit[1] = joint.limit_damping_ratio;
    }
}

void ConfigureActuatorLimits(mjsActuator* actuator, const PhysicsJointSnapshot& joint, bool control_is_position) {
    if (!actuator) {
        return;
    }
    if (control_is_position) {
        actuator->inheritrange = 0.0;
        actuator->ctrllimited = mjLIMITED_FALSE;
    }
    if (HasControlRange(joint)) {
        actuator->ctrllimited = mjLIMITED_TRUE;
        actuator->ctrlrange[0] = joint.control_lower_limit;
        actuator->ctrlrange[1] = joint.control_upper_limit;
    }
    if (!control_is_position && !HasControlRange(joint) && joint.effort_limit > 0.0) {
        actuator->ctrllimited = mjLIMITED_TRUE;
        actuator->ctrlrange[0] = -joint.effort_limit;
        actuator->ctrlrange[1] = joint.effort_limit;
    }
    if (HasForceRange(joint)) {
        actuator->forcelimited = mjLIMITED_TRUE;
        actuator->forcerange[0] = joint.force_lower_limit;
        actuator->forcerange[1] = joint.force_upper_limit;
    } else if (joint.effort_limit > 0.0) {
        actuator->forcelimited = mjLIMITED_TRUE;
        actuator->forcerange[0] = -joint.effort_limit;
        actuator->forcerange[1] = joint.effort_limit;
    }
}

mjsActuator* AddJointActuator(mjSpec* spec,
                              const PhysicsJointSnapshot& joint,
                              const std::string& prefixed_name,
                              const std::string& suffix,
                              bool control_is_position) {
    if (!spec || !IsControllableMuJoCoJoint(joint)) {
        return nullptr;
    }

    mjsActuator* actuator = mjs_addActuator(spec, nullptr);
    if (!actuator) {
        return nullptr;
    }

    const std::string actuator_name = prefixed_name + suffix;
    mjs_setName(actuator->element, actuator_name.c_str());
    actuator->trntype = mjTRN_JOINT;
    mjs_setString(actuator->target, prefixed_name.c_str());
    SetMuJoCoArray(actuator->gear, joint.gear, 6);
    ConfigureActuatorLimits(actuator, joint, control_is_position);
    return actuator;
}

void AddJointActuators(mjSpec* spec, const PhysicsJointSnapshot& joint, const std::string& prefixed_name) {
    const auto drive_mode = static_cast<JointDriveMode>(joint.drive_mode);
    if (drive_mode == JointDriveMode::Motor) {
        mjsActuator* motor = AddJointActuator(spec, joint, prefixed_name, "_motor", false);
        if (motor) {
            mjs_setToMotor(motor);
        }
    } else if (drive_mode == JointDriveMode::Position) {
        mjsActuator* position = AddJointActuator(spec, joint, prefixed_name, "_position", true);
        if (position) {
            double kv = static_cast<double>(joint.drive_damping);
            const char* error = mjs_setToPosition(position,
                                                  joint.drive_stiffness,
                                                  kv > 0.0 ? &kv : nullptr,
                                                  nullptr,
                                                  nullptr,
                                                  0.0);
            if (error != nullptr && error[0] != '\0') {
                LOG_WARN("Failed to configure MuJoCo position actuator '{}': {}", prefixed_name, error);
            }
            ConfigureActuatorLimits(position, joint, true);
        }
    } else if (drive_mode == JointDriveMode::Velocity) {
        mjsActuator* velocity = AddJointActuator(spec, joint, prefixed_name, "_velocity", false);
        if (velocity) {
            mjs_setToVelocity(velocity, joint.drive_damping);
            ConfigureActuatorLimits(velocity, joint, false);
        }
    }

    if (!joint.affine_actuator_enabled) {
        return;
    }

    mjsActuator* affine = AddJointActuator(spec, joint, prefixed_name, "_affine", false);
    if (!affine) {
        return;
    }
    affine->dyntype = mjDYN_NONE;
    affine->gaintype = mjGAIN_FIXED;
    affine->biastype = mjBIAS_AFFINE;
    affine->gainprm[0] = static_cast<double>(joint.affine_actuator_control_gain);
    affine->biasprm[0] = static_cast<double>(joint.affine_actuator_force_offset);
    affine->biasprm[1] = static_cast<double>(joint.affine_actuator_position_gain);
    affine->biasprm[2] = static_cast<double>(joint.affine_actuator_velocity_gain);
    affine->inheritrange = static_cast<double>(joint.affine_actuator_inherit_range);

    // The joint-level actuator force range clamps the combined primary and
    // affine drives. Keep this auxiliary actuator's force range unbounded so
    // importing it does not apply the same limit twice.
    affine->forcelimited = mjLIMITED_FALSE;
    if (!HasControlRange(joint)) {
        affine->ctrllimited = joint.affine_actuator_inherit_range > 0.0
                                      ? mjLIMITED_AUTO
                                      : mjLIMITED_FALSE;
    }
}

class ModelBuilder {
public:
    ModelBuilder(const PhysicsSceneSnapshot& snapshot, const PhysicsWorldSettings& settings,
                 const CompileModelOptions& options, CompiledModel& result, std::string* error)
        : scene_snapshot_(snapshot),
          settings_(settings),
          options_(options),
          result_(result),
          error_(error) {}
    bool Compile();
private:
    bool AddAuthoredRobotToSpec(void* spec, const PhysicsRobotSnapshot& robot,
                               std::size_t robot_index, const std::string& prefix);
    bool ComputeInitialStateKeyframe(const void* model_ptr, InitialStateKeyframeData* out_keyframe);
    void AddLooseSceneGeomsToSpec(void* spec);
    void AddTerrainGeomsToSpec(void* spec);
    void SetLastError(std::string error) { if (error_) *error_ = std::move(error); }
    struct MuJoCoRobotBinding { std::size_t robot_index; std::string prefix; };
    const PhysicsSceneSnapshot& scene_snapshot_;
    const PhysicsWorldSettings& settings_;
    CompileModelOptions options_;
    CompiledModel& result_;
    std::string* error_;
    PhysicsSceneArtifact scene_artifact_;
    std::vector<MuJoCoRobotBinding> robot_bindings_;
    std::string first_physical_body_name_;
};

bool ModelBuilder::Compile() {
    scene_artifact_ = {};
    first_physical_body_name_.clear();
    DynamicAttachmentPoolCapacity dynamic_pool_capacity{};
    std::string dynamic_pool_error;
    if (!ResolveDynamicAttachmentPoolCapacity(
                scene_snapshot_, settings_, &dynamic_pool_capacity, &dynamic_pool_error)) {
        SetLastError(std::move(dynamic_pool_error));
        return false;
    }
    // CompileSceneArtifact also accepts owned snapshots directly. Validate
    // curve sizes before copying them into the fixed-size backend arrays.
    const auto material_valid = [](const auto& value) {
        return IsValidConstraintImpedance(value.material.contact_impedance);
    };
    bool valid_constraints = std::all_of(scene_snapshot_.loose_collision_shapes.begin(),
                                         scene_snapshot_.loose_collision_shapes.end(), material_valid) &&
                             std::all_of(scene_snapshot_.terrains.begin(), scene_snapshot_.terrains.end(), material_valid);
    for (const auto& robot : scene_snapshot_.robots) {
        std::unordered_map<std::string, const PhysicsJointSnapshot*> joints_by_name;
        for (const auto& link : robot.links) {
            if (!std::isfinite(link.gravity_compensation) || link.gravity_compensation < 0.0) {
                SetLastError(fmt::format(
                        "Invalid gravity_compensation on link '{}::{}': must be finite and non-negative.",
                        robot.name, link.name));
                return false;
            }
            valid_constraints = valid_constraints && std::all_of(
                    link.collision_shapes.begin(), link.collision_shapes.end(), material_valid);
        }
        for (const auto& joint : robot.joints) {
            joints_by_name.emplace(joint.name, &joint);
            if (!std::isfinite(joint.joint_reference_position)) {
                SetLastError(fmt::format(
                        "Joint '{}::{}' has non-finite joint_reference_position.",
                        robot.name, joint.name));
                return false;
            }
            const std::array<RealType, 4> response{joint.limit_stiffness, joint.limit_damping,
                                                 joint.limit_compliance, joint.limit_damping_ratio};
            const std::array<RealType, 4> mimic_response{joint.mimic_stiffness, joint.mimic_damping,
                                                         joint.mimic_compliance, joint.mimic_damping_ratio};
            valid_constraints = valid_constraints &&
                    IsValidConstraintImpedance(joint.limit_impedance) &&
                    IsValidConstraintImpedance(joint.mimic_impedance) &&
                    std::all_of(response.begin(), response.end(), [](RealType value) {
                        return std::isfinite(value) && value >= 0;
                    }) &&
                    std::all_of(mimic_response.begin(), mimic_response.end(), [](RealType value) {
                        return std::isfinite(value) && value >= 0;
                    }) &&
                    (joint.mimic_joint.empty() ||
                     joint.mimic_stiffness > 0 || joint.mimic_damping > 0 ||
                     joint.mimic_damping_ratio > 0);
        }
        for (const auto& joint : robot.joints) {
            if (joint.mimic_joint.empty()) {
                continue;
            }
            if (!std::isfinite(joint.mimic_multiplier) || !std::isfinite(joint.mimic_offset)) {
                SetLastError(fmt::format(
                        "Joint '{}::{}' has non-finite mimic_multiplier or mimic_offset.",
                        robot.name, joint.name));
                return false;
            }
            if (!IsControllableMuJoCoJoint(joint)) {
                SetLastError(fmt::format(
                        "Joint '{}::{}' cannot mimic another joint because it is not a 1-DoF scalar joint.",
                        robot.name, joint.name));
                return false;
            }
            if (joint.mimic_joint == joint.name) {
                SetLastError(fmt::format(
                        "Joint '{}::{}' cannot mimic itself.",
                        robot.name, joint.name));
                return false;
            }
            const auto master_it = joints_by_name.find(joint.mimic_joint);
            if (master_it == joints_by_name.end()) {
                SetLastError(fmt::format(
                        "Mimic target joint '{}' referenced by '{}::{}' was not found.",
                        joint.mimic_joint, robot.name, joint.name));
                return false;
            }
            if (!IsControllableMuJoCoJoint(*master_it->second)) {
                SetLastError(fmt::format(
                        "Mimic target joint '{}::{}' must be a 1-DoF scalar joint.",
                        robot.name, joint.mimic_joint));
                return false;
            }
            std::set<std::string> visited{joint.name};
            const PhysicsJointSnapshot* cursor = master_it->second;
            while (cursor != nullptr && !cursor->mimic_joint.empty()) {
                if (!visited.insert(cursor->name).second) {
                    SetLastError(fmt::format(
                            "Cyclic mimic_joint chain detected involving '{}::{}'.",
                            robot.name, joint.name));
                    return false;
                }
                const auto next_it = joints_by_name.find(cursor->mimic_joint);
                cursor = next_it != joints_by_name.end() ? next_it->second : nullptr;
            }
        }
    }
    if (!valid_constraints) {
        SetLastError("Invalid constraint impedance curve or joint limit response.");
        return false;
    }
    for (const auto& shape : scene_snapshot_.loose_collision_shapes) {
        if (!shape.disabled && shape.type == PhysicsShapeType::Mesh && !shape.convex) {
            SetLastError("MuJoCo does not preserve non-convex TriangleMeshShape3D contacts: " + shape.scene_path);
            return false;
        }
    }

    std::vector<std::size_t> robot_indices;
    for (std::size_t robot_index = 0; robot_index < scene_snapshot_.robots.size(); ++robot_index) {
        robot_indices.push_back(robot_index);
    }

    if (robot_indices.empty()) {
        SetLastError("MuJoCo backend requires at least one Robot3D or RigidBody3D in the scene.");
        return false;
    }

    mjSpec* parent_spec = mj_makeSpec();
    if (!parent_spec) {
        SetLastError("MuJoCo failed to allocate a parent spec.");
        return false;
    }
    std::unique_ptr<mjSpec, decltype(&mj_deleteSpec)> parent_spec_guard(parent_spec, mj_deleteSpec);
    parent_spec->compiler.degree = 0;
    ApplyMuJoCoOptions(&parent_spec->option, settings_);
    if (settings_.mujoco_solver.memory_size_mb > 0) {
        parent_spec->memory = static_cast<mjtSize>(settings_.mujoco_solver.memory_size_mb) *
                              static_cast<mjtSize>(1024) * static_cast<mjtSize>(1024);
    }

    AddLooseSceneGeomsToSpec(parent_spec);
    AddTerrainGeomsToSpec(parent_spec);

    const std::vector<std::string> robot_prefixes = ResolveRobotPrefixes(scene_snapshot_);
    robot_bindings_.clear();
    for (const std::size_t robot_index : robot_indices) {
        const PhysicsRobotSnapshot& robot = scene_snapshot_.robots[robot_index];
        const std::string& prefix = robot_prefixes[robot_index];

        if (!HasUsableAuthoredModel(robot)) {
            SetLastError(fmt::format(
                    "MuJoCo robot '{}' has no authored links or joints. Import the robot into the Gobot scene before building the runtime model.",
                    robot.name));
            return false;
        }
        if (!AddAuthoredRobotToSpec(parent_spec, robot, robot_index, prefix)) {
            return false;
        }

        robot_bindings_.push_back({robot_index, prefix});
    }

    if (dynamic_pool_capacity.TotalSlots() > 0) {
        if (first_physical_body_name_.empty()) {
            SetLastError("Cannot pre-allocate dynamic attachment pool without at least one physical body.");
            return false;
        }
        const DynamicAttachmentCompliance default_compliance;
        for (std::size_t i = 0; i < dynamic_pool_capacity.weld_slots; ++i) {
            mjsEquality* eq = mjs_addEquality(parent_spec, nullptr);
            if (!eq) {
                SetLastError("MuJoCo failed to allocate dynamic Weld equality pool slot.");
                return false;
            }
            eq->type = mjEQ_WELD;
            eq->objtype = mjOBJ_BODY;
            eq->active = 0;
            mjs_setName(eq->element, fmt::format("gobot_dyn_weld_{}", i).c_str());
            mjs_setString(eq->name1, first_physical_body_name_.c_str());
            mjs_setString(eq->name2, "world");
            for (int k = 0; k < 6; ++k) eq->data[k] = 0.0;
            eq->data[6] = 1.0;
            eq->data[7] = 0.0;
            eq->data[8] = 0.0;
            eq->data[9] = 0.0;
            eq->data[10] = default_compliance.torquescale;
            if constexpr (mjNEQDATA > 11) {
                // MuJoCo 3.17+: eq_data[11] == 0 marks relpose as explicitly authored so
                // mj_setConst() / mjb_setConst() never overwrites runtime eq_data[3..9] from qpos0.
                eq->data[11] = 0.0;
            }
            eq->solref[0] = default_compliance.solref[0];
            eq->solref[1] = default_compliance.solref[1];
            for (int k = 0; k < mjNIMP; ++k) eq->solimp[k] = default_compliance.solimp[static_cast<std::size_t>(k)];
        }
        for (std::size_t i = 0; i < dynamic_pool_capacity.connect_slots; ++i) {
            mjsEquality* eq = mjs_addEquality(parent_spec, nullptr);
            if (!eq) {
                SetLastError("MuJoCo failed to allocate dynamic Connect equality pool slot.");
                return false;
            }
            eq->type = mjEQ_CONNECT;
            eq->objtype = mjOBJ_BODY;
            eq->active = 0;
            mjs_setName(eq->element, fmt::format("gobot_dyn_connect_{}", i).c_str());
            mjs_setString(eq->name1, first_physical_body_name_.c_str());
            mjs_setString(eq->name2, "world");
            for (int k = 0; k < 6; ++k) eq->data[k] = 0.0;
            eq->solref[0] = default_compliance.solref[0];
            eq->solref[1] = default_compliance.solref[1];
            for (int k = 0; k < mjNIMP; ++k) eq->solimp[k] = default_compliance.solimp[static_cast<std::size_t>(k)];
        }
    }

    // Compile parent_spec strictly ONCE (avoiding both mj_copySpec + probe mj_compile and
    // MuJoCo's double-compile mutation of authored spec attributes such as equality solimp).
    // The named "initial_state" keyframe is derived directly from the compiled model's exact
    // nq/nv/nu/qpos0/joint/actuator layout and injected lossless-precision into serialized MJCF.
    std::unique_ptr<mjModel, decltype(&mj_deleteModel)> compiled_model(
            mj_compile(parent_spec, nullptr),
            mj_deleteModel);
    if (!compiled_model) {
        const std::string compile_error =
                mjs_getError(parent_spec) ? mjs_getError(parent_spec) : "unknown error";
        SetLastError(fmt::format("MuJoCo failed to compile authored scene model: {}", compile_error));
        return false;
    }

    InitialStateKeyframeData initial_state_keyframe;
    if (!ComputeInitialStateKeyframe(compiled_model.get(), &initial_state_keyframe)) {
        return false;
    }

    std::string serialized_mjcf;
    std::string content_digest;
    if (options_.serialize_xml) {
        std::string serialization_error;
        if (!SerializeCompiledSpec(
                    parent_spec, initial_state_keyframe, &serialized_mjcf, &content_digest, &serialization_error)) {
            SetLastError("MuJoCo failed to serialize the authored scene: " + serialization_error);
            return false;
        }
    }

    auto* model = compiled_model.get();
    scene_artifact_.schema_version = MuJoCoSceneCompiler::kArtifactSchemaVersion;
    scene_artifact_.backend = PhysicsBackendType::MuJoCoCpu;
    scene_artifact_.producer = "mujoco";
    scene_artifact_.format = "mjcf";
    scene_artifact_.content = std::move(serialized_mjcf);
    scene_artifact_.content_digest = std::move(content_digest);
    scene_artifact_.producer_version = mj_versionString();
    scene_artifact_.backend_version = scene_artifact_.producer_version;
    scene_artifact_.nq = static_cast<std::size_t>(model->nq);
    scene_artifact_.nv = static_cast<std::size_t>(model->nv);
    scene_artifact_.nu = static_cast<std::size_t>(model->nu);
    scene_artifact_.nbody = static_cast<std::size_t>(model->nbody);
    scene_artifact_.njoint = static_cast<std::size_t>(model->njnt);
    scene_artifact_.ngeom = static_cast<std::size_t>(model->ngeom);
    scene_artifact_.nsensor = static_cast<std::size_t>(model->nsensor);
    scene_artifact_.nhfield = static_cast<std::size_t>(model->nhfield);
    scene_artifact_.dynamic_weld_slot_count = dynamic_pool_capacity.weld_slots;
    scene_artifact_.dynamic_connect_slot_count = dynamic_pool_capacity.connect_slots;
    result_.dynamic_weld_eq_ids.clear();
    result_.dynamic_connect_eq_ids.clear();
    result_.dynamic_weld_eq_ids.reserve(dynamic_pool_capacity.weld_slots);
    result_.dynamic_connect_eq_ids.reserve(dynamic_pool_capacity.connect_slots);
    for (std::size_t i = 0; i < dynamic_pool_capacity.weld_slots; ++i) {
        const std::string eq_name = fmt::format("gobot_dyn_weld_{}", i);
        const int eq_id = mj_name2id(model, mjOBJ_EQUALITY, eq_name.c_str());
        if (eq_id < 0 || model->eq_type[eq_id] != mjEQ_WELD) {
            SetLastError(fmt::format("Compiled MuJoCo model is missing dynamic Weld pool slot '{}'.", eq_name));
            return false;
        }
        result_.dynamic_weld_eq_ids.push_back(eq_id);
    }
    for (std::size_t i = 0; i < dynamic_pool_capacity.connect_slots; ++i) {
        const std::string eq_name = fmt::format("gobot_dyn_connect_{}", i);
        const int eq_id = mj_name2id(model, mjOBJ_EQUALITY, eq_name.c_str());
        if (eq_id < 0 || model->eq_type[eq_id] != mjEQ_CONNECT) {
            SetLastError(fmt::format("Compiled MuJoCo model is missing dynamic Connect pool slot '{}'.", eq_name));
            return false;
        }
        result_.dynamic_connect_eq_ids.push_back(eq_id);
    }
    if (!scene_snapshot_.terrains.empty()) {
        scene_artifact_.terrain_geom_groups = {kGobotTerrainGeomGroup};
    }
    for (const MuJoCoRobotBinding& binding : robot_bindings_) {
        if (binding.robot_index < scene_snapshot_.robots.size()) {
            const std::string& robot_name = scene_snapshot_.robots[binding.robot_index].name;
            scene_artifact_.robot_names.push_back(robot_name);
            scene_artifact_.robot_prefixes.push_back(binding.prefix);
            scene_artifact_.robots.push_back({robot_name, binding.prefix, {}, {}, {}});
        }
    }

    auto find_robot_topology = [&](std::string_view runtime_name)
            -> PhysicsArtifactRobotTopology* {
        PhysicsArtifactRobotTopology* result = nullptr;
        std::size_t matched_length = 0;
        for (PhysicsArtifactRobotTopology& robot : scene_artifact_.robots) {
            if (!robot.runtime_prefix.empty() &&
                runtime_name.starts_with(robot.runtime_prefix) &&
                robot.runtime_prefix.size() > matched_length) {
                result = &robot;
                matched_length = robot.runtime_prefix.size();
            }
        }
        return result;
    };

    for (int body_id = 0; body_id < model->nbody; ++body_id) {
        const char* name = mj_id2name(model, mjOBJ_BODY, body_id);
        if (name != nullptr) {
            if (auto* robot = find_robot_topology(name)) {
                robot->body_names.emplace_back(name);
            }
        }
    }
    for (int joint_id = 0; joint_id < model->njnt; ++joint_id) {
        const char* name = mj_id2name(model, mjOBJ_JOINT, joint_id);
        if (name != nullptr) {
            if (auto* robot = find_robot_topology(name)) {
                robot->joint_names.emplace_back(name);
            }
        }
    }
    for (int actuator_id = 0; actuator_id < model->nu; ++actuator_id) {
        const char* actuator_name_value = mj_id2name(model, mjOBJ_ACTUATOR, actuator_id);
        const std::string actuator_name = actuator_name_value != nullptr
                                                  ? actuator_name_value
                                                  : fmt::format("actuator_{}", actuator_id);
        std::string joint_name;
        if (model->actuator_trntype[actuator_id] == mjTRN_JOINT ||
            model->actuator_trntype[actuator_id] == mjTRN_JOINTINPARENT) {
            const int joint_id = model->actuator_trnid[2 * actuator_id];
            const char* joint_name_value = joint_id >= 0
                                                   ? mj_id2name(model, mjOBJ_JOINT, joint_id)
                                                   : nullptr;
            if (joint_name_value != nullptr) {
                joint_name = joint_name_value;
            }
        }
        PhysicsArtifactRobotTopology* robot = find_robot_topology(
                joint_name.empty() ? std::string_view(actuator_name) : std::string_view(joint_name));
        const std::string mode = EndsWith(actuator_name, "_position")
                                         ? "position"
                                 : EndsWith(actuator_name, "_velocity")
                                         ? "velocity"
                                         : "direct";
        scene_artifact_.controls.push_back({
                actuator_id,
                actuator_name,
                joint_name,
                mode,
                robot != nullptr ? robot->name : std::string{}});
        if (robot != nullptr) {
            robot->control_indices.push_back(actuator_id);
        }
    }

    const std::size_t standalone_body_count = static_cast<std::size_t>(
            std::count_if(scene_snapshot_.robots.begin(),
                          scene_snapshot_.robots.end(),
                          [](const PhysicsRobotSnapshot& rigid_system) {
                              return rigid_system.standalone_rigid_body;
                          }));
    LOG_INFO("MuJoCo {} compiled: Robot3D={}, RigidBody3D={}, nq={}, nv={}, joints={}",
             "model",
             scene_snapshot_.robots.size() - standalone_body_count,
             standalone_body_count,
             model->nq,
             model->nv,
             model->njnt);
    result_.model.reset(compiled_model.release());
    if (!options_.serialize_xml) {
        result_.spec.reset(parent_spec_guard.release());
        result_.initial_state_keyframe = std::move(initial_state_keyframe);
    }
    result_.artifact = std::move(scene_artifact_);
    for (const auto& binding : robot_bindings_) result_.robot_prefixes.push_back(binding.prefix);
    return true;
}

bool ModelBuilder::AddAuthoredRobotToSpec(void* parent_spec_ptr,
                                                const PhysicsRobotSnapshot& robot,
                                                std::size_t robot_index,
                                                const std::string& prefix) {
    auto* parent_spec = static_cast<mjSpec*>(parent_spec_ptr);
    if (!parent_spec) {
        SetLastError("Cannot add authored robot to a null MuJoCo parent spec.");
        return false;
    }

    mjsBody* world = mjs_findBody(parent_spec, "world");
    if (!world) {
        SetLastError("MuJoCo parent spec has no world body.");
        return false;
    }

    std::unordered_map<std::string, mjsBody*> bodies;
    std::unordered_map<std::string, Affine3> body_global_transforms;
    std::set<std::string> world_welded_links;
    std::unordered_map<std::string, const PhysicsJointSnapshot*> emitted_joints;
    for (const PhysicsLinkSnapshot& link : robot.links) {
        if (link.name.empty() || link.role == PhysicsLinkRole::VirtualRoot) {
            continue;
        }

        const std::vector<const PhysicsJointSnapshot*> parent_joints =
                FindParentJointsForLink(robot, link.name);
        std::string resolved_parent_link;
        if (!parent_joints.empty()) {
            resolved_parent_link = parent_joints.front()->parent_link;
            for (std::size_t idx = 1; idx < parent_joints.size(); ++idx) {
                if (parent_joints[idx]->parent_link != resolved_parent_link) {
                    SetLastError(fmt::format(
                            "MuJoCo link '{}::{}' has multiple parent joints with conflicting parent_link ('{}' vs '{}').",
                            robot.name,
                            link.name,
                            resolved_parent_link,
                            parent_joints[idx]->parent_link));
                    return false;
                }
            }
        }

        std::vector<const PhysicsJointSnapshot*> movable_joints;
        bool has_floating_joint = false;
        for (const PhysicsJointSnapshot* joint : parent_joints) {
            const auto type = static_cast<JointType>(joint->joint_type);
            if (type == JointType::Planar) {
                SetLastError(fmt::format(
                        "MuJoCo compiler does not support monolithic JointType::Planar on '{}::{}'; "
                        "author planar motion as multi-joint Prismatic/Prismatic/Revolute joints on the body.",
                        robot.name,
                        joint->name));
                return false;
            }
            if (!IsFixedMuJoCoJoint(*joint)) {
                movable_joints.push_back(joint);
                if (type == JointType::Floating) {
                    has_floating_joint = true;
                }
            }
        }
        if (!movable_joints.empty() && movable_joints.size() != parent_joints.size()) {
            SetLastError(fmt::format(
                    "MuJoCo link '{}::{}' cannot mix Fixed and movable parent joints on the same body.",
                    robot.name,
                    link.name));
            return false;
        }
        if (has_floating_joint && movable_joints.size() > 1) {
            SetLastError(fmt::format(
                    "MuJoCo link '{}::{}' cannot combine a Floating joint with additional joints on the same body.",
                    robot.name,
                    link.name));
            return false;
        }

        mjsBody* parent_body = world;
        Affine3 parent_global_transform = Affine3::Identity();
        if (!resolved_parent_link.empty()) {
            const auto parent_iter = bodies.find(resolved_parent_link);
            if (parent_iter != bodies.end()) {
                parent_body = parent_iter->second;
                parent_global_transform = body_global_transforms[resolved_parent_link];
            }
        }

        mjsBody* body = mjs_addBody(parent_body, nullptr);
        if (!body) {
            SetLastError(fmt::format("MuJoCo failed to create body for Gobot link '{}::{}'.",
                                     robot.name,
                                     link.name));
            return false;
        }

        const std::string body_name = prefix + link.name;
        if (first_physical_body_name_.empty()) {
            first_physical_body_name_ = body_name;
        }
        mjs_setName(body->element, body_name.c_str());
        SetMuJoCoPose(body, RelativeTransform(parent_global_transform, link.global_transform));
        ConfigureBodyInertial(body, link, !robot.standalone_rigid_body && movable_joints.empty());
        body->gravcomp = static_cast<double>(link.gravity_compensation);

        if (robot.standalone_rigid_body) {
            mjsJoint* free_joint = mjs_addFreeJoint(body);
            if (!free_joint) {
                SetLastError(fmt::format(
                        "MuJoCo failed to create a free joint for RigidBody3D '{}'.",
                        robot.name));
                return false;
            }
            mjs_setName(free_joint->element, (prefix + "free_joint").c_str());
        } else {
            for (const PhysicsJointSnapshot* joint : movable_joints) {
                AddJointToBody(body, *joint, link.global_transform, prefix + joint->name);
                emitted_joints.emplace(joint->name, joint);
            }
        }

        const bool welded_to_world =
                !robot.standalone_rigid_body &&
                movable_joints.empty() &&
                (parent_body == world ||
                 (!resolved_parent_link.empty() && world_welded_links.contains(resolved_parent_link)));
        if (welded_to_world) {
            world_welded_links.insert(link.name);
        }

        for (std::size_t shape_index = 0; shape_index < link.collision_shapes.size(); ++shape_index) {
            const PhysicsShapeSnapshot& shape = link.collision_shapes[shape_index];
            if (!shape.disabled && shape.type == PhysicsShapeType::Mesh && !shape.convex) {
                SetLastError("MuJoCo does not preserve non-convex TriangleMeshShape3D contacts: " + shape.scene_path);
                return false;
            }
            const std::string shape_name =
                    ResolveRobotShapeMuJoCoName(prefix, link, shape, shape_index);
            AddShapeGeomToBody(parent_spec,
                               body,
                               shape,
                               link,
                               shape_name);
        }

        for (const PhysicsSensorSnapshot& sensor : robot.sensors) {
            if (sensor.link_name == link.name) {
                AddSensorToSpec(parent_spec, body, sensor, link, prefix);
            }
        }

        bodies[link.name] = body;
        body_global_transforms[link.name] = link.global_transform;
    }

    for (const PhysicsJointSnapshot& joint : robot.joints) {
        AddJointActuators(parent_spec, joint, prefix + joint.name);
    }

    for (const PhysicsJointSnapshot& joint : robot.joints) {
        if (joint.mimic_joint.empty()) {
            continue;
        }
        const auto follower_emitted = emitted_joints.find(joint.name);
        const auto master_emitted = emitted_joints.find(joint.mimic_joint);
        if (follower_emitted == emitted_joints.end() || master_emitted == emitted_joints.end()) {
            SetLastError(fmt::format(
                    "Mimic joint equality '{}::{}' -> '{}' requires both joints to be emitted on physical links.",
                    robot.name,
                    joint.name,
                    joint.mimic_joint));
            return false;
        }
        const double follower_ref = static_cast<double>(joint.joint_reference_position);
        const double master_ref = static_cast<double>(master_emitted->second->joint_reference_position);
        const double multiplier = static_cast<double>(joint.mimic_multiplier);
        const double offset = static_cast<double>(joint.mimic_offset);
        const double poly0 = offset - follower_ref + multiplier * master_ref;
        if (!std::isfinite(poly0)) {
            SetLastError(fmt::format(
                    "Mimic joint equality '{}::{}' -> '{}' produced a non-finite polynomial offset.",
                    robot.name,
                    joint.name,
                    joint.mimic_joint));
            return false;
        }
        mjsEquality* eq = mjs_addEquality(parent_spec, nullptr);
        if (!eq) {
            SetLastError(fmt::format(
                    "MuJoCo failed to allocate mimic joint equality for '{}::{}'.",
                    robot.name,
                    joint.name));
            return false;
        }
        eq->type = mjEQ_JOINT;
        eq->objtype = mjOBJ_JOINT;
        eq->active = 1;
        mjs_setName(eq->element, (prefix + joint.name + "_mimic").c_str());
        mjs_setString(eq->name1, (prefix + joint.name).c_str());
        mjs_setString(eq->name2, (prefix + joint.mimic_joint).c_str());
        eq->data[0] = poly0;
        eq->data[1] = multiplier;
        eq->data[2] = 0.0;
        eq->data[3] = 0.0;
        eq->data[4] = 0.0;
        for (int idx = 0; idx < mjNIMP; ++idx) {
            eq->solimp[idx] = static_cast<double>(joint.mimic_impedance[static_cast<std::size_t>(idx)]);
        }
        if (joint.mimic_stiffness > 0 || joint.mimic_damping > 0) {
            eq->solref[0] = -static_cast<double>(joint.mimic_stiffness);
            eq->solref[1] = -static_cast<double>(joint.mimic_damping);
        } else {
            eq->solref[0] = joint.mimic_compliance > 0
                                    ? std::sqrt(static_cast<double>(joint.mimic_compliance))
                                    : 0.02;
            eq->solref[1] = static_cast<double>(joint.mimic_damping_ratio);
        }
    }

    std::set<std::pair<std::string, std::string>> excluded_pairs;
    for (const auto& pair : robot.collision_exclusions) {
        if (pair[0] == pair[1] || !bodies.contains(pair[0]) || !bodies.contains(pair[1])) {
            SetLastError(fmt::format("Invalid collision exclusion in robot '{}': '{}' / '{}'.",
                                    robot.name, pair[0], pair[1]));
            return false;
        }
        mjsExclude* exclusion = mjs_addExclude(parent_spec);
        if (!exclusion) {
            SetLastError("MuJoCo failed to allocate a collision exclusion.");
            return false;
        }
        mjs_setString(exclusion->bodyname1, (prefix + pair[0]).c_str());
        mjs_setString(exclusion->bodyname2, (prefix + pair[1]).c_str());
        excluded_pairs.insert(pair[0] < pair[1] ? std::make_pair(pair[0], pair[1])
                                                : std::make_pair(pair[1], pair[0]));
    }

    // MuJoCo's built-in filterparent skips parent-child exclusion when the parent is welded to world
    // (weldid == 0), causing fixed-base robots (e.g. Panda link0/link1) to self-collide at joint 1.
    // Emit explicit body_id excludes ONLY for movable joints whose parent is welded to world so
    // floating-base robots keep bit-for-bit identical MJCF artifacts and world obstacle contacts stay intact.
    if (!world_welded_links.empty()) {
        for (const PhysicsJointSnapshot& joint : robot.joints) {
            if (IsFixedMuJoCoJoint(joint) ||
                joint.parent_link.empty() || joint.child_link.empty() ||
                joint.parent_link == joint.child_link ||
                !world_welded_links.contains(joint.parent_link) ||
                !bodies.contains(joint.child_link)) {
                continue;
            }
            const auto canonical = joint.parent_link < joint.child_link
                                           ? std::make_pair(joint.parent_link, joint.child_link)
                                           : std::make_pair(joint.child_link, joint.parent_link);
            if (!excluded_pairs.insert(canonical).second) {
                continue;
            }
            mjsExclude* exclusion = mjs_addExclude(parent_spec);
            if (!exclusion) {
                SetLastError("MuJoCo failed to allocate a collision exclusion.");
                return false;
            }
            mjs_setString(exclusion->bodyname1, (prefix + joint.parent_link).c_str());
            mjs_setString(exclusion->bodyname2, (prefix + joint.child_link).c_str());
        }
    }

    LOG_INFO("Added authored Gobot {} '{}' to MuJoCo spec with prefix '{}'.",
             robot.standalone_rigid_body ? "RigidBody3D" : "Robot3D",
             robot.name,
             prefix);
    GOB_UNUSED(robot_index);
    return true;
}

bool ModelBuilder::ComputeInitialStateKeyframe(const void* model_ptr,
                                               InitialStateKeyframeData* out_keyframe) {
    const auto* model = static_cast<const mjModel*>(model_ptr);
    if (model == nullptr || out_keyframe == nullptr) {
        SetLastError("Cannot compute initial_state keyframe from null MuJoCo model.");
        return false;
    }
    *out_keyframe = {};

    const auto canonicalize_quat = [](const Matrix3& linear) -> Quaterniond {
        const Matrix3d linear_d = linear.cast<double>();
        Quaterniond q(linear_d);
        if (!q.coeffs().allFinite() || q.norm() <= 1e-12) {
            return Quaterniond::Identity();
        }
        q.normalize();
        if (q.w() < 0.0 ||
            (q.w() == 0.0 && (q.x() < 0.0 || (q.x() == 0.0 && (q.y() < 0.0 || (q.y() == 0.0 && q.z() < 0.0)))))) {
            q.coeffs() = -q.coeffs();
        }
        return q;
    };

    std::vector<double> key_qpos(model->qpos0, model->qpos0 + model->nq);
    std::vector<double> key_qvel(static_cast<std::size_t>(std::max<mjtSize>(0, model->nv)), 0.0);
    std::vector<double> key_ctrl(static_cast<std::size_t>(std::max<mjtSize>(0, model->nu)), 0.0);

    std::unordered_map<int, const PhysicsJointSnapshot*> joint_by_mj_id;

    for (const MuJoCoRobotBinding& binding : robot_bindings_) {
        if (binding.robot_index >= scene_snapshot_.robots.size()) {
            continue;
        }
        const PhysicsRobotSnapshot& robot = scene_snapshot_.robots[binding.robot_index];
        const std::string& prefix = binding.prefix;

        if (robot.standalone_rigid_body && robot.links.size() == 1) {
            const PhysicsLinkSnapshot& link = robot.links.front();
            const std::string free_joint_name = prefix + "free_joint";
            const int jid = mj_name2id(model, mjOBJ_JOINT, free_joint_name.c_str());
            if (jid >= 0 && model->jnt_type[jid] == mjJNT_FREE) {
                const int qadr = model->jnt_qposadr[jid];
                const int dadr = model->jnt_dofadr[jid];
                const Quaterniond q = canonicalize_quat(link.global_transform.linear());
                const Vector3d pos = link.global_transform.translation().cast<double>();
                const Vector3d lin_vel = link.initial_linear_velocity.cast<double>();
                const Vector3d ang_vel_world = link.initial_angular_velocity.cast<double>();
                const Vector3d ang_vel_body = q.conjugate() * ang_vel_world;
                if (qadr >= 0 && qadr + 6 < model->nq) {
                    key_qpos[static_cast<std::size_t>(qadr + 0)] = pos.x();
                    key_qpos[static_cast<std::size_t>(qadr + 1)] = pos.y();
                    key_qpos[static_cast<std::size_t>(qadr + 2)] = pos.z();
                    key_qpos[static_cast<std::size_t>(qadr + 3)] = q.w();
                    key_qpos[static_cast<std::size_t>(qadr + 4)] = q.x();
                    key_qpos[static_cast<std::size_t>(qadr + 5)] = q.y();
                    key_qpos[static_cast<std::size_t>(qadr + 6)] = q.z();
                }
                if (dadr >= 0 && dadr + 5 < model->nv) {
                    key_qvel[static_cast<std::size_t>(dadr + 0)] = lin_vel.x();
                    key_qvel[static_cast<std::size_t>(dadr + 1)] = lin_vel.y();
                    key_qvel[static_cast<std::size_t>(dadr + 2)] = lin_vel.z();
                    key_qvel[static_cast<std::size_t>(dadr + 3)] = ang_vel_body.x();
                    key_qvel[static_cast<std::size_t>(dadr + 4)] = ang_vel_body.y();
                    key_qvel[static_cast<std::size_t>(dadr + 5)] = ang_vel_body.z();
                }
            }
            continue;
        }

        std::unordered_map<std::string, const PhysicsLinkSnapshot*> links_by_name;
        for (const PhysicsLinkSnapshot& link : robot.links) {
            links_by_name.emplace(link.name, &link);
        }

        for (const PhysicsJointSnapshot& joint : robot.joints) {
            const std::string runtime_joint_name = prefix + joint.name;
            const int jid = mj_name2id(model, mjOBJ_JOINT, runtime_joint_name.c_str());
            if (jid < 0) {
                continue;
            }
            joint_by_mj_id.emplace(jid, &joint);
            const int qadr = model->jnt_qposadr[jid];
            const int dadr = model->jnt_dofadr[jid];
            const int jtype = model->jnt_type[jid];

            if (jtype == mjJNT_FREE) {
                const auto child_it = links_by_name.find(joint.child_link);
                const PhysicsLinkSnapshot* child =
                        child_it != links_by_name.end() ? child_it->second : nullptr;
                const Affine3& tf = child != nullptr ? child->global_transform : joint.global_transform;
                const Quaterniond q = canonicalize_quat(tf.linear());
                const Vector3d pos = tf.translation().cast<double>();
                const Vector3d lin_vel = child != nullptr
                                                 ? Vector3d(child->initial_linear_velocity.cast<double>())
                                                 : Vector3d::Zero();
                const Vector3d ang_vel_world = child != nullptr
                                                       ? Vector3d(child->initial_angular_velocity.cast<double>())
                                                       : Vector3d::Zero();
                const Vector3d ang_vel_body = q.conjugate() * ang_vel_world;
                if (qadr >= 0 && qadr + 6 < model->nq) {
                    key_qpos[static_cast<std::size_t>(qadr + 0)] = pos.x();
                    key_qpos[static_cast<std::size_t>(qadr + 1)] = pos.y();
                    key_qpos[static_cast<std::size_t>(qadr + 2)] = pos.z();
                    key_qpos[static_cast<std::size_t>(qadr + 3)] = q.w();
                    key_qpos[static_cast<std::size_t>(qadr + 4)] = q.x();
                    key_qpos[static_cast<std::size_t>(qadr + 5)] = q.y();
                    key_qpos[static_cast<std::size_t>(qadr + 6)] = q.z();
                }
                if (dadr >= 0 && dadr + 5 < model->nv) {
                    key_qvel[static_cast<std::size_t>(dadr + 0)] = lin_vel.x();
                    key_qvel[static_cast<std::size_t>(dadr + 1)] = lin_vel.y();
                    key_qvel[static_cast<std::size_t>(dadr + 2)] = lin_vel.z();
                    key_qvel[static_cast<std::size_t>(dadr + 3)] = ang_vel_body.x();
                    key_qvel[static_cast<std::size_t>(dadr + 4)] = ang_vel_body.y();
                    key_qvel[static_cast<std::size_t>(dadr + 5)] = ang_vel_body.z();
                }
            } else if (jtype == mjJNT_HINGE || jtype == mjJNT_SLIDE) {
                const double start_pos = static_cast<double>(
                        joint.has_authored_initial_position ? joint.initial_position : joint.joint_position);
                if (qadr >= 0 && qadr < model->nq) {
                    key_qpos[static_cast<std::size_t>(qadr)] = start_pos;
                }
                if (dadr >= 0 && dadr < model->nv) {
                    key_qvel[static_cast<std::size_t>(dadr)] = static_cast<double>(joint.initial_velocity);
                }
            }
        }
    }

    for (int actuator_id = 0; actuator_id < model->nu; ++actuator_id) {
        if (model->actuator_trntype[actuator_id] != mjTRN_JOINT &&
            model->actuator_trntype[actuator_id] != mjTRN_JOINTINPARENT) {
            continue;
        }
        const int jid = model->actuator_trnid[2 * actuator_id];
        const auto jit = joint_by_mj_id.find(jid);
        if (jit == joint_by_mj_id.end() || jit->second == nullptr) {
            continue;
        }
        const PhysicsJointSnapshot& joint = *jit->second;
        const char* act_name_cstr = mj_id2name(model, mjOBJ_ACTUATOR, actuator_id);
        const std::string actuator_name = act_name_cstr != nullptr ? act_name_cstr : std::string{};
        const auto drive_mode = static_cast<JointDriveMode>(joint.drive_mode);
        const double start_pos = static_cast<double>(
                joint.has_authored_initial_position ? joint.initial_position : joint.joint_position);
        if (EndsWith(actuator_name, "_position") || drive_mode == JointDriveMode::Position) {
            key_ctrl[static_cast<std::size_t>(actuator_id)] = start_pos;
        } else if (EndsWith(actuator_name, "_velocity") || drive_mode == JointDriveMode::Velocity) {
            key_ctrl[static_cast<std::size_t>(actuator_id)] = static_cast<double>(joint.initial_velocity);
        } else {
            key_ctrl[static_cast<std::size_t>(actuator_id)] = 0.0;
        }
    }

    const auto all_finite = [](const std::vector<double>& v) {
        return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
    };
    if (!all_finite(key_qpos) || !all_finite(key_qvel) || !all_finite(key_ctrl)) {
        SetLastError("Initial state keyframe contains non-finite qpos, qvel, or ctrl values.");
        return false;
    }

    bool emit_qpos = false;
    for (int i = 0; i < model->nq; ++i) {
        if (key_qpos[static_cast<std::size_t>(i)] != model->qpos0[i]) {
            emit_qpos = true;
            break;
        }
    }
    const bool emit_qvel = std::any_of(key_qvel.begin(), key_qvel.end(), [](double v) { return v != 0.0; });
    const bool emit_ctrl = std::any_of(key_ctrl.begin(), key_ctrl.end(), [](double v) { return v != 0.0; });

    out_keyframe->valid = true;
    out_keyframe->emit_qpos = emit_qpos;
    out_keyframe->emit_qvel = emit_qvel;
    out_keyframe->emit_ctrl = emit_ctrl;
    out_keyframe->qpos = std::move(key_qpos);
    out_keyframe->qvel = std::move(key_qvel);
    out_keyframe->ctrl = std::move(key_ctrl);
    return true;
}

void ModelBuilder::AddLooseSceneGeomsToSpec(void* spec_ptr) {
    auto* spec = static_cast<mjSpec*>(spec_ptr);
    if (!spec || scene_snapshot_.loose_collision_shapes.empty()) {
        return;
    }

    mjsBody* world = mjs_findBody(spec, "world");
    if (!world) {
        LOG_WARN("MuJoCo spec has no world body; Gobot loose scene geoms were not added.");
        return;
    }

    const std::vector<std::string> geom_names = ResolveLooseSceneGeomNames(scene_snapshot_);
    int added_count = 0;
    for (std::size_t shape_index = 0; shape_index < scene_snapshot_.loose_collision_shapes.size(); ++shape_index) {
        const PhysicsShapeSnapshot& shape = scene_snapshot_.loose_collision_shapes[shape_index];
        if (shape.disabled) {
            continue;
        }

        if (!IsSupportedShapeType(shape.type)) {
            continue;
        }

        const std::string& name = geom_names[shape_index];
        if (name.empty()) {
            continue;
        }
        std::string mesh_name;
        if (!AddShapeMeshAsset(spec, shape, name, &mesh_name)) {
            continue;
        }

        mjsGeom* geom = mjs_addGeom(world, nullptr);
        if (!geom) {
            continue;
        }

        mjs_setName(geom->element, name.c_str());
        if (!ConfigureShapeGeometry(geom, shape, mesh_name)) {
            continue;
        }
        geom->pos[0] = shape.global_transform.translation().x();
        geom->pos[1] = shape.global_transform.translation().y();
        geom->pos[2] = shape.global_transform.translation().z();
        const Quaternion rotation(shape.global_transform.linear());
        geom->quat[0] = rotation.w();
        geom->quat[1] = rotation.x();
        geom->quat[2] = rotation.y();
        geom->quat[3] = rotation.z();
        ConfigureGeomContact(geom, shape);
        geom->rgba[0] = 0.28f;
        geom->rgba[1] = 0.30f;
        geom->rgba[2] = 0.32f;
        geom->rgba[3] = 1.0f;
        ++added_count;
    }

    if (added_count > 0) {
        LOG_INFO("Added {} loose Gobot box collision geoms to the MuJoCo world.", added_count);
    }
}

void ModelBuilder::AddTerrainGeomsToSpec(void* spec_ptr) {
    auto* spec = static_cast<mjSpec*>(spec_ptr);
    if (!spec || scene_snapshot_.terrains.empty()) {
        return;
    }

    mjsBody* world = mjs_findBody(spec, "world");
    if (!world) {
        LOG_WARN("MuJoCo spec has no world body; Gobot Terrain3D geoms were not added.");
        return;
    }

    int added_count = 0;
    int hfield_count = 0;
    int mesh_count = 0;
    for (std::size_t terrain_index = 0; terrain_index < scene_snapshot_.terrains.size(); ++terrain_index) {
        const PhysicsTerrainSnapshot& terrain = scene_snapshot_.terrains[terrain_index];
        const std::string terrain_name = SanitizeMuJoCoName(
                terrain.name.empty() ? fmt::format("terrain_{}", terrain_index) : terrain.name);

        for (std::size_t box_index = 0; box_index < terrain.boxes.size(); ++box_index) {
            const PhysicsTerrainBoxSnapshot& box = terrain.boxes[box_index];
            if (box.size.x() <= 0.0 || box.size.y() <= 0.0 || box.size.z() <= 0.0) {
                continue;
            }

            mjsGeom* geom = mjs_addGeom(world, nullptr);
            if (!geom) {
                continue;
            }

            const std::string name = fmt::format("gobot_{}_box_{}", terrain_name, box_index);
            mjs_setName(geom->element, name.c_str());
            geom->type = mjGEOM_BOX;
            geom->size[0] = box.size.x() * 0.5;
            geom->size[1] = box.size.y() * 0.5;
            geom->size[2] = box.size.z() * 0.5;
            SetMuJoCoGeomPose(geom, box.global_transform);
            ConfigureGeomContact(geom, terrain);
            SetMuJoCoGeomColor(geom, terrain.surface_color);
            ++added_count;
        }

        for (std::size_t hfield_index = 0; hfield_index < terrain.heightfields.size(); ++hfield_index) {
            const PhysicsTerrainHeightFieldSnapshot& heightfield = terrain.heightfields[hfield_index];
            const std::size_t expected_count = static_cast<std::size_t>(heightfield.rows) *
                                               static_cast<std::size_t>(heightfield.cols);
            if (heightfield.rows < 2 || heightfield.cols < 2 || expected_count == 0) {
                continue;
            }

            RealType min_height = 0.0;
            RealType height_range = CMP_EPSILON;
            std::vector<float> normalized_heights =
                    NormalizeHeightFieldData(heightfield, &min_height, &height_range);

            mjsHField* mujoco_hfield = mjs_addHField(spec);
            if (!mujoco_hfield) {
                continue;
            }

            const Matrix3 linear = heightfield.global_transform.linear();
            RealType scale_x = linear.col(0).norm();
            RealType scale_y = linear.col(1).norm();
            RealType scale_z = linear.col(2).norm();
            if (scale_x <= CMP_EPSILON) {
                scale_x = 1.0;
            }
            if (scale_y <= CMP_EPSILON) {
                scale_y = 1.0;
            }
            if (scale_z <= CMP_EPSILON) {
                scale_z = 1.0;
            }
            Matrix3 rotation = Matrix3::Identity();
            rotation.col(0) = linear.col(0) / scale_x;
            rotation.col(1) = linear.col(1) / scale_y;
            rotation.col(2) = linear.col(2) / scale_z;

            const std::string hfield_name = fmt::format("gobot_{}_hfield_{}", terrain_name, hfield_index);
            mjs_setName(mujoco_hfield->element, hfield_name.c_str());
            mujoco_hfield->nrow = heightfield.rows;
            mujoco_hfield->ncol = heightfield.cols;
            mujoco_hfield->size[0] = heightfield.size.x() * 0.5 * scale_x;
            mujoco_hfield->size[1] = heightfield.size.y() * 0.5 * scale_y;
            mujoco_hfield->size[2] = height_range * scale_z;
            mujoco_hfield->size[3] = std::max<RealType>(heightfield.base_thickness, 0.0) * scale_z;
            mjs_setFloat(mujoco_hfield->userdata,
                         normalized_heights.data(),
                         static_cast<int>(normalized_heights.size()));

            mjsGeom* geom = mjs_addGeom(world, nullptr);
            if (!geom) {
                continue;
            }

            const std::string geom_name = fmt::format("{}_geom", hfield_name);
            mjs_setName(geom->element, geom_name.c_str());
            geom->type = mjGEOM_HFIELD;
            mjs_setString(geom->hfieldname, hfield_name.c_str());
            const Vector3 world_hfield_origin =
                    heightfield.global_transform * Vector3(0.0, 0.0, min_height);
            SetMuJoCoVector3(geom->pos, world_hfield_origin);
            SetMuJoCoQuaternion(geom->quat, rotation);
            ConfigureGeomContact(geom, terrain);
            SetMuJoCoGeomColor(geom, terrain.surface_color);
            ++added_count;
            ++hfield_count;
        }

        for (std::size_t mesh_index = 0; mesh_index < terrain.mesh_patches.size(); ++mesh_index) {
            const PhysicsTerrainMeshPatchSnapshot& mesh_patch = terrain.mesh_patches[mesh_index];
            if (mesh_patch.vertices.empty() || mesh_patch.indices.size() < 3) {
                continue;
            }

            mjsMesh* mujoco_mesh = mjs_addMesh(spec, nullptr);
            if (!mujoco_mesh) {
                continue;
            }

            const std::string mesh_name = fmt::format("gobot_{}_mesh_{}", terrain_name, mesh_index);
            mjs_setName(mujoco_mesh->element, mesh_name.c_str());
            if (!SetMuJoCoMeshData(mujoco_mesh, mesh_patch)) {
                continue;
            }

            mjsGeom* geom = mjs_addGeom(world, nullptr);
            if (!geom) {
                continue;
            }

            const std::string geom_name = fmt::format("{}_geom", mesh_name);
            mjs_setName(geom->element, geom_name.c_str());
            geom->type = mjGEOM_MESH;
            mjs_setString(geom->meshname, mesh_name.c_str());
            SetMuJoCoGeomPose(geom, mesh_patch.global_transform);
            ConfigureGeomContact(geom, terrain);
            SetMuJoCoGeomColor(geom, mesh_patch.color);
            ++added_count;
            ++mesh_count;
        }
    }

    if (added_count > 0) {
        LOG_INFO("Added {} Gobot Terrain3D geom(s) to the MuJoCo world ({} hfield asset(s), {} mesh asset(s)).",
                 added_count,
                 hfield_count,
                 mesh_count);
    }
}

} // namespace

bool SerializeCompiledSpec(const mjSpec* spec,
                           const InitialStateKeyframeData& keyframe,
                           std::string* out_xml,
                           std::string* out_digest,
                           std::string* error) {
    if (out_xml == nullptr || out_digest == nullptr) {
        if (error != nullptr) {
            *error = "MuJoCo spec serializer requires non-null output XML and digest targets.";
        }
        return false;
    }
    std::string xml;
    if (!SerializeMuJoCoSpec(spec, keyframe, &xml, error)) {
        return false;
    }
    *out_digest = ArtifactDigest(xml);
    *out_xml = std::move(xml);
    if (error != nullptr) {
        error->clear();
    }
    return true;
}

bool CompileModel(const PhysicsSceneSnapshot& snapshot,
                  const PhysicsWorldSettings& settings,
                  const CompileModelOptions& options,
                  CompiledModel* result,
                  std::string* error) {
    if (!result) {
        if (error) *error = "MuJoCo compiler requires an output model.";
        return false;
    }
    CompiledModel compiled;
    ModelBuilder builder(snapshot, settings, options, compiled, error);
    if (!builder.Compile()) return false;
    *result = std::move(compiled);
    if (error) error->clear();
    return true;
}

bool CompileModel(const PhysicsSceneSnapshot& snapshot, const PhysicsWorldSettings& settings,
                  CompiledModel* result, std::string* error) {
    return CompileModel(snapshot, settings, CompileModelOptions{}, result, error);
}
} // namespace mujoco_detail
#endif

bool MuJoCoSceneCompiler::Compile(PhysicsSceneSnapshot scene_snapshot,
                                  const PhysicsWorldSettings& settings,
                                  PhysicsSceneArtifact* artifact,
                                  std::string* error) {
    if (!artifact) {
        if (error) *error = "MuJoCo scene compiler requires an output artifact.";
        return false;
    }
#ifdef GOBOT_HAS_MUJOCO
    mujoco_detail::CompiledModel compiled;
    if (!mujoco_detail::CompileModel(scene_snapshot, settings, &compiled, error)) return false;
    *artifact = std::move(compiled.artifact);
    return true;
#else
    GOB_UNUSED(scene_snapshot);
    GOB_UNUSED(settings);
    if (error) *error = "MuJoCo CPU support is not compiled into this build.";
    return false;
#endif
}
} // namespace gobot
