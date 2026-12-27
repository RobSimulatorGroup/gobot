/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-11-20
 * This file is modified by Zikun Yu, 23-1-20
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/node.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <queue>
#include <ranges>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include "gobot/core/io/resource.hpp"
#include "gobot/core/io/scene_document_migration.hpp"
#include "gobot/core/registration.hpp"
#include "gobot/core/string_utils.hpp"
#include "gobot/scene/resources/packed_scene.hpp"
#include "gobot/type_categroy.hpp"

namespace gobot {
namespace {

bool FloatingPointEquivalent(double lhs, double rhs, double tolerance) {
    if (std::isnan(lhs) || std::isnan(rhs)) {
        return false;
    }
    if (lhs == rhs) {
        return true;
    }
    if (!std::isfinite(lhs) || !std::isfinite(rhs)) {
        return false;
    }
    const double scale = std::max<double>(1.0, std::max(std::abs(lhs), std::abs(rhs)));
    return std::abs(lhs - rhs) <= tolerance * scale;
}

template <typename MatrixT>
bool EigenMatrixEquivalent(const MatrixT& lhs, const MatrixT& rhs) {
    if (lhs.rows() != rhs.rows() || lhs.cols() != rhs.cols()) {
        return false;
    }
    using Scalar = typename MatrixT::Scalar;
    if constexpr (std::is_floating_point_v<Scalar>) {
        const double tolerance = std::is_same_v<Scalar, float> ? 1.0e-5 : 1.0e-9;
        for (Eigen::Index r = 0; r < lhs.rows(); ++r) {
            for (Eigen::Index c = 0; c < lhs.cols(); ++c) {
                if (!FloatingPointEquivalent(
                            static_cast<double>(lhs(r, c)),
                            static_cast<double>(rhs(r, c)),
                            tolerance)) {
                    return false;
                }
            }
        }
        return true;
    } else {
        return lhs == rhs;
    }
}

template <typename QuatT>
bool QuaternionEquivalent(const QuatT& lhs, const QuatT& rhs) {
    return EigenMatrixEquivalent(lhs.coeffs(), rhs.coeffs()) ||
           EigenMatrixEquivalent(lhs.coeffs(), (-rhs.coeffs()).eval());
}

Variant UnwrapNonRefVariant(const Variant& value) {
    const Type type = value.get_type();
    if (type.is_valid() &&
        type.is_wrapper() &&
        type.get_wrapper_holder_type() != WrapperHolderType::Ref) {
        return value.extract_wrapped_value();
    }
    return value;
}

bool VariantValuesEquivalent(const Variant& raw_lhs, const Variant& raw_rhs) {
    if (!raw_lhs.is_valid() || !raw_rhs.is_valid()) {
        return raw_lhs.is_valid() == raw_rhs.is_valid();
    }

    const Variant lhs = UnwrapNonRefVariant(raw_lhs);
    const Variant rhs = UnwrapNonRefVariant(raw_rhs);
    const Type lhs_type = lhs.get_type();
    const Type rhs_type = rhs.get_type();
    const TypeCategory lhs_category = GetTypeCategory(lhs_type);
    const TypeCategory rhs_category = GetTypeCategory(rhs_type);

    if (lhs_category == TypeCategory::Ref && rhs_category == TypeCategory::Ref) {
        bool lhs_ok = false;
        bool rhs_ok = false;
        const Ref<Resource> lhs_ref = lhs.convert<Ref<Resource>>(&lhs_ok);
        const Ref<Resource> rhs_ref = rhs.convert<Ref<Resource>>(&rhs_ok);
        return lhs_ok && rhs_ok && lhs_ref.Get() == rhs_ref.Get();
    }

    if (lhs_type.is_arithmetic() && rhs_type.is_arithmetic()) {
        if (lhs_category == TypeCategory::Bool && rhs_category == TypeCategory::Bool) {
            return lhs.to_bool() == rhs.to_bool();
        }
        if (lhs_category == TypeCategory::Float || rhs_category == TypeCategory::Float) {
            return FloatingPointEquivalent(lhs.to_double(), rhs.to_double(), 1.0e-5);
        }
        if (lhs_category == TypeCategory::Double || rhs_category == TypeCategory::Double) {
            return FloatingPointEquivalent(lhs.to_double(), rhs.to_double(), 1.0e-9);
        }
        if (lhs_category == TypeCategory::UInt64 || rhs_category == TypeCategory::UInt64) {
            bool lhs_ok = false;
            bool rhs_ok = false;
            const std::uint64_t l = lhs.to_uint64(&lhs_ok);
            const std::uint64_t r = rhs.to_uint64(&rhs_ok);
            return lhs_ok && rhs_ok && l == r;
        }
        return lhs.to_int64() == rhs.to_int64();
    }

    if (lhs_category == TypeCategory::Enum && rhs_category == TypeCategory::Enum) {
        if (lhs_type != rhs_type) {
            return false;
        }
        return lhs.to_int64() == rhs.to_int64();
    }

    if (lhs_type != rhs_type) {
        Variant converted_rhs = rhs;
        if (converted_rhs.convert(lhs_type)) {
            return VariantValuesEquivalent(lhs, converted_rhs);
        }
        return false;
    }

    switch (lhs_category) {
        case TypeCategory::String:
            return lhs.get_value<std::string>() == rhs.get_value<std::string>();
        case TypeCategory::NodePath:
            return static_cast<std::string>(lhs.get_value<NodePath>()) ==
                   static_cast<std::string>(rhs.get_value<NodePath>());
        case TypeCategory::Color: {
            const Color& l = lhs.get_value<Color>();
            const Color& r = rhs.get_value<Color>();
            return FloatingPointEquivalent(l.red(), r.red(), 1.0e-5) &&
                   FloatingPointEquivalent(l.green(), r.green(), 1.0e-5) &&
                   FloatingPointEquivalent(l.blue(), r.blue(), 1.0e-5) &&
                   FloatingPointEquivalent(l.alpha(), r.alpha(), 1.0e-5);
        }
        case TypeCategory::ObjectID:
            return lhs.get_value<ObjectID>() == rhs.get_value<ObjectID>();
        case TypeCategory::RID:
            return lhs.get_value<RID>() == rhs.get_value<RID>();
        case TypeCategory::Vector2i:
            return EigenMatrixEquivalent(lhs.get_value<Vector2i>(), rhs.get_value<Vector2i>());
        case TypeCategory::Vector2f:
            return EigenMatrixEquivalent(lhs.get_value<Vector2f>(), rhs.get_value<Vector2f>());
        case TypeCategory::Vector2d:
            return EigenMatrixEquivalent(lhs.get_value<Vector2d>(), rhs.get_value<Vector2d>());
        case TypeCategory::Vector3i:
            return EigenMatrixEquivalent(lhs.get_value<Vector3i>(), rhs.get_value<Vector3i>());
        case TypeCategory::Vector3f:
            return EigenMatrixEquivalent(lhs.get_value<Vector3f>(), rhs.get_value<Vector3f>());
        case TypeCategory::Vector3d:
            return EigenMatrixEquivalent(lhs.get_value<Vector3d>(), rhs.get_value<Vector3d>());
        case TypeCategory::Vector4i:
            return EigenMatrixEquivalent(lhs.get_value<Vector4i>(), rhs.get_value<Vector4i>());
        case TypeCategory::Vector4f:
            return EigenMatrixEquivalent(lhs.get_value<Vector4f>(), rhs.get_value<Vector4f>());
        case TypeCategory::Vector4d:
            return EigenMatrixEquivalent(lhs.get_value<Vector4d>(), rhs.get_value<Vector4d>());
        case TypeCategory::VectorXi:
            return EigenMatrixEquivalent(lhs.get_value<VectorXi>(), rhs.get_value<VectorXi>());
        case TypeCategory::VectorXf:
            return EigenMatrixEquivalent(lhs.get_value<VectorXf>(), rhs.get_value<VectorXf>());
        case TypeCategory::VectorXd:
            return EigenMatrixEquivalent(lhs.get_value<VectorXd>(), rhs.get_value<VectorXd>());
        case TypeCategory::Matrix2i:
            return EigenMatrixEquivalent(lhs.get_value<Matrix2i>(), rhs.get_value<Matrix2i>());
        case TypeCategory::Matrix2f:
            return EigenMatrixEquivalent(lhs.get_value<Matrix2f>(), rhs.get_value<Matrix2f>());
        case TypeCategory::Matrix2d:
            return EigenMatrixEquivalent(lhs.get_value<Matrix2d>(), rhs.get_value<Matrix2d>());
        case TypeCategory::Matrix3i:
            return EigenMatrixEquivalent(lhs.get_value<Matrix3i>(), rhs.get_value<Matrix3i>());
        case TypeCategory::Matrix3f:
            return EigenMatrixEquivalent(lhs.get_value<Matrix3f>(), rhs.get_value<Matrix3f>());
        case TypeCategory::Matrix3d:
            return EigenMatrixEquivalent(lhs.get_value<Matrix3d>(), rhs.get_value<Matrix3d>());
        case TypeCategory::MatrixXi:
            return EigenMatrixEquivalent(lhs.get_value<MatrixXi>(), rhs.get_value<MatrixXi>());
        case TypeCategory::MatrixXf:
            return EigenMatrixEquivalent(lhs.get_value<MatrixXf>(), rhs.get_value<MatrixXf>());
        case TypeCategory::MatrixXd:
            return EigenMatrixEquivalent(lhs.get_value<MatrixXd>(), rhs.get_value<MatrixXd>());
        case TypeCategory::Quaternionf:
            return QuaternionEquivalent(lhs.get_value<Quaternionf>(), rhs.get_value<Quaternionf>());
        case TypeCategory::Quaterniond:
            return QuaternionEquivalent(lhs.get_value<Quaterniond>(), rhs.get_value<Quaterniond>());
        case TypeCategory::Isometry2f:
            return EigenMatrixEquivalent(lhs.get_value<Isometry2f>().matrix(), rhs.get_value<Isometry2f>().matrix());
        case TypeCategory::Isometry2d:
            return EigenMatrixEquivalent(lhs.get_value<Isometry2d>().matrix(), rhs.get_value<Isometry2d>().matrix());
        case TypeCategory::Isometry3f:
            return EigenMatrixEquivalent(lhs.get_value<Isometry3f>().matrix(), rhs.get_value<Isometry3f>().matrix());
        case TypeCategory::Isometry3d:
            return EigenMatrixEquivalent(lhs.get_value<Isometry3d>().matrix(), rhs.get_value<Isometry3d>().matrix());
        case TypeCategory::Affine2f:
            return EigenMatrixEquivalent(lhs.get_value<Affine2f>().matrix(), rhs.get_value<Affine2f>().matrix());
        case TypeCategory::Affine2d:
            return EigenMatrixEquivalent(lhs.get_value<Affine2d>().matrix(), rhs.get_value<Affine2d>().matrix());
        case TypeCategory::Affine3f:
            return EigenMatrixEquivalent(lhs.get_value<Affine3f>().matrix(), rhs.get_value<Affine3f>().matrix());
        case TypeCategory::Affine3d:
            return EigenMatrixEquivalent(lhs.get_value<Affine3d>().matrix(), rhs.get_value<Affine3d>().matrix());
        case TypeCategory::Projective2f:
            return EigenMatrixEquivalent(lhs.get_value<Projective2f>().matrix(), rhs.get_value<Projective2f>().matrix());
        case TypeCategory::Projective2d:
            return EigenMatrixEquivalent(lhs.get_value<Projective2d>().matrix(), rhs.get_value<Projective2d>().matrix());
        case TypeCategory::Projective3f:
            return EigenMatrixEquivalent(lhs.get_value<Projective3f>().matrix(), rhs.get_value<Projective3f>().matrix());
        case TypeCategory::Projective3d:
            return EigenMatrixEquivalent(lhs.get_value<Projective3d>().matrix(), rhs.get_value<Projective3d>().matrix());
        case TypeCategory::Array: {
            const VariantListView lhs_view = lhs.create_sequential_view();
            const VariantListView rhs_view = rhs.create_sequential_view();
            if (lhs_view.get_size() != rhs_view.get_size()) {
                return false;
            }
            for (std::size_t i = 0; i < lhs_view.get_size(); ++i) {
                if (!VariantValuesEquivalent(lhs_view.get_value(i), rhs_view.get_value(i))) {
                    return false;
                }
            }
            return true;
        }
        case TypeCategory::Dictionary: {
            const VariantMapView lhs_view = lhs.create_associative_view();
            const VariantMapView rhs_view = rhs.create_associative_view();
            if (lhs_view.get_size() != rhs_view.get_size()) {
                return false;
            }
            for (const auto& lhs_item : lhs_view) {
                const Variant lhs_key = UnwrapNonRefVariant(lhs_item.first);
                bool matched = false;
                for (const auto& rhs_item : rhs_view) {
                    const Variant rhs_key = UnwrapNonRefVariant(rhs_item.first);
                    if (!VariantValuesEquivalent(lhs_key, rhs_key)) {
                        continue;
                    }
                    if (lhs_view.is_key_only_type() ||
                        VariantValuesEquivalent(lhs_item.second, rhs_item.second)) {
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    return false;
                }
            }
            return true;
        }
        case TypeCategory::Compound: {
            const Instance lhs_inst(lhs);
            const Instance rhs_inst(rhs);
            const auto props = lhs_type.get_properties();
            if (props.empty()) {
                return lhs == rhs;
            }
            for (const auto& prop : props) {
                if (!VariantValuesEquivalent(prop.get_value(lhs_inst), prop.get_value(rhs_inst))) {
                    return false;
                }
            }
            return true;
        }
        default:
            return lhs == rhs;
    }
}

PropertyInfo GetNodePropertyInfo(const Property& reflected_property) {
    PropertyInfo property_info;
    if (!reflected_property.is_valid()) {
        return property_info;
    }
    const Variant metadata = reflected_property.get_metadata(PROPERTY_INFO_KEY);
    if (metadata.is_valid()) {
        property_info = metadata.get_value<PropertyInfo>();
    }
    return property_info;
}

} // namespace

class DetachedNodeOwner {
public:
    explicit DetachedNodeOwner(ObjectID id) : id_(id) {}

    ~DetachedNodeOwner() {
        auto* node = Object::PointerCastTo<Node>(ObjectDB::GetInstance(id_));
        if (node != nullptr && node->GetParent() == nullptr && !node->IsDetachedOwnedByCaller()) {
            Object::Delete(node);
        }
    }

private:
    ObjectID id_;
};

std::shared_ptr<DetachedNodeOwner> Node::RetainWhileDetached() {
    auto owner = detached_owner_.lock();
    if (!owner) {
        owner = std::make_shared<DetachedNodeOwner>(GetInstanceId());
        detached_owner_ = owner;
    }
    detached_owned_by_caller_ = false;
    return owner;
}

bool Node::IsDeletedInUndo() const {
    for (const Node* current = this; current != nullptr; current = current->parent_) {
        if (current->deleted_in_undo_) {
            return true;
        }
    }
    return false;
}

void Node::NotificationCallBack(NotificationType notification) {
    switch (notification) {

        case NotificationType::EnterTree: {
            // TODO: ERR_FAIL_COND(!ViewPort);
            ERR_FAIL_COND(!GetTree());

            GetTree()->RegisterNodeInTree(this);
        } break;

        case NotificationType::ExitTree: {
            // TODO: ERR_FAIL_COND(!ViewPort);
            ERR_FAIL_COND(!GetTree());

            GetTree()->UnregisterNodeFromTree(this);

            if (!path_cache_.IsEmpty()) {
                path_cache_ = NodePath();
            }
        } break;

        case NotificationType::PathRenamed: {
            if (!path_cache_.IsEmpty()) {
                path_cache_ = NodePath();
            }
        } break;

        case NotificationType::PreDelete: {
            deleted_in_undo_ = false;
            if (root_owner_tree_ != nullptr) {
                SceneTree* owner_tree = root_owner_tree_;
                root_owner_tree_ = nullptr;
                owner_tree->OnRootNodePreDelete(this);
            } else if (parent_) {
                parent_->RemoveChildInternal(this, true);
            } else if (tree_ != nullptr) {
                SetTree(nullptr);
            }

            // Kill children as cleanly as possible
            while (children_.size()) {
                auto* child = children_.back(); // begin from the end because its faster and more consistent with creation
                Delete(child);
            }
        } break;
    }
}

void Node::AddChildNotify(Node *child) {

}

void Node::RemoveChildNotify(Node *child) {

}

void Node::MoveChildNotify(Node *child) {

}

const std::string& Node::GetName() const {
    return name_;
}

void Node::SetNameNoCheck(const std::string &name) {
    name_ = name;
}

void Node::SetName(const std::string &p_name) {
    std::string name = ValidateNodeName(p_name);
    ERR_FAIL_COND(name.empty());

    SetNameNoCheck(name);
    if (parent_) {
        parent_->ValidateChildName(this, true);
    }

    PropagateNotification(NotificationType::PathRenamed);

    if (IsInsideTree()) {
        // TODO: Signal nodeRenamed to this node
    }
}

bool Node::IsValidExactName(const std::string& exact_name, bool allow_empty) const {
    if (exact_name.empty()) {
        return allow_empty;
    }
    // Engine-generated unique sibling names reserve '@' (e.g. "@link@1").
    // Preserve '@' when restoring exact names, while still rejecting all other
    // invalid path characters so NodePath resolution cannot be broken.
    for (const auto& invalid : invalid_node_name_characters) {
        if (invalid != "@" && exact_name.find(invalid) != std::string::npos) {
            return false;
        }
    }
    return true;
}

bool Node::RestoreExactName(const std::string& exact_name) {
    // Allow restoring an empty name only when detached (e.g. rolling back an unnamed
    // newly created node), never while parented inside a scene tree.
    if (!IsValidExactName(exact_name, parent_ == nullptr)) {
        return false;
    }
    if (name_ == exact_name) {
        return true;
    }
    if (parent_ != nullptr && !parent_->IsChildNameAvailable(this, exact_name)) {
        return false;
    }
    SetNameNoCheck(exact_name);
    PropagateNotification(NotificationType::PathRenamed);
    return true;
}

void Node::SetSemanticLabel(const std::string& semantic_label) {
    semantic_label_ = semantic_label;
}

const std::string& Node::GetSemanticLabel() const {
    return semantic_label_;
}

bool Node::IsValidStableId(std::string_view stable_id) {
    if (stable_id.empty()) {
        return true;
    }
    if (stable_id.size() > kMaxStableIdLength) {
        return false;
    }
    if (stable_id.front() == ' ' || stable_id.back() == ' ' ||
        stable_id.front() == '\t' || stable_id.back() == '\t') {
        return false;
    }
    if (stable_id.find("::") != std::string_view::npos) {
        return false;
    }
    for (const unsigned char ch : stable_id) {
        if (ch < 0x20u || ch == 0x7fu) {
            return false;
        }
    }
    return true;
}

void Node::SetStableId(const std::string& stable_id) {
    if (!IsValidStableId(stable_id)) {
        LOG_WARN("Ignoring invalid Node stable_id '{}'.", stable_id);
        return;
    }
    resolved_stable_key_override_.clear();
    stable_id_ = stable_id;
}

const std::string& Node::GetStableId() const {
    return stable_id_;
}

void Node::SetResolvedStableKeyOverride(std::string stable_key) {
    resolved_stable_key_override_ = std::move(stable_key);
}

void Node::ValidateChildName(Node* child, bool force_human_readable) {
    /* Make sure the name is unique */

    if (force_human_readable) {
        // This approach to autoset node names is human-readable but very slow

        std::string name = child->name_;
        GenerateSerialChildName(child, name);
        child->name_ = name;
    } else {
        //This approach to autoset node names is fast but not as readable
        // It's the default and reserves the '@' character for unique names.

        bool unique = true;

        if (child->name_ == "") {
            // new unique name must be assigned
            unique = false;
        } else {
            // check if exists
            for (const auto & ith_child : children_) {
                if (ith_child == child)
                    continue;
                if (ith_child->name_ == child->name_) {
                    unique = false;
                    break;
                }
            }
        }

        if (!unique) {
            std::unordered_set<std::string> existing_names;
            existing_names.reserve(children_.size());
            for (const auto& ith_child : children_) {
                if (ith_child != child) {
                    existing_names.insert(ith_child->name_);
                }
            }
            child->name_ = ResolveFastUniqueChildName(child->GetName(), existing_names, children_.size());
        }
    }
}

std::string Node::ValidateNodeName(const std::string &p_name) const {
    std::string name = p_name;
    for (const auto & c : invalid_node_name_characters) {
        name = ReplaceAll(name, c, "");
    }

    return name;
}

std::string IncreaseNumericString(const std::string &s) {
    std::string res = s;
    bool carry = res.length() > 0;

    for (int i = res.length() - 1; i >= 0; i --) {
        if (!carry) {
            break;
        }
        char n = s[i];
        if (n == '9') {
            res[i] = '0';
        } else {
            res[i] = s[i] + 1;
            carry = false;
        }
    }

    if (carry) {
        res = "1" + res;
    }

    return res;
}

void Node::GenerateSerialChildName(const Node *child, std::string &name) const {
    if (name.empty()) {
        // No name and a new name is needed, create one.
        name = child->GetClassStringName().data();
    }

    // Quickly test if proposed name exists
    bool exists = false;
    for (const auto & c : children_) {
        if (c == child) continue; // Exclude self in renaming if it's already a child

        if (c->name_ == name) {
            exists = true;
            break;
        }
    }

    if (!exists) {
        return; // If it does not exist, it does not need validation
    }

    // Extract trailing number
    std::string name_string = name;
    std::string nums;
    for (const auto & i : std::ranges::reverse_view(name_string)) {
        if (isdigit(i)) {
            nums = i + nums;
        } else {
            break;
        }
    }

    // Extract base name
    name_string = name_string.substr(0, name_string.length() - nums.length());

    for (;;) {
        std::string attempt = name_string + nums;
        exists = false;

        for (const auto & i : children_) {
            if (i == child) continue;
            if (i->name_ == attempt) {
                exists = true;
                break;
            }
        }

        if (!exists) {
            name = attempt;
            return;
        } else {
            if (nums.length() == 0) {
                // Name was undecorated to skip to 2 for a more natural result
                nums = "2";
            } else {
                nums = IncreaseNumericString(nums);
            }
        }
    }
}

void Node::AddChildNoCheck(Node *child, const std::string &name) {
    child->name_ = name;
    children_.push_back(child);
    child->parent_ = this;
    child->detached_owned_by_caller_ = false;

    if (tree_) {
        child->SetTree(tree_);
    }

    AddChildNotify(child);
    child->PropagateNotification(NotificationType::Parented);
}

void Node::AddChild(Node *child, bool force_readable_name) {
    AttachChild(child, force_readable_name, {});
}

bool Node::AttachChild(Node* child, bool force_readable_name, const std::string& exact_name) {
    ERR_FAIL_NULL_V(child, false);
    ERR_FAIL_COND_V_MSG(IsDeletedInUndo(), false,
                      fmt::format("Can't add child '{}' to deleted-in-undo parent '{}'.",
                                  child->GetName(), GetName()));
    ERR_FAIL_COND_V_MSG(child->IsDeletedInUndo(), false,
                      fmt::format("Can't add deleted-in-undo child '{}' to '{}'.",
                                  child->GetName(), GetName()));
    ERR_FAIL_COND_V_MSG(child == this, false, fmt::format("Can't add child '{}' to itself.", child->GetName()));
    ERR_FAIL_COND_V_MSG(child->parent_ != nullptr, false,
                      fmt::format("Can't add child '{}' to '{}', already has a parent '{}'.",
                                  child->GetName(), GetName(), child->parent_->GetName()));
    ERR_FAIL_COND_V_MSG(child->root_owner_tree_ != nullptr, false,
                      fmt::format("Can't add SceneTree root '{}' as a child of '{}'.",
                                  child->GetName(), GetName()));
    ERR_FAIL_COND_V_MSG(child->IsAncestorOf(this), false,
                      fmt::format("Can't add ancestor '{}' as child of '{}'.",
                                  child->GetName(), GetName()));

    if (exact_name.empty()) {
        ValidateChildName(child, force_readable_name);
        AddChildNoCheck(child, child->name_);
    } else {
        ERR_FAIL_COND_V_MSG(!IsValidExactName(exact_name, false), false,
                           fmt::format("Can't restore child '{}': name contains invalid path characters.",
                                       exact_name));
        ERR_FAIL_COND_V_MSG(!IsChildNameAvailable(child, exact_name), false,
                           fmt::format("Can't restore child '{}': parent '{}' already has that name.",
                                       exact_name, GetName()));
        AddChildNoCheck(child, exact_name);
    }
    return true;
}

void Node::AddSibling(Node *sibling, bool force_readable_name) {
    ERR_FAIL_NULL(sibling);
    ERR_FAIL_NULL(parent_);
    ERR_FAIL_COND_MSG(IsDeletedInUndo(),
                      fmt::format("Can't add sibling '{}' next to deleted-in-undo node '{}'.",
                                  sibling->GetName(), GetName()));
    ERR_FAIL_COND_MSG(sibling->IsDeletedInUndo(),
                      fmt::format("Can't add deleted-in-undo sibling '{}' next to '{}'.",
                                  sibling->GetName(), GetName()));
    ERR_FAIL_COND_MSG(sibling == this, fmt::format("Can't add sibling '%s' to itself.", sibling->GetName()));

    parent_->AddChild(sibling, force_readable_name);
    parent_->MoveChild(sibling, GetIndex() + 1);
}

void Node::RemoveChild(Node *child) {
    RemoveChildInternal(child, false);
}

void Node::RemoveChildInternal(Node *child, bool allow_deleted_in_undo) {
    ERR_FAIL_NULL(child);
    if (!allow_deleted_in_undo) {
        ERR_FAIL_COND_MSG(IsDeletedInUndo(),
                          fmt::format("Cannot remove child '{}' from deleted-in-undo parent '{}'.",
                                      child->GetName(), GetName()));
        ERR_FAIL_COND_MSG(child->IsDeletedInUndo(),
                          fmt::format("Cannot remove deleted-in-undo child '{}' from '{}'.",
                                      child->GetName(), GetName()));
    }

    auto it = std::find(children_.begin(), children_.end(), child);
    ERR_FAIL_COND_MSG(it == children_.end(),
                      fmt::format("Cannot remove child '%s' as it is not a child of this node.", child->GetName()));

    child->SetTree(nullptr);
    RemoveChildNotify(child);

    children_.erase(std::remove(children_.begin(), children_.end(), child), children_.end());

    child->parent_ = nullptr;
    child->detached_owned_by_caller_ = true;
    child->PropagateNotification(NotificationType::Unparented);
    if (inside_tree_) {
        child->PropagateAfterExitTree();
    }
}

std::size_t Node::GetChildCount() const {
    return children_.size();
}

Node* Node::GetChild(int index) const {
    ERR_FAIL_INDEX_V(index, children_.size(), nullptr);
    return children_[index];
}

bool Node::IsChildNameAvailable(const Node* child, const std::string& name) const {
    return std::none_of(children_.begin(), children_.end(), [&](const Node* sibling) {
        return sibling != child && sibling->name_ == name;
    });
}

Node* Node::GetNodeOrNull(const NodePath &path) const {
    if (path.IsEmpty()) return nullptr;

    ERR_FAIL_COND_V_MSG(!inside_tree_ && path.IsAbsolute(), nullptr,
                      "Can't use GetNode() with absolute paths from outside the active scene tree");

    const std::vector<std::string> names = path.GetNames();
    if (names.empty()) {
        return nullptr;
    }

    Node *current = nullptr;
    std::size_t start_index = 0;
    if (!path.IsAbsolute()) {
        current = const_cast<Node *>(this);
    } else {
        Node *root = const_cast<Node *>(this);
        while (root->parent_) {
            root = root->parent_;
        }
        if (root->name_ != names[0]) {
            return nullptr;
        }
        current = root;
        start_index = 1;
    }

    for (std::size_t i = start_index; i < names.size(); ++i) {
        const std::string &name = names[i];
        if (name == ".") {
            continue;
        }
        if (name == "..") {
            current = current->parent_;
            if (current == nullptr) {
                return nullptr;
            }
            continue;
        }

        auto it = std::find_if(current->children_.begin(), current->children_.end(),
                               [&](const Node *child) { return child->name_ == name; });
        if (it == current->children_.end()) {
            return nullptr;
        }
        current = *it;
    }

    return current;
}

Node* Node::GetNode(const NodePath &path) const {
    Node *node = GetNodeOrNull(path);

    if (node == nullptr) [[unlikely]] {
        std::string desc;
        if (IsInsideTree()) {
            desc = GetPath().operator std::string();
        } else {
            desc = GetName();
            if (desc.empty()) {
                desc = GetClassStringName();
            }
        }

        if (path.IsAbsolute()) {
            ERR_FAIL_V_MSG(nullptr,
                           fmt::format("Node not found: {} (absolute path attempted from {}).", path, desc));
        } else {
            ERR_FAIL_V_MSG(nullptr,
                           fmt::format("Node not found: {} (relative to {}).", path, desc));
        }
    }

    return node;
}

void Node::SetTree(SceneTree *tree) {
    SceneTree *tree_changed_a = nullptr;
    SceneTree *tree_changed_b = nullptr;

    if (tree_) {
        PropagateExitTree();
        tree_changed_a = tree_;
    }
    tree_ = tree;

    if (tree_) {
        PropagateEnterTree();
        if (!parent_) {
            PropagateReady();
        }
        tree_changed_b = tree_;
    }

    if (tree_changed_a) {
//        Q_EMIT tree_changed_a->treeChanged();
    }
    if (tree_changed_b) {
//        Q_EMIT tree_changed_b->treeChanged();
    }
}

bool Node::HasNode(const NodePath &path) const {
    return GetNodeOrNull(path) != nullptr;
}

void Node::Reparent(Node *parent) {
    ReparentInternal(parent, {});
}

bool Node::ReparentInternal(Node* parent, const std::string& exact_name) {
    ERR_FAIL_NULL_V(parent, false);
    ERR_FAIL_NULL_V_MSG(parent_, false, "Node needs a parent to be reparented.");
    ERR_FAIL_COND_V_MSG(IsDeletedInUndo(), false,
                      fmt::format("Can't reparent deleted-in-undo node '{}' to '{}'.",
                                  GetName(), parent->GetName()));
    ERR_FAIL_COND_V_MSG(parent->IsDeletedInUndo(), false,
                      fmt::format("Can't reparent node '{}' to deleted-in-undo parent '{}'.",
                                  GetName(), parent->GetName()));
    ERR_FAIL_COND_V_MSG(parent == this, false, fmt::format("Can't reparent node '{}' to itself.", GetName()));
    ERR_FAIL_COND_V_MSG(IsAncestorOf(parent), false,
                      fmt::format("Can't reparent node '{}' to its descendant '{}'.",
                                  GetName(), parent->GetName()));

    if (!exact_name.empty()) {
        // Validate everything before detaching so a rejected restore never orphans this node.
        ERR_FAIL_COND_V_MSG(!IsValidExactName(exact_name, false), false,
                           fmt::format("Can't restore child '{}': name contains invalid path characters.",
                                       exact_name));
        ERR_FAIL_COND_V_MSG(!parent->IsChildNameAvailable(this, exact_name), false,
                           fmt::format("Can't restore child '{}': parent '{}' already has that name.",
                                       exact_name, parent->GetName()));
    }
    if (parent == parent_) {
        return exact_name.empty() || RestoreExactName(exact_name);
    }

    parent_->RemoveChild(this);
    return parent->AttachChild(this, false, exact_name);
}

Node* Node::GetParent() const {
    return parent_;
}

bool Node::IsAncestorOf(const Node *node) const {
    ERR_FAIL_NULL_V(node, false);
    Node *p = node->parent_;
    while (p) {
        if (p == this) {
            return true;
        }
        p = p->parent_;
    }

    return false;
}

NodePath Node::GetPath() const {
    ERR_FAIL_COND_V_MSG(!IsInsideTree(), NodePath(), "Cannot get path of this node as it is not in a scene tree.");

    if (!path_cache_.IsEmpty()) {
        return path_cache_;
    }

    const Node *n = this;
    std::vector<std::string> path;
    while (n) {
        path.push_back(n->GetName());
        n = n->parent_;
    }
    std::reverse(path.begin(), path.end());
    path_cache_ = NodePath(path, true);

    return path_cache_;
}

NodePath Node::GetPathTo(const Node *node) const {
    ERR_FAIL_NULL_V(node, NodePath());

    if (this == node) return NodePath(".");

    const Node *common_parent = FindCommonParentWith(node);
    ERR_FAIL_COND_V(!common_parent, NodePath());

    std::vector<std::string> path;
    std::string up = std::string("..");
    const Node *n = node;
    while (n != common_parent) {
        path.push_back(n->GetName());
        n = n->parent_;
    }
    n = this;
    while (n != common_parent) {
        path.push_back(up);
        n = n->parent_;
    }
    std::reverse(path.begin(), path.end());

    return {path, false};
}

Node* Node::FindCommonParentWith(const Node *node) const {
    if (node == this) {
        return const_cast<Node *>(node);
    }

    std::unordered_set<const Node *> visited;
    const Node *n = this;
    while (n) {
        visited.insert(n);
        n = n->parent_;
    }

    const Node *common_parent = node;
    while (common_parent) {
        if (visited.find(common_parent) != visited.end()) {
            break;
        }
        common_parent = common_parent->parent_;
    }

    if (!common_parent) {
        return nullptr;
    }

    return const_cast<Node *>(common_parent);
}

void Node::PrintTreePretty() {
    PrintTreePretty("", true);
}

void Node::PrintTree() {
    PrintTree(this);
}

void Node::PrintTreePretty(const std::string &prefix, bool last) {
    std::string new_prefix = last ? std::string(" ┖╴ ") : std::string(" ┠╴ ");
    std::cout << prefix << new_prefix << GetName() << std::endl;
    for (const auto & child : children_) {
        new_prefix = last ? std::string("   ") : std::string(" ┃ ");
        child->PrintTreePretty(prefix + new_prefix, child == children_.back());
    }
}

void Node::PrintTree(const Node *node) {
    std::cout << node->GetPathTo(this).operator std::string() << std::endl;
    for (const auto & child : children_) {
        child->PrintTree(node);
    }
}

void Node::PropagateNotification(NotificationType p_notification) {
    Notification(p_notification);

    for (const auto & child : children_) {
        child->PropagateNotification(p_notification);
    }
}

void Node::PropagateReverseNotification(NotificationType p_notification) {
    for (int i = children_.size() - 1; i >= 0; --i) {
        children_[i]->PropagateReverseNotification(p_notification);
    }

    Notification(p_notification, true);
}

void Node::PropagateReady() {
    for (const auto & child : children_) {
        child->PropagateReady();
    }

    Notification(NotificationType::Ready);

    // TODO: Signal ready to SceneStringNames
}

void Node::PropagateEnterTree() {
    // This needs to happen to all children before any EnterTree

    if (parent_) {
        tree_ = parent_->tree_;
    }

    // TODO: Set ViewPort

    inside_tree_ = true;

    Notification(NotificationType::EnterTree);

    // TODO: Signal enter tree to SceneStringNames
//    Q_EMIT tree_->nodeAdded(this);

    for (const auto & child : children_) {
        if (!child->IsInsideTree()) {
            child->PropagateEnterTree();
        }
    }
}

void Node::PropagateExitTree() {
    for (int i = children_.size() - 1; i >= 0; --i) {
        children_[i]->PropagateExitTree();
    }

    // TODO: Signal exit tree to SceneStringNames

    Notification(NotificationType::ExitTree, true);
    if (tree_) {
//        Q_EMIT tree_->nodeRemoved(this);
    }

    if (parent_) {
        // TODO: parent signal exit tree
    }

    // TODO: clear viewport

    if (tree_) {
//        Q_EMIT tree_->treeChanged();
    }

    inside_tree_ = false;
    tree_ = nullptr;
}

void Node::PropagateAfterExitTree() {
    for (int i = children_.size() - 1; i >= 0; --i) {
        children_[i]->PropagateAfterExitTree();
    }

    // TODO: Signal TreeExited tree to SceneStringNames
}

void Node::MoveChild(Node *child, int index) {
    ERR_FAIL_NULL(child);
    ERR_FAIL_COND_MSG(IsDeletedInUndo(),
                      fmt::format("Can't reorder children of deleted-in-undo parent '{}'.", GetName()));
    ERR_FAIL_COND_MSG(child->parent_ != this, "Moving child is not a child of this node.");
    ERR_FAIL_INDEX_MSG(index, children_.size(), fmt::format("Invalid new child index {}.", index));

    auto old_index = child->GetIndex();

    if (old_index > index) {
        auto move_from = children_.rend() - old_index - 1;
        auto move_to = children_.rend() - index;
        // right rotate elements from index to old_index
        std::rotate(move_from, children_.rend() - old_index, move_to);
        if (tree_ != nullptr) {
            tree_->OnNodeTreeOrderChanged();
        }
        for (auto i = move_from; i != move_to; ++ i) {
            (*i)->Notification(NotificationType::MovedInParent);
        }
    } else {
        auto move_from = children_.begin() + old_index;
        auto move_to = children_.begin() + index + 1;
        // left rotate elements from old_index to index
        std::rotate(move_from, children_.begin() + old_index + 1, move_to);
        if (tree_ != nullptr) {
            tree_->OnNodeTreeOrderChanged();
        }
        for (auto i = move_from; i != move_to; ++ i) {
            (*i)->Notification(NotificationType::MovedInParent);
        }
    }

    MoveChildNotify(child);
}

std::vector<Node *>::iterator Node::GetIterator() const {
    ERR_FAIL_NULL_V(parent_, std::vector<Node *>::iterator());

    return std::find(parent_->children_.begin(), parent_->children_.end(), this);
}

int Node::GetIndex() const {
    auto it = GetIterator();
    ERR_FAIL_COND_V(it == std::vector<Node *>::iterator(), -1);

    return static_cast<int>(it - parent_->children_.begin());
}

Node::~Node() {
    if (root_owner_tree_ != nullptr) {
        SceneTree* owner_tree = root_owner_tree_;
        root_owner_tree_ = nullptr;
        owner_tree->OnRootNodeDestroyed(this);
    }
    ERR_FAIL_COND(parent_);
    ERR_FAIL_COND(!children_.empty());
    ERR_FAIL_COND(indexed_in_tree_);
}

bool Node::IsValidGroupName(std::string_view group) {
    static_assert(kMaxGroupNameLength == kSceneDocumentMaxGroupNameLength,
                  "Node::kMaxGroupNameLength must match kSceneDocumentMaxGroupNameLength");
    return IsValidSceneDocumentGroupName(group);
}

bool Node::CanonicalizeGroupNames(
        const std::vector<std::string>& input,
        std::vector<std::string>* out_canonical,
        std::string* out_error) {
    std::vector<std::string> normalized;
    normalized.reserve(input.size());
    for (const std::string& name : input) {
        if (!IsValidGroupName(name)) {
            if (out_error != nullptr) {
                *out_error = fmt::format("Invalid node group name '{}'.", name);
            }
            return false;
        }
        normalized.push_back(name);
    }
    std::sort(normalized.begin(), normalized.end());
    normalized.erase(std::unique(normalized.begin(), normalized.end()), normalized.end());
    if (out_canonical != nullptr) {
        *out_canonical = std::move(normalized);
    }
    return true;
}

bool Node::AddToGroup(std::string_view group, bool persistent) {
    if (!IsValidGroupName(group)) {
        ERR_FAIL_V_MSG(false, fmt::format("Invalid node group name '{}'.", group));
    }
    if (groups_ == nullptr) {
        groups_ = std::make_unique<GroupStorage>();
    }
    auto& entries = groups_->entries;
    const auto it = std::lower_bound(
            entries.begin(),
            entries.end(),
            group,
            [](const NodeGroupInfo& entry, std::string_view target) {
                return entry.name < target;
            });
    if (it != entries.end() && it->name == group) {
        if (persistent) {
            it->persistent = true;
        } else {
            it->runtime = true;
        }
        return true;
    }

    const auto inserted = entries.insert(
            it,
            NodeGroupInfo{std::string(group), persistent, !persistent});
    if (indexed_in_tree_ && tree_ != nullptr) {
        tree_->RegisterNodeInGroup(this, inserted->name);
    }
    return true;
}

bool Node::RemoveFromGroup(std::string_view group) {
    if (groups_ == nullptr || group.empty()) {
        return false;
    }
    auto& entries = groups_->entries;
    const auto it = std::lower_bound(
            entries.begin(),
            entries.end(),
            group,
            [](const NodeGroupInfo& entry, std::string_view target) {
                return entry.name < target;
            });
    if (it == entries.end() || it->name != group) {
        return false;
    }

    const std::string removed_name = std::move(it->name);
    entries.erase(it);
    if (entries.empty()) {
        groups_.reset();
    }
    if (indexed_in_tree_ && tree_ != nullptr) {
        tree_->UnregisterNodeFromGroup(this, removed_name);
    }
    return true;
}

bool Node::IsInGroup(std::string_view group) const {
    if (groups_ == nullptr || group.empty()) {
        return false;
    }
    const auto& entries = groups_->entries;
    const auto it = std::lower_bound(
            entries.begin(),
            entries.end(),
            group,
            [](const NodeGroupInfo& entry, std::string_view target) {
                return entry.name < target;
            });
    return it != entries.end() && it->name == group;
}

bool Node::IsInPersistentGroup(std::string_view group) const {
    if (groups_ == nullptr || group.empty()) {
        return false;
    }
    const auto& entries = groups_->entries;
    const auto it = std::lower_bound(
            entries.begin(),
            entries.end(),
            group,
            [](const NodeGroupInfo& entry, std::string_view target) {
                return entry.name < target;
            });
    return it != entries.end() && it->name == group && it->persistent;
}

bool Node::IsInRuntimeGroup(std::string_view group) const {
    if (groups_ == nullptr || group.empty()) {
        return false;
    }
    const auto& entries = groups_->entries;
    const auto it = std::lower_bound(
            entries.begin(),
            entries.end(),
            group,
            [](const NodeGroupInfo& entry, std::string_view target) {
                return entry.name < target;
            });
    return it != entries.end() && it->name == group && it->runtime;
}

std::vector<std::string> Node::GetGroups() const {
    if (groups_ == nullptr) {
        return {};
    }
    std::vector<std::string> names;
    names.reserve(groups_->entries.size());
    for (const NodeGroupInfo& entry : groups_->entries) {
        names.push_back(entry.name);
    }
    return names;
}

std::vector<std::string> Node::GetPersistentGroups() const {
    if (groups_ == nullptr) {
        return {};
    }
    std::vector<std::string> names;
    names.reserve(groups_->entries.size());
    for (const NodeGroupInfo& entry : groups_->entries) {
        if (entry.persistent) {
            names.push_back(entry.name);
        }
    }
    return names;
}

std::vector<NodeGroupInfo> Node::GetGroupInfos() const {
    if (groups_ == nullptr) {
        return {};
    }
    return groups_->entries;
}

bool Node::SetPersistentGroups(const std::vector<std::string>& groups) {
    std::vector<std::string> canonical;
    std::string error;
    if (!CanonicalizeGroupNames(groups, &canonical, &error)) {
        ERR_FAIL_V_MSG(false, error);
    }

    std::vector<NodeGroupInfo> merged;
    std::vector<std::string> added_to_tree;
    std::vector<std::string> removed_from_tree;

    const std::size_t old_count = groups_ != nullptr ? groups_->entries.size() : 0;
    merged.reserve(old_count + canonical.size());

    std::size_t old_idx = 0;
    std::size_t new_idx = 0;
    while (old_idx < old_count || new_idx < canonical.size()) {
        if (old_idx < old_count &&
            (new_idx == canonical.size() || groups_->entries[old_idx].name < canonical[new_idx])) {
            const NodeGroupInfo& old_entry = groups_->entries[old_idx++];
            if (old_entry.runtime) {
                merged.push_back(NodeGroupInfo{old_entry.name, false, true});
            } else {
                removed_from_tree.push_back(old_entry.name);
            }
        } else if (new_idx < canonical.size() &&
                   (old_idx == old_count || canonical[new_idx] < groups_->entries[old_idx].name)) {
            const std::string& added_name = canonical[new_idx++];
            merged.push_back(NodeGroupInfo{added_name, true, false});
            added_to_tree.push_back(added_name);
        } else {
            const NodeGroupInfo& old_entry = groups_->entries[old_idx++];
            ++new_idx;
            merged.push_back(NodeGroupInfo{old_entry.name, true, old_entry.runtime});
        }
    }

    if (merged.empty()) {
        groups_.reset();
    } else {
        if (groups_ == nullptr) {
            groups_ = std::make_unique<GroupStorage>();
        }
        groups_->entries = std::move(merged);
    }

    if (indexed_in_tree_ && tree_ != nullptr) {
        for (const std::string& name : removed_from_tree) {
            tree_->UnregisterNodeFromGroup(this, name);
        }
        for (const std::string& name : added_to_tree) {
            tree_->RegisterNodeInGroup(this, name);
        }
    }
    return true;
}

std::vector<Node*> Node::FindNodesInGroup(std::string_view group) const {
    if (group.empty()) {
        return {};
    }
    if (indexed_in_tree_ && tree_ != nullptr) {
        return tree_->GetNodesInGroup(group, this);
    }

    std::vector<Node*> result;
    std::vector<Node*> stack;
    stack.reserve(32);
    stack.push_back(const_cast<Node*>(this));
    while (!stack.empty()) {
        Node* current = stack.back();
        stack.pop_back();
        if (current->IsInGroup(group)) {
            result.push_back(current);
        }
        for (std::size_t i = current->children_.size(); i > 0; --i) {
            if (Node* child = current->children_[i - 1]) {
                stack.push_back(child);
            }
        }
    }
    return result;
}

std::vector<Node*> Node::FindNodesByType(
        const Type& type,
        NodeTypeMatchMode match_mode) const {
    if (!type.is_valid()) {
        return {};
    }
    if (indexed_in_tree_ && tree_ != nullptr) {
        return tree_->GetNodesByType(type, this, match_mode);
    }

    const Type node_base = Type::get<Node>();
    if (type != node_base && !type.is_derived_from(node_base)) {
        return {};
    }

    std::vector<Node*> result;
    std::vector<Node*> stack;
    stack.reserve(32);
    stack.push_back(const_cast<Node*>(this));
    while (!stack.empty()) {
        Node* current = stack.back();
        stack.pop_back();
        const Type current_type = current->GetType();
        const bool matched = (match_mode == NodeTypeMatchMode::ExactOnly)
                                     ? (current_type == type)
                                     : (current_type == type || current_type.is_derived_from(type));
        if (matched) {
            result.push_back(current);
        }
        for (std::size_t i = current->children_.size(); i > 0; --i) {
            if (Node* child = current->children_[i - 1]) {
                stack.push_back(child);
            }
        }
    }
    return result;
}

std::vector<Node*> Node::FindNodesByType(
        std::string_view type_name,
        NodeTypeMatchMode match_mode) const {
    if (type_name.empty()) {
        return {};
    }
    const Type resolved = Type::get_by_name(rttr::string_view(type_name.data(), type_name.size()));
    return FindNodesByType(resolved, match_mode);
}

void Node::SetProcess(bool process) {
    // TODO
}

double Node::GetProcessDeltaTime() const {
    if (tree_) {
        return tree_->GetProcessTime();
    } else {
        return 0;
    }
}

bool Node::IsProcessing() const {
    // TODO
    return false;
}

void Node::SetPhysicsProcess(bool process) {
    // TODO
}

double Node::GetPhysicsProcessDeltaTime() const {
    if (tree_) {
        return tree_->GetPhysicsProcessTime();
    } else {
        return 0;
    }
}

bool Node::IsPhysicsProcessing() const {
    // TODO
    return false;
}

void Node::IncrementDescendantInheritedDepth(Node* root) {
    if (root == nullptr) {
        return;
    }
    for (std::size_t i = 0; i < root->GetChildCount(); ++i) {
        Node* child = root->GetChild(static_cast<int>(i));
        if (child == nullptr) {
            continue;
        }
        ++child->inherited_instance_depth_;
        IncrementDescendantInheritedDepth(child);
    }
}

void Node::DecrementOwnedInheritedDepth(Node* root, std::uint32_t base_depth) {
    if (root == nullptr) {
        return;
    }
    for (std::size_t i = 0; i < root->GetChildCount(); ++i) {
        Node* child = root->GetChild(static_cast<int>(i));
        if (child == nullptr || child->inherited_instance_depth_ <= base_depth) {
            // Reached a local child root added after this instance was bound; stop so its
            // own local/nested ownership remains untouched.
            continue;
        }
        --child->inherited_instance_depth_;
        DecrementOwnedInheritedDepth(child, base_depth);
    }
}

void Node::BindInstantiatedSceneInstance(const Ref<PackedScene>& scene) {
    const bool had_instance = scene_instance_.IsValid();
    scene_instance_ = scene;
    scene_instance_overrides_.reset();
    scene_instance_unresolved_attachments_.reset();
    if (had_instance) {
        DecrementOwnedInheritedDepth(this, inherited_instance_depth_);
    }
    if (scene_instance_.IsValid()) {
        IncrementDescendantInheritedDepth(this);
    }
}

void Node::SetSceneInstance(const Ref<PackedScene>& scene) {
    if (scene_instance_.Get() == scene.Get()) {
        return;
    }
    BindInstantiatedSceneInstance(scene);
}

void Node::ReplaceSceneInstancePreservingOverrides(const Ref<PackedScene>& scene) {
    if (!scene.IsValid()) {
        BindInstantiatedSceneInstance({});
        return;
    }
    const bool had_instance = scene_instance_.IsValid();
    scene_instance_ = scene;
    if (!had_instance) {
        IncrementDescendantInheritedDepth(this);
    }
}

Ref<PackedScene> Node::GetSceneInstance() const {
    return scene_instance_;
}

bool Node::IsInheritedFromSceneInstance() const {
    return inherited_instance_depth_ > 0;
}

std::string Node::NormalizeSerializedNodeName(const std::string& raw_name) {
    if (raw_name.empty()) {
        return {};
    }
    static const char* const kInvalidChars[] = {".", ":", "@", "/", "\\", " "};
    bool valid_exact = true;
    for (const char* invalid : kInvalidChars) {
        if (invalid[0] != '@' && raw_name.find(invalid) != std::string::npos) {
            valid_exact = false;
            break;
        }
    }
    if (valid_exact) {
        return raw_name;
    }
    std::string sanitized = raw_name;
    for (const char* invalid : kInvalidChars) {
        sanitized = ReplaceAll(sanitized, invalid, "");
    }
    return sanitized;
}

std::string Node::ResolveFastUniqueChildName(
        const std::string& candidate_name,
        const std::unordered_set<std::string>& existing_names,
        std::size_t child_count) {
    if (!candidate_name.empty() && !existing_names.contains(candidate_name)) {
        return candidate_name;
    }
    for (std::size_t suffix = child_count; ; ++suffix) {
        std::string attempt = "@" + candidate_name + "@" + std::to_string(suffix);
        if (!existing_names.contains(attempt)) {
            return attempt;
        }
    }
}

const Node* Node::FindOutermostSceneInstance(const Node* node, const Node* scene_root) {
    if (node == nullptr) {
        return nullptr;
    }

    const Node* outermost = nullptr;
    bool reached_scene_root = (scene_root == nullptr);
    for (const Node* current = node; current != nullptr; current = current->parent_) {
        if (current->scene_instance_.IsValid()) {
            outermost = current;
        }
        if (current == scene_root) {
            reached_scene_root = true;
            break;
        }
    }

    if (!reached_scene_root) {
        return nullptr;
    }

    return outermost;
}

Node* Node::FindOutermostSceneInstance(Node* node, const Node* scene_root) {
    return const_cast<Node*>(
            FindOutermostSceneInstance(static_cast<const Node*>(node), scene_root));
}

const Node* Node::FindOwningSceneInstance(const Node* node, const Node* scene_root) {
    if (node == nullptr) {
        return nullptr;
    }
    if (scene_root != nullptr && node != scene_root && !scene_root->IsAncestorOf(node)) {
        return nullptr;
    }
    if (node->inherited_instance_depth_ == 0) {
        return node->scene_instance_.IsValid() ? node : nullptr;
    }
    if (node == scene_root) {
        return nullptr;
    }
    for (const Node* current = node->parent_; current != nullptr; current = current->parent_) {
        if (current->inherited_instance_depth_ == 0) {
            return current->scene_instance_.IsValid() ? current : nullptr;
        }
        if (current == scene_root) {
            break;
        }
    }
    return nullptr;
}

Node* Node::FindOwningSceneInstance(Node* node, const Node* scene_root) {
    return const_cast<Node*>(
            FindOwningSceneInstance(static_cast<const Node*>(node), scene_root));
}

const Node* Node::FindEnclosingSceneInstance(const Node* node, const Node* scene_root) {
    if (node == nullptr || node == scene_root) {
        return nullptr;
    }
    if (scene_root != nullptr && !scene_root->IsAncestorOf(node)) {
        return nullptr;
    }
    for (const Node* current = node->parent_; current != nullptr; current = current->parent_) {
        if (current->scene_instance_.IsValid()) {
            return current;
        }
        if (current == scene_root) {
            break;
        }
    }
    return nullptr;
}

Node* Node::FindEnclosingSceneInstance(Node* node, const Node* scene_root) {
    return const_cast<Node*>(
            FindEnclosingSceneInstance(static_cast<const Node*>(node), scene_root));
}

bool Node::IsInsideSceneInstance(const Node* node, const Node* scene_root) {
    return FindOutermostSceneInstance(node, scene_root) != nullptr;
}

bool Node::IsInheritedSceneInstanceNode(const Node* node, const Node* scene_root) {
    const Node* owner = FindOwningSceneInstance(node, scene_root);
    return owner != nullptr && owner != node;
}

bool Node::IsLocalChildInsideSceneInstance(const Node* node, const Node* scene_root) {
    return node != nullptr &&
           !IsInheritedSceneInstanceNode(node, scene_root) &&
           FindEnclosingSceneInstance(node, scene_root) != nullptr;
}

bool Node::CanFlattenSceneInstance(const Node* node,
                                   const Node* scene_root,
                                   std::string* out_reason) {
    auto set_reason = [out_reason](std::string reason) {
        if (out_reason != nullptr) {
            *out_reason = std::move(reason);
        }
    };
    if (node == nullptr || node->IsDeletedInUndo()) {
        set_reason("Node is null or deleted.");
        return false;
    }
    if (scene_root != nullptr && node != scene_root && !scene_root->IsAncestorOf(node)) {
        set_reason("Node is outside the active scene root.");
        return false;
    }
    if (!node->scene_instance_.IsValid()) {
        set_reason("Node is not a scene instance.");
        return false;
    }
    if (node->inherited_instance_depth_ > 0 || IsInheritedSceneInstanceNode(node, scene_root)) {
        set_reason("Cannot flatten an inherited nested scene instance directly; flatten its owning scene instance first.");
        return false;
    }
    if (out_reason != nullptr) {
        out_reason->clear();
    }
    return true;
}

FlattenSceneInstancePreview Node::InspectFlattenSceneInstance(const Node* instance_root) {
    FlattenSceneInstancePreview preview;
    if (!CanFlattenSceneInstance(instance_root)) {
        return preview;
    }

    auto count_local_instances = [&](const Node* local_node, auto&& self_ref) -> void {
        if (local_node == nullptr) {
            return;
        }
        if (local_node->scene_instance_.IsValid() && local_node->inherited_instance_depth_ == 0) {
            ++preview.preserved_local_instance_count;
            // Local nested instance owns its own inherited subtree; keep scanning for deeper local children.
        }
        for (std::size_t i = 0; i < local_node->GetChildCount(); ++i) {
            self_ref(local_node->GetChild(static_cast<int>(i)), self_ref);
        }
    };

    auto visit_owned = [&](const Node* current, bool is_root, auto&& self_ref) -> void {
        if (current == nullptr) {
            return;
        }
        ++preview.flattened_node_count;
        if (!is_root && current->scene_instance_.IsValid()) {
            ++preview.flattened_nested_instance_count;
        }
        if (current->scene_instance_.IsValid()) {
            for (const auto& entry : current->GetPropertyOverrides()) {
                if (entry.status == PropertyOverrideStatus::Unresolved) {
                    ++preview.discarded_unresolved_overrides;
                } else if (entry.status == PropertyOverrideStatus::Rejected) {
                    ++preview.discarded_rejected_overrides;
                }
            }
            preview.discarded_unresolved_attachments += current->GetUnresolvedInstanceAttachments().size();
        }
        for (std::size_t i = 0; i < current->GetChildCount(); ++i) {
            const Node* child = current->GetChild(static_cast<int>(i));
            if (child == nullptr) {
                continue;
            }
            if (child->inherited_instance_depth_ > 0) {
                self_ref(child, false, self_ref);
            } else {
                ++preview.preserved_local_child_count;
                count_local_instances(child, count_local_instances);
            }
        }
    };

    visit_owned(instance_root, true, visit_owned);
    return preview;
}

bool Node::CaptureFlattenSnapshots(std::vector<FlattenNodeSnapshot>* out_snapshots) const {
    if (out_snapshots == nullptr || !CanFlattenSceneInstance(this)) {
        return false;
    }
    out_snapshots->clear();

    auto capture = [&](const Node* current, bool is_root, auto&& self_ref) -> void {
        if (current == nullptr) {
            return;
        }
        FlattenNodeSnapshot snap;
        snap.node_id = current->GetInstanceId();
        snap.parent_id = (!is_root && current->GetParent() != nullptr)
                                 ? current->GetParent()->GetInstanceId()
                                 : ObjectID{};
        snap.node_name = current->GetName();
        snap.inherited_instance_depth = current->inherited_instance_depth_;
        snap.scene_instance = current->scene_instance_;
        snap.overrides = current->GetPropertyOverrides();
        snap.unresolved_attachments = current->GetUnresolvedInstanceAttachments();
        out_snapshots->push_back(std::move(snap));

        for (std::size_t i = 0; i < current->GetChildCount(); ++i) {
            const Node* child = current->GetChild(static_cast<int>(i));
            if (child == nullptr || child->inherited_instance_depth_ == 0) {
                // Stop at local child roots (ordinary local children and local nested instances).
                continue;
            }
            self_ref(child, false, self_ref);
        }
    };

    capture(this, true, capture);
    return !out_snapshots->empty();
}

void Node::ClearSceneInstanceForFlatten() {
    scene_instance_.Reset();
    scene_instance_overrides_.reset();
    scene_instance_unresolved_attachments_.reset();
    inherited_instance_depth_ = 0;
}

void Node::RestoreFlattenNodeSnapshot(const FlattenNodeSnapshot& snapshot) {
    scene_instance_ = snapshot.scene_instance;
    inherited_instance_depth_ = snapshot.inherited_instance_depth;
    if (!snapshot.overrides.empty()) {
        scene_instance_overrides_ = std::make_unique<std::vector<PropertyOverride>>(snapshot.overrides);
    } else {
        scene_instance_overrides_.reset();
    }
    if (!snapshot.unresolved_attachments.empty()) {
        scene_instance_unresolved_attachments_ =
                std::make_unique<std::vector<UnresolvedInstanceAttachment>>(snapshot.unresolved_attachments);
    } else {
        scene_instance_unresolved_attachments_.reset();
    }
}

SceneInstanceOverrideTarget Node::ResolvePropertyOverrideTarget(
        Node* node,
        const Node* scene_root) {
    SceneInstanceOverrideTarget resolved;
    Node* owner = FindOwningSceneInstance(node, scene_root);
    if (owner == nullptr) {
        return resolved;
    }

    const NodePath relative_path = owner->GetPathTo(node);
    NodePath normalized_path;
    if (!PackedScene::NormalizeOverrideTarget(relative_path, &normalized_path)) {
        return resolved;
    }

    resolved.instance_root = owner;
    resolved.target_path = std::move(normalized_path);
    return resolved;
}

Node* Node::ResolveOwnedOverrideTarget(const NodePath& target) const {
    if (!scene_instance_.IsValid() || IsInheritedSceneInstanceNode(this)) {
        return nullptr;
    }
    NodePath normalized_target;
    if (!PackedScene::NormalizeOverrideTarget(target, &normalized_target)) {
        return nullptr;
    }
    Node* candidate = GetNodeOrNull(normalized_target);
    if (candidate == nullptr) {
        return nullptr;
    }
    if (FindOwningSceneInstance(candidate, this) != this) {
        return nullptr;
    }
    return candidate;
}

bool Node::SetPropertyOverride(
        const NodePath& target,
        const std::string& property,
        const Variant& value) {
    if (!scene_instance_.IsValid()) {
        LOG_ERROR("Cannot set property override '{}' on non-instance node '{}'.",
                  property,
                  GetName());
        return false;
    }
    if (IsInheritedSceneInstanceNode(this)) {
        const Node* owner = FindOwningSceneInstance(this);
        LOG_ERROR("Cannot set property override '{}' on inherited scene instance '{}': overrides must be authored on owning scene instance '{}' (use Node::ResolvePropertyOverrideTarget).",
                  property,
                  GetName(),
                  owner != nullptr ? owner->GetName() : std::string());
        return false;
    }
    if (property.empty() || property == "name") {
        LOG_ERROR("Cannot set property override with invalid property name '{}' on scene instance '{}'.",
                  property,
                  GetName());
        return false;
    }

    NodePath normalized_target;
    if (!PackedScene::NormalizeOverrideTarget(target, &normalized_target)) {
        LOG_ERROR("Invalid property override target '{}' on scene instance '{}'.",
                  target,
                  GetName());
        return false;
    }

    Node* target_node = ResolveOwnedOverrideTarget(normalized_target);
    if (target_node == nullptr) {
        if (GetNodeOrNull(normalized_target) != nullptr) {
            LOG_ERROR("Cannot set property override '{}' on local non-inherited target '{}' in scene instance '{}'.",
                      property,
                      normalized_target,
                      GetName());
        } else {
            LOG_ERROR("Cannot set property override '{}' on missing target '{}' in scene instance '{}'.",
                      property,
                      normalized_target,
                      GetName());
        }
        return false;
    }

    const Type target_type = Object::GetDerivedTypeByInstance(Instance(target_node));
    const Property reflected_property = target_type.get_property(property);
    if (!reflected_property.is_valid() || reflected_property.is_readonly()) {
        LOG_ERROR("Cannot set property override '{}': property is missing or read-only on target '{}' (type '{}').",
                  property,
                  normalized_target,
                  target_node->GetClassStringName());
        return false;
    }

    const PropertyInfo property_info = GetNodePropertyInfo(reflected_property);
    USING_ENUM_BITWISE_OPERATORS;
    if (!static_cast<bool>(property_info.usage & PropertyUsageFlags::Storage)) {
        LOG_ERROR("Cannot set property override '{}': property is not a Storage property on target '{}' (type '{}').",
                  property,
                  normalized_target,
                  target_node->GetClassStringName());
        return false;
    }
    if (!property_info.instance_overridable) {
        LOG_ERROR("Cannot set property override '{}': property is not overridable on scene instance target '{}' (type '{}').",
                  property,
                  normalized_target,
                  target_node->GetClassStringName());
        return false;
    }

    std::string edit_error;
    if (!target_node->CanEditProperty(property, &edit_error)) {
        LOG_ERROR("Cannot set property override '{}' on target '{}' (type '{}') in scene instance '{}': {}",
                  property,
                  normalized_target,
                  target_node->GetClassStringName(),
                  GetName(),
                  edit_error);
        return false;
    }

    if (!value.is_valid()) {
        LOG_ERROR("Cannot set property override '{}' on '{}' in scene instance '{}': override value is invalid.",
                  property,
                  normalized_target,
                  GetName());
        return false;
    }

    Variant record_value;
    if (!ApplyValidatedOverrideValue(target_node, property, value, &record_value)) {
        LOG_ERROR("Rejected property override '{}' on target '{}' (type '{}') in scene instance '{}': value is not valid for target node.",
                  property,
                  normalized_target,
                  target_node->GetClassStringName(),
                  GetName());
        return false;
    }

    StorePropertyOverrideRecord(
            normalized_target,
            property,
            std::move(record_value),
            std::nullopt,
            PropertyOverrideStatus::Applied);
    ReapplyTargetProperties(
            normalized_target,
            target_node,
            {},
            {property},
            nullptr);
    return true;
}

bool Node::ClearPropertyOverride(const NodePath& target, const std::string& property) {
    if (!scene_instance_.IsValid() || !scene_instance_overrides_ || property.empty()) {
        return false;
    }
    if (IsInheritedSceneInstanceNode(this)) {
        const Node* owner = FindOwningSceneInstance(this);
        LOG_ERROR("Cannot clear property override '{}' on inherited scene instance '{}': overrides are owned by owning scene instance '{}'.",
                  property,
                  GetName(),
                  owner != nullptr ? owner->GetName() : std::string());
        return false;
    }

    NodePath normalized_target;
    if (!PackedScene::NormalizeOverrideTarget(target, &normalized_target)) {
        return false;
    }

    auto it = std::find_if(
            scene_instance_overrides_->begin(),
            scene_instance_overrides_->end(),
            [&](const PropertyOverride& entry) {
                return entry.target == normalized_target && entry.property == property;
            });
    if (it == scene_instance_overrides_->end()) {
        return false;
    }

    if (it->status == PropertyOverrideStatus::Applied) {
        if (Node* target_node = ResolveOwnedOverrideTarget(normalized_target); target_node != nullptr) {
            std::string edit_error;
            if (!target_node->CanEditProperty(property, &edit_error)) {
                LOG_ERROR("Cannot clear property override '{}' on target '{}' in scene instance '{}': {}",
                          property,
                          normalized_target,
                          GetName(),
                          edit_error);
                return false;
            }
        }
    }

    scene_instance_overrides_->erase(it);
    if (scene_instance_overrides_->empty()) {
        scene_instance_overrides_.reset();
    }

    if (Node* target_node = ResolveOwnedOverrideTarget(normalized_target); target_node != nullptr) {
        const Type target_type = Object::GetDerivedTypeByInstance(Instance(target_node));
        const Property reflected = target_type.get_property(property);
        const PropertyInfo info = GetNodePropertyInfo(reflected);
        USING_ENUM_BITWISE_OPERATORS;
        if (reflected.is_valid() &&
            !reflected.is_readonly() &&
            static_cast<bool>(info.usage & PropertyUsageFlags::Storage) &&
            info.instance_overridable) {
            ReapplyTargetProperties(
                    normalized_target,
                    target_node,
                    {property},
                    {property},
                    nullptr);
        }
    }

    return true;
}

bool Node::HasPropertyOverride(const NodePath& target, const std::string& property) const {
    return TryGetPropertyOverride(target, property, nullptr);
}

bool Node::TryGetPropertyOverride(
        const NodePath& target,
        const std::string& property,
        Variant* out_value) const {
    if (out_value != nullptr) {
        *out_value = Variant();
    }
    PropertyOverride record;
    if (!TryGetPropertyOverrideRecord(target, property, &record)) {
        return false;
    }
    if (out_value != nullptr) {
        *out_value = std::move(record.value);
    }
    return true;
}

bool Node::TryGetPropertyOverrideRecord(
        const NodePath& target,
        const std::string& property,
        PropertyOverride* out_record) const {
    if (out_record != nullptr) {
        *out_record = {};
    }
    if (!scene_instance_.IsValid() || !scene_instance_overrides_ || property.empty()) {
        return false;
    }

    NodePath normalized_target;
    if (!PackedScene::NormalizeOverrideTarget(target, &normalized_target)) {
        return false;
    }

    const auto it = std::find_if(
            scene_instance_overrides_->begin(),
            scene_instance_overrides_->end(),
            [&](const PropertyOverride& entry) {
                return entry.target == normalized_target && entry.property == property;
            });
    if (it == scene_instance_overrides_->end()) {
        return false;
    }

    if (out_record != nullptr) {
        *out_record = *it;
    }
    return true;
}

bool Node::TryGetInheritedProperty(
        const NodePath& target,
        const std::string& property,
        Variant* out_value) const {
    if (out_value != nullptr) {
        *out_value = Variant();
    }
    if (!scene_instance_.IsValid()) {
        return false;
    }
    return scene_instance_->TryGetInheritedProperty(target, property, out_value);
}

Variant Node::GetInheritedProperty(const NodePath& target, const std::string& property) const {
    Variant inherited;
    TryGetInheritedProperty(target, property, &inherited);
    return inherited;
}

const std::vector<PropertyOverride>& Node::GetPropertyOverrides() const {
    static const std::vector<PropertyOverride> kEmptyOverrides;
    if (!scene_instance_overrides_) {
        return kEmptyOverrides;
    }
    return *scene_instance_overrides_;
}

void Node::ClearAllPropertyOverrides() {
    if (IsInheritedSceneInstanceNode(this)) {
        const Node* owner = FindOwningSceneInstance(this);
        LOG_ERROR("Cannot clear property overrides on inherited scene instance '{}': overrides are owned by owning scene instance '{}'.",
                  GetName(),
                  owner != nullptr ? owner->GetName() : std::string());
        return;
    }
    if (!scene_instance_overrides_) {
        return;
    }

    std::vector<PropertyOverride> previous_overrides = std::move(*scene_instance_overrides_);
    scene_instance_overrides_.reset();

    if (!scene_instance_.IsValid()) {
        return;
    }

    struct TargetRevertGroup {
        NodePath target;
        std::vector<std::string> properties;
    };
    std::vector<TargetRevertGroup> groups;
    std::unordered_map<std::string, std::size_t> group_indices;
    for (const auto& entry : previous_overrides) {
        const std::string target_key = static_cast<std::string>(entry.target);
        auto [it, inserted] = group_indices.emplace(target_key, groups.size());
        if (inserted) {
            groups.push_back({entry.target, {}});
        }
        groups[it->second].properties.push_back(entry.property);
    }

    std::vector<PendingPropertyRestore> collected_restores;
    USING_ENUM_BITWISE_OPERATORS;
    for (const auto& group : groups) {
        Node* target_node = ResolveOwnedOverrideTarget(group.target);
        if (target_node == nullptr) {
            continue;
        }
        const Type target_type = Object::GetDerivedTypeByInstance(Instance(target_node));
        std::vector<std::string> applicable_properties;
        applicable_properties.reserve(group.properties.size());
        for (const auto& property_name : group.properties) {
            const Property reflected = target_type.get_property(property_name);
            const PropertyInfo info = GetNodePropertyInfo(reflected);
            if (!reflected.is_valid() ||
                reflected.is_readonly() ||
                !static_cast<bool>(info.usage & PropertyUsageFlags::Storage) ||
                !info.instance_overridable) {
                continue;
            }
            applicable_properties.push_back(property_name);
        }
        if (applicable_properties.empty()) {
            continue;
        }

        ReapplyTargetProperties(
                group.target,
                target_node,
                applicable_properties,
                applicable_properties,
                &collected_restores);
    }

    std::stable_sort(collected_restores.begin(),
                     collected_restores.end(),
                     [](const PendingPropertyRestore& lhs, const PendingPropertyRestore& rhs) {
                         if (lhs.info.deferred_restore != rhs.info.deferred_restore) {
                             return !lhs.info.deferred_restore && rhs.info.deferred_restore;
                         }
                         return lhs.info.restore_priority < rhs.info.restore_priority;
                     });
    NotifySubtreeBeforeBulkPropertyRestore(this);
    for (auto& restore : collected_restores) {
        restore.target_node->Set(restore.property, std::move(restore.value));
        if (restore.restored_from_unauthored_default) {
            restore.target_node->OnPropertyRestoredAsUnauthoredDefault(restore.property);
        }
    }
    NotifySubtreeAfterBulkPropertyRestore(this);
}

const std::vector<UnresolvedInstanceAttachment>& Node::GetUnresolvedInstanceAttachments() const {
    static const std::vector<UnresolvedInstanceAttachment> kEmptyAttachments;
    if (!scene_instance_unresolved_attachments_) {
        return kEmptyAttachments;
    }
    return *scene_instance_unresolved_attachments_;
}

bool Node::TryGetUnresolvedInstanceAttachment(
        std::uint64_t attachment_id,
        UnresolvedInstanceAttachment* out_attachment) const {
    if (out_attachment != nullptr) {
        *out_attachment = {};
    }
    if (attachment_id == 0 || !scene_instance_unresolved_attachments_) {
        return false;
    }
    const auto it = std::find_if(
            scene_instance_unresolved_attachments_->begin(),
            scene_instance_unresolved_attachments_->end(),
            [attachment_id](const UnresolvedInstanceAttachment& entry) {
                return entry.id == attachment_id;
            });
    if (it == scene_instance_unresolved_attachments_->end()) {
        return false;
    }
    if (out_attachment != nullptr) {
        *out_attachment = *it;
    }
    return true;
}

std::uint64_t Node::AddUnresolvedInstanceAttachment(UnresolvedInstanceAttachment attachment) {
    static std::atomic<std::uint64_t> s_next_attachment_id{1};
    if (attachment.id == 0) {
        attachment.id = s_next_attachment_id.fetch_add(1, std::memory_order_relaxed);
    }
    if (!scene_instance_unresolved_attachments_) {
        scene_instance_unresolved_attachments_ =
                std::make_unique<std::vector<UnresolvedInstanceAttachment>>();
    }
    const std::uint64_t assigned_id = attachment.id;
    scene_instance_unresolved_attachments_->push_back(std::move(attachment));
    return assigned_id;
}

bool Node::RemoveUnresolvedInstanceAttachment(
        std::uint64_t attachment_id,
        UnresolvedInstanceAttachment* out_removed,
        std::size_t* out_index) {
    if (out_removed != nullptr) {
        *out_removed = {};
    }
    if (out_index != nullptr) {
        *out_index = 0;
    }
    if (attachment_id == 0 || !scene_instance_unresolved_attachments_) {
        return false;
    }
    const auto it = std::find_if(
            scene_instance_unresolved_attachments_->begin(),
            scene_instance_unresolved_attachments_->end(),
            [attachment_id](const UnresolvedInstanceAttachment& entry) {
                return entry.id == attachment_id;
            });
    if (it == scene_instance_unresolved_attachments_->end()) {
        return false;
    }
    const std::size_t idx = static_cast<std::size_t>(
            std::distance(scene_instance_unresolved_attachments_->begin(), it));
    if (out_index != nullptr) {
        *out_index = idx;
    }
    if (out_removed != nullptr) {
        *out_removed = std::move(*it);
    }
    scene_instance_unresolved_attachments_->erase(it);
    if (scene_instance_unresolved_attachments_->empty()) {
        scene_instance_unresolved_attachments_.reset();
    }
    return true;
}

bool Node::InsertUnresolvedInstanceAttachment(
        std::size_t index,
        UnresolvedInstanceAttachment attachment) {
    if (attachment.id == 0) {
        AddUnresolvedInstanceAttachment(std::move(attachment));
        return true;
    }
    if (!scene_instance_unresolved_attachments_) {
        scene_instance_unresolved_attachments_ =
                std::make_unique<std::vector<UnresolvedInstanceAttachment>>();
    }
    const bool duplicate_id = std::any_of(
            scene_instance_unresolved_attachments_->begin(),
            scene_instance_unresolved_attachments_->end(),
            [id = attachment.id](const UnresolvedInstanceAttachment& entry) {
                return entry.id == id;
            });
    if (duplicate_id) {
        return false;
    }
    const std::size_t clamped_index = std::min(index, scene_instance_unresolved_attachments_->size());
    scene_instance_unresolved_attachments_->insert(
            scene_instance_unresolved_attachments_->begin() + static_cast<std::ptrdiff_t>(clamped_index),
            std::move(attachment));
    return true;
}

void Node::ClearUnresolvedInstanceAttachments() {
    scene_instance_unresolved_attachments_.reset();
}

void Node::ReapplyTargetProperties(
        const NodePath& normalized_target,
        Node* target_node,
        const std::vector<std::string>& explicit_properties,
        const std::vector<std::string>& trigger_properties,
        std::vector<PendingPropertyRestore>* out_collected_restores) const {
    if (!scene_instance_.IsValid() || target_node == nullptr) {
        return;
    }

    std::unordered_set<std::string> properties_to_apply(
            explicit_properties.begin(),
            explicit_properties.end());

    std::queue<std::string> pending_triggers;
    std::unordered_set<std::string> visited_triggers;
    for (const auto& trigger : trigger_properties) {
        if (!trigger.empty() && visited_triggers.insert(trigger).second) {
            pending_triggers.push(trigger);
        }
    }

    while (!pending_triggers.empty()) {
        const std::string current = std::move(pending_triggers.front());
        pending_triggers.pop();

        std::vector<std::string> dependents;
        target_node->CollectDependentProperties(current, &dependents);
        for (const auto& dependent : dependents) {
            if (dependent.empty() || dependent == "name") {
                continue;
            }
            properties_to_apply.insert(dependent);
            if (visited_triggers.insert(dependent).second) {
                pending_triggers.push(dependent);
            }
        }
    }

    if (properties_to_apply.empty()) {
        return;
    }

    const Type target_type = Object::GetDerivedTypeByInstance(Instance(target_node));
    std::vector<PendingPropertyRestore> ordered_restores;
    ordered_restores.reserve(properties_to_apply.size());

    USING_ENUM_BITWISE_OPERATORS;
    for (const auto& property_name : properties_to_apply) {
        if (property_name.empty() || property_name == "name") {
            continue;
        }
        const Property prop = target_type.get_property(property_name);
        if (!prop.is_valid() || prop.is_readonly()) {
            continue;
        }
        const PropertyInfo info = GetNodePropertyInfo(prop);
        if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage) ||
            !info.instance_overridable) {
            continue;
        }

        Variant effective_value;
        bool restored_from_unauthored_default = false;
        PropertyOverride override_record;
        if (TryGetPropertyOverrideRecord(normalized_target, property_name, &override_record) &&
            override_record.status == PropertyOverrideStatus::Applied &&
            override_record.value.is_valid()) {
            effective_value = std::move(override_record.value);
        } else if (!TryGetInheritedProperty(normalized_target, property_name, &effective_value) ||
                   !effective_value.is_valid()) {
            continue;
        } else {
            restored_from_unauthored_default = !scene_instance_->HasExplicitlyAuthoredInheritedProperty(
                    normalized_target, property_name);
        }
        ordered_restores.push_back(
                {target_node,
                 property_name,
                 std::move(effective_value),
                 info,
                 restored_from_unauthored_default});
    }

    if (ordered_restores.empty()) {
        return;
    }

    if (out_collected_restores != nullptr) {
        for (auto& restore : ordered_restores) {
            out_collected_restores->push_back(std::move(restore));
        }
        return;
    }

    std::stable_sort(ordered_restores.begin(),
                     ordered_restores.end(),
                     [](const PendingPropertyRestore& lhs, const PendingPropertyRestore& rhs) {
                         if (lhs.info.deferred_restore != rhs.info.deferred_restore) {
                             return !lhs.info.deferred_restore && rhs.info.deferred_restore;
                         }
                         return lhs.info.restore_priority < rhs.info.restore_priority;
                     });

    for (auto& restore : ordered_restores) {
        restore.target_node->Set(restore.property, std::move(restore.value));
        if (restore.restored_from_unauthored_default) {
            restore.target_node->OnPropertyRestoredAsUnauthoredDefault(restore.property);
        }
    }
}

bool Node::ApplyValidatedPropertyValue(
        Object* target_object,
        const std::string& property,
        const Variant& value,
        Variant* out_effective_value) {
    if (target_object == nullptr || property.empty() || !value.is_valid()) {
        return false;
    }

    const Type target_type = Object::GetDerivedTypeByInstance(Instance(target_object));
    const Property reflected_property = target_type.get_property(property);
    if (!reflected_property.is_valid() || reflected_property.is_readonly()) {
        return false;
    }

    Variant stored_value = value;
    const Type property_type = reflected_property.get_type();
    if (property_type.is_valid()) {
        const Type src_type = stored_value.get_type();
        const bool src_numeric = src_type.is_arithmetic() && src_type != Type::get<bool>();
        const bool dst_numeric = property_type.is_arithmetic() && property_type != Type::get<bool>();
        if (src_numeric && dst_numeric) {
            Variant strict_numeric;
            if (!PackedScene::ConvertNumericVariantStrict(stored_value, property_type, &strict_numeric)) {
                return false;
            }
            stored_value = std::move(strict_numeric);
        } else if (src_type != property_type) {
            const bool src_is_ref = src_type.is_wrapper() &&
                                    src_type.get_wrapper_holder_type() == WrapperHolderType::Ref;
            const bool dst_is_ref = property_type.is_wrapper() &&
                                    property_type.get_wrapper_holder_type() == WrapperHolderType::Ref;
            bool was_non_null_ref = false;
            if (src_is_ref && dst_is_ref) {
                bool src_ok = false;
                const Ref<Resource> src_res = stored_value.convert<Ref<Resource>>(&src_ok);
                was_non_null_ref = src_ok && src_res.IsValid();
            }
            Variant converted = stored_value;
            if (converted.convert(property_type)) {
                if (was_non_null_ref) {
                    bool dst_ok = false;
                    const Ref<Resource> dst_res = converted.convert<Ref<Resource>>(&dst_ok);
                    if (!dst_ok || !dst_res.IsValid()) {
                        return false;
                    }
                }
                stored_value = std::move(converted);
            } else if (src_is_ref && dst_is_ref) {
                return false;
            }
        }
    }

    if (!PackedScene::VariantHasOnlyFiniteNumbers(stored_value)) {
        return false;
    }

    Variant accepted_value = stored_value;
    if (!target_object->ValidatePropertyValue(property, stored_value, &accepted_value)) {
        return false;
    }
    if (!accepted_value.is_valid()) {
        accepted_value = stored_value;
    } else if (property_type.is_valid() && accepted_value.get_type() != property_type) {
        const Type acc_type = accepted_value.get_type();
        const bool acc_numeric = acc_type.is_arithmetic() && acc_type != Type::get<bool>();
        const bool dst_numeric = property_type.is_arithmetic() && property_type != Type::get<bool>();
        if (acc_numeric && dst_numeric) {
            Variant strict_numeric;
            if (!PackedScene::ConvertNumericVariantStrict(accepted_value, property_type, &strict_numeric)) {
                return false;
            }
            accepted_value = std::move(strict_numeric);
        } else {
            Variant converted = accepted_value;
            if (converted.convert(property_type)) {
                accepted_value = std::move(converted);
            }
        }
    }

    if (!PackedScene::VariantHasOnlyFiniteNumbers(accepted_value)) {
        return false;
    }

    const Variant before_value = target_object->Get(property);
    if (!target_object->Set(property, accepted_value)) {
        return false;
    }

    const Variant after_value = target_object->Get(property);
    bool matches_expected = true;
    if (after_value.is_valid()) {
        if (!PackedScene::VariantHasOnlyFiniteNumbers(after_value)) {
            if (before_value.is_valid()) {
                target_object->Set(property, before_value);
            }
            return false;
        }
        matches_expected = VariantValuesEquivalent(after_value, accepted_value);
        if (!matches_expected &&
            VariantValuesEquivalent(after_value, before_value)) {
            return false;
        }
    }

    if (out_effective_value != nullptr) {
        *out_effective_value = matches_expected ? std::move(accepted_value) : after_value;
    }
    return true;
}

bool Node::ArePropertyValuesEquivalent(const Variant& lhs, const Variant& rhs) {
    return VariantValuesEquivalent(lhs, rhs);
}

bool Node::ApplyValidatedOverrideValue(
        Node* target_node,
        const std::string& property,
        const Variant& value,
        Variant* out_effective_value) {
    return ApplyValidatedPropertyValue(target_node, property, value, out_effective_value);
}

void Node::StorePropertyOverrideRecord(
        const NodePath& normalized_target,
        const std::string& property,
        Variant value,
        std::optional<Json> raw_json,
        PropertyOverrideStatus status) {
    if (!scene_instance_overrides_) {
        scene_instance_overrides_ = std::make_unique<std::vector<PropertyOverride>>();
    }

    auto it = std::find_if(
            scene_instance_overrides_->begin(),
            scene_instance_overrides_->end(),
            [&](const PropertyOverride& entry) {
                return entry.target == normalized_target && entry.property == property;
            });
    if (it != scene_instance_overrides_->end()) {
        it->value = std::move(value);
        it->raw_json = std::move(raw_json);
        it->status = status;
    } else {
        scene_instance_overrides_->push_back({
                normalized_target,
                property,
                std::move(value),
                std::move(raw_json),
                status});
    }
}

bool Node::RestorePropertyOverrideRecord(const PropertyOverride& record) {
    if (!scene_instance_.IsValid()) {
        LOG_ERROR("Cannot restore property override '{}' on non-instance node '{}'.",
                  record.property,
                  GetName());
        return false;
    }
    if (IsInheritedSceneInstanceNode(this)) {
        const Node* owner = FindOwningSceneInstance(this);
        LOG_ERROR("Cannot restore property override '{}' on inherited scene instance '{}': overrides are owned by owning scene instance '{}'.",
                  record.property,
                  GetName(),
                  owner != nullptr ? owner->GetName() : std::string());
        return false;
    }
    if (record.property.empty() || record.property == "name") {
        return false;
    }

    NodePath normalized_target;
    if (!PackedScene::NormalizeOverrideTarget(record.target, &normalized_target)) {
        return false;
    }

    Node* target_node = ResolveOwnedOverrideTarget(normalized_target);
    if (target_node == nullptr) {
        StorePropertyOverrideRecord(
                normalized_target,
                record.property,
                record.value,
                record.raw_json,
                PropertyOverrideStatus::Unresolved);
        return true;
    }

    const Type target_type = Object::GetDerivedTypeByInstance(Instance(target_node));
    const Property reflected_property = target_type.get_property(record.property);
    const PropertyInfo property_info = GetNodePropertyInfo(reflected_property);
    USING_ENUM_BITWISE_OPERATORS;
    if (!reflected_property.is_valid() ||
        reflected_property.is_readonly() ||
        !static_cast<bool>(property_info.usage & PropertyUsageFlags::Storage) ||
        !property_info.instance_overridable) {
        StorePropertyOverrideRecord(
                normalized_target,
                record.property,
                record.value,
                record.raw_json,
                PropertyOverrideStatus::Unresolved);
        return true;
    }

    Variant stored_value;
    if (!PackedScene::ResolvePropertyOverrideValueForTarget(
            target_node, record.property, record, &stored_value, nullptr) ||
        !ApplyValidatedOverrideValue(target_node, record.property, stored_value, nullptr)) {
        StorePropertyOverrideRecord(
                normalized_target,
                record.property,
                record.value,
                record.raw_json,
                PropertyOverrideStatus::Rejected);
        ReapplyTargetProperties(
                normalized_target,
                target_node,
                {record.property},
                {record.property},
                nullptr);
        return true;
    }

    StorePropertyOverrideRecord(
            normalized_target,
            record.property,
            std::move(stored_value),
            std::nullopt,
            PropertyOverrideStatus::Applied);
    ReapplyTargetProperties(
            normalized_target,
            target_node,
            {},
            {record.property},
            nullptr);
    return true;
}

bool Node::InsertPropertyOverrideRecordAt(std::size_t index, const PropertyOverride& record) {
    if (!RestorePropertyOverrideRecord(record)) {
        return false;
    }
    if (!scene_instance_overrides_ || scene_instance_overrides_->size() <= 1) {
        return true;
    }
    NodePath normalized_target;
    if (!PackedScene::NormalizeOverrideTarget(record.target, &normalized_target)) {
        return true;
    }
    auto it = std::find_if(
            scene_instance_overrides_->begin(),
            scene_instance_overrides_->end(),
            [&](const PropertyOverride& entry) {
                return entry.target == normalized_target && entry.property == record.property;
            });
    if (it == scene_instance_overrides_->end()) {
        return true;
    }
    const std::size_t clamped_index = std::min(index, scene_instance_overrides_->size() - 1);
    PropertyOverride moved = std::move(*it);
    scene_instance_overrides_->erase(it);
    scene_instance_overrides_->insert(
            scene_instance_overrides_->begin() + static_cast<std::ptrdiff_t>(clamped_index),
            std::move(moved));
    return true;
}

void Node::ReplacePropertyOverrideRecordsExact(std::vector<PropertyOverride> records) {
    if (records.empty()) {
        scene_instance_overrides_.reset();
        return;
    }
    scene_instance_overrides_ = std::make_unique<std::vector<PropertyOverride>>(std::move(records));
}

void Node::ReplaceUnresolvedInstanceAttachmentsExact(std::vector<UnresolvedInstanceAttachment> attachments) {
    if (attachments.empty()) {
        scene_instance_unresolved_attachments_.reset();
        return;
    }
    scene_instance_unresolved_attachments_ =
            std::make_unique<std::vector<UnresolvedInstanceAttachment>>(std::move(attachments));
}

void Node::SetScript(const Ref<PythonScript>& script) {
    script_ = script;
}

Ref<PythonScript> Node::GetScript() const {
    return script_;
}

PropertySerializationAction Node::ResolveSerializedProperty(
        const std::string& property_name,
        Variant* out_value) const {
    if (property_name == "groups" && GetPersistentGroups().empty()) {
        return PropertySerializationAction::Skip;
    }
    if (property_name == "stable_id" && stable_id_.empty()) {
        return PropertySerializationAction::Skip;
    }
    if (parent_ != nullptr) {
        return parent_->ResolveChildSerializedProperty(this, property_name, out_value);
    }
    return PropertySerializationAction::Default;
}

PropertySerializationAction Node::ResolveChildSerializedProperty(
        const Node* child,
        const std::string& property_name,
        Variant* out_value) const {
    (void)child;
    (void)property_name;
    (void)out_value;
    return PropertySerializationAction::Default;
}

bool Node::ValidatePropertyValue(
        const std::string& property_name,
        const Variant& value,
        Variant* out_accepted_value) const {
    if (property_name == "groups") {
        if (!value.is_valid() || !value.is_type<std::vector<std::string>>()) {
            return false;
        }
        std::vector<std::string> canonical;
        if (!CanonicalizeGroupNames(value.get_value<std::vector<std::string>>(), &canonical, nullptr)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(std::move(canonical));
        }
        return true;
    }
    if (property_name == "stable_id") {
        if (!value.is_valid() || !value.is_type<std::string>()) {
            return false;
        }
        const std::string& id = value.get_value<std::string>();
        if (!IsValidStableId(id)) {
            return false;
        }
        if (out_accepted_value != nullptr) {
            *out_accepted_value = Variant(id);
        }
        return true;
    }
    return Object::ValidatePropertyValue(property_name, value, out_accepted_value);
}

void Node::CollectDependentProperties(
        const std::string& property_name,
        std::vector<std::string>* out_dependents) const {
    if (out_dependents == nullptr || property_name.empty()) {
        return;
    }

    const Type target_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Node*>(this)));
    if (!target_type.is_valid()) {
        return;
    }

    USING_ENUM_BITWISE_OPERATORS;
    for (const auto& prop : target_type.get_properties()) {
        if (prop.is_readonly()) {
            continue;
        }
        const PropertyInfo info = GetNodePropertyInfo(prop);
        if (!static_cast<bool>(info.usage & PropertyUsageFlags::Storage) ||
            !info.instance_overridable ||
            info.depends_on.empty()) {
            continue;
        }
        if (std::find(info.depends_on.begin(), info.depends_on.end(), property_name) != info.depends_on.end()) {
            out_dependents->push_back(prop.get_name().data());
        }
    }
}

bool Node::CanEditProperty(
        const std::string& property_name,
        std::string* out_reason) const {
    if (parent_ != nullptr) {
        return parent_->CanEditChildProperty(this, property_name, out_reason);
    }
    return true;
}

bool Node::CanEditChildProperty(
        const Node* child,
        const std::string& property_name,
        std::string* out_reason) const {
    (void)child;
    (void)property_name;
    (void)out_reason;
    return true;
}

bool Node::CanEditChildren(const Node* child, std::string* out_reason) const {
    if (parent_ != nullptr) {
        return parent_->CanEditChildren(child, out_reason);
    }
    return true;
}

namespace {

struct DependentPropertiesUndoState : public NodePropertyUndoState {
    struct Entry {
        std::string property_name;
        Variant value;
        int restore_priority{PropertyInfo::kDefaultRestorePriority};
    };

    std::vector<Entry> entries;
};

} // namespace

std::unique_ptr<NodePropertyUndoState> Node::CapturePropertyUndoState(
        const std::string& property_name) const {
    if (property_name.empty()) {
        return nullptr;
    }

    std::vector<std::string> queue = {property_name};
    std::unordered_set<std::string> visited = {property_name};
    std::vector<std::string> collected;

    for (std::size_t head = 0; head < queue.size(); ++head) {
        std::vector<std::string> direct_dependents;
        CollectDependentProperties(queue[head], &direct_dependents);
        for (const auto& dep : direct_dependents) {
            if (visited.insert(dep).second) {
                collected.push_back(dep);
                queue.push_back(dep);
            }
        }
    }

    if (collected.empty()) {
        return nullptr;
    }

    const Type target_type = Object::GetDerivedTypeByInstance(Instance(const_cast<Node*>(this)));
    if (!target_type.is_valid()) {
        return nullptr;
    }

    auto state = std::make_unique<DependentPropertiesUndoState>();
    state->entries.reserve(collected.size());
    for (const auto& dep_name : collected) {
        const Property prop = target_type.get_property(dep_name);
        if (!prop.is_valid() || prop.is_readonly()) {
            continue;
        }
        Variant value = Get(dep_name);
        if (!value.is_valid()) {
            continue;
        }
        const PropertyInfo info = GetNodePropertyInfo(prop);
        state->entries.push_back({dep_name, std::move(value), info.restore_priority});
    }

    if (state->entries.empty()) {
        return nullptr;
    }

    std::stable_sort(state->entries.begin(),
                     state->entries.end(),
                     [](const DependentPropertiesUndoState::Entry& a,
                        const DependentPropertiesUndoState::Entry& b) {
                         if (a.restore_priority != b.restore_priority) {
                             return a.restore_priority < b.restore_priority;
                         }
                         return a.property_name < b.property_name;
                     });
    return state;
}

void Node::RestorePropertyUndoState(
        const std::string& property_name,
        const NodePropertyUndoState& state) {
    (void)property_name;
    if (Node::FindOwningSceneInstance(this) != nullptr) {
        return;
    }
    const auto* dep_state = dynamic_cast<const DependentPropertiesUndoState*>(&state);
    if (dep_state == nullptr) {
        return;
    }
    for (const auto& entry : dep_state->entries) {
        Set(entry.property_name, entry.value);
    }
}

void Node::OnSceneInstantiated() {
}

void Node::OnBeforeBulkPropertyRestore() {
}

void Node::OnAfterBulkPropertyRestore() {
}

void Node::OnPropertyRestoredAsUnauthoredDefault(const std::string& /*property_name*/) {
}

void Node::NotifySubtreeBeforeBulkPropertyRestore(Node* root) {
    if (root == nullptr) {
        return;
    }
    root->OnBeforeBulkPropertyRestore();
    for (std::size_t i = 0; i < root->GetChildCount(); ++i) {
        NotifySubtreeBeforeBulkPropertyRestore(root->GetChild(static_cast<int>(i)));
    }
}

void Node::NotifySubtreeAfterBulkPropertyRestore(Node* root) {
    if (root == nullptr) {
        return;
    }
    for (std::size_t i = 0; i < root->GetChildCount(); ++i) {
        NotifySubtreeAfterBulkPropertyRestore(root->GetChild(static_cast<int>(i)));
    }
    root->OnAfterBulkPropertyRestore();
}

} // End of namespace gobot

GOBOT_REGISTRATION {

    USING_ENUM_BITWISE_OPERATORS;

    Class_<std::vector<std::string>>("std::vector<std::string>")
            .constructor()(CtorAsObject);

    Class_<Node>("Node")
            .constructor()(CtorAsRawPtr)

            .property_readonly("child_count", &Node::GetChildCount)
            .property_readonly("inside_tree", &Node::IsInsideTree)
            .property("scene_instance", &Node::GetSceneInstance, &Node::SetSceneInstance)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetUsageFlags(PropertyUsageFlags::None)))
            .property("script", &Node::GetScript, &Node::SetScript)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetUsageFlags(PropertyUsageFlags::Storage)))
            .property("groups", &Node::GetPersistentGroups, &Node::SetPersistentGroups)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetUsageFlags(PropertyUsageFlags::Storage)
                                .SetRestorePriority(15)
                                .SetToolTip("Persistent scene groups assigned to this node.")))

            .property("semantic_label", &Node::GetSemanticLabel, &Node::SetSemanticLabel)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetUsageFlags(PropertyUsageFlags::Storage | PropertyUsageFlags::Editor)
                                .SetToolTip("Semantic class inherited by rendered descendants.")))

            .property("stable_id", &Node::GetStableId, &Node::SetStableId)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetUsageFlags(PropertyUsageFlags::Storage | PropertyUsageFlags::Editor)
                                .SetToolTip("Persistent stable identity invariant to renames and remounts.")))

            .property("name", &Node::GetName, &Node::SetName)(
                    AddMetaPropertyInfo(
                            PropertyInfo()
                                .SetToolTip("The name of Node.")))

            .method("has_node", &Node::HasNode)
            .method("add_child", &Node::AddChild)
            .method("add_sibling", &Node::AddSibling)
            .method("remove_child", &Node::RemoveChild)
            .method("get_child", &Node::GetChild)
            .method("get_node", &Node::GetNode)
            .method("get_node_or_null", &Node::GetNodeOrNull)
            .method("reparent", &Node::Reparent)
            .method("get_parent", &Node::GetParent)
            .method("get_tree", &Node::GetTree)
            .method("is_ancestor_of", &Node::IsAncestorOf)
            .method("get_path", &Node::GetPath)
            .method("get_path_to", &Node::GetPathTo)
            .method("move_child", &Node::MoveChild)
            .method("set_property_override", &Node::SetPropertyOverride)
            .method("clear_property_override", &Node::ClearPropertyOverride)
            .method("has_property_override", &Node::HasPropertyOverride)
            .method("get_inherited_property", &Node::GetInheritedProperty)
            ;
};
