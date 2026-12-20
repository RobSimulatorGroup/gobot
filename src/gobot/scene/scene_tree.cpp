/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-11-20
 * This file is modified by Zikun Yu, 23-1-20
 * SPDX-License-Identifier: Apache-2.0
 */


#include "gobot/scene/scene_tree.hpp"
#include "gobot/core/profile.hpp"
#include "gobot/error_macros.hpp"

#include <algorithm>
#include <utility>

namespace gobot {

void SceneTree::Initialize()
{
    ERR_FAIL_COND(!root_ || tearing_down_root_);
    if (root_->GetTreeOrNull() != this) {
        root_->SetTree(this);
    }
    MainLoop::Initialize();
}

void SceneTree::Finalize()
{
    MainLoop::Finalize();
    physics_process_driver_ = nullptr;
    TeardownRoot(/*delete_root=*/true);
}

int SceneTree::GetNodeCount() const {
    return node_count_;
}

SceneTree::SceneTree() {
    root_ = Node::New<Node>();
    root_->SetName("root");
    root_->root_owner_tree_ = this;
}

void SceneTree::RequestQuit() {
    quit_requested_ = true;
}

void SceneTree::ConfirmQuit() {
    quit_requested_ = false;
    quit_ = true;
}

void SceneTree::CancelQuit() {
    quit_requested_ = false;
}

bool SceneTree::PhysicsProcess(double time) {
    GOBOT_PROFILE_ZONE("SceneTree::PhysicsProcess");
    if (root_ == nullptr || tearing_down_root_) {
        return quit_;
    }
    // Keep the current driver alive if a notification replaces it reentrantly.
    const PhysicsProcessDriver driver = physics_process_driver_;
    if (driver) {
        driver(time, [this](double delta) { NotifyPhysicsProcess(delta); });
    } else {
        NotifyPhysicsProcess(time);
    }
    return quit_;
}

void SceneTree::SetPhysicsProcessDriver(PhysicsProcessDriver driver) {
    physics_process_driver_ = std::move(driver);
}

bool SceneTree::Process(double time) {
    GOBOT_PROFILE_ZONE("SceneTree::Process");
    if (root_ == nullptr || tearing_down_root_) {
        return quit_;
    }
    process_time_ = time;

    MainLoop::Process(time);

    {
        GOBOT_PROFILE_ZONE("SceneTree::ProcessCallbacks");
        root_->PropagateNotification(NotificationType::Process);
    }

    return quit_;
}

void SceneTree::NotifyPhysicsProcess(double time) {
    GOBOT_PROFILE_ZONE("SceneTree::NotifyPhysicsProcess");
    physics_process_time_ = time;
    if (root_ != nullptr && !tearing_down_root_) {
        root_->PropagateNotification(NotificationType::PhysicsProcess);
    }
}

void SceneTree::TeardownRoot(bool delete_root) {
    if (root_ == nullptr || tearing_down_root_) {
        return;
    }
    tearing_down_root_ = true;
    Node* old_root = root_;
    if (old_root->GetTreeOrNull() == this) {
        old_root->SetTree(nullptr);
        if (root_ == old_root) {
            old_root->PropagateAfterExitTree();
        }
    }
    if (root_ == old_root) {
        root_ = nullptr;
        old_root->root_owner_tree_ = nullptr;
        if (delete_root) {
            Node::Delete(old_root);
        }
    }
    tearing_down_root_ = false;
    groups_.clear();
    types_.clear();
    cached_order_epoch_ = 0;
    ++tree_structure_epoch_;
}

void SceneTree::OnRootNodePreDelete(Node* node) {
    if (root_ != node) {
        if (node != nullptr && node->GetTreeOrNull() == this) {
            node->SetTree(nullptr);
        }
        return;
    }
    if (tearing_down_root_) {
        root_ = nullptr;
        return;
    }
    TeardownRoot(/*delete_root=*/false);
}

void SceneTree::OnRootNodeDestroyed(Node* node) {
    if (root_ != node) {
        return;
    }
    root_ = nullptr;
    groups_.clear();
    types_.clear();
    cached_order_epoch_ = 0;
    ++tree_structure_epoch_;
}

void SceneTree::InsertIntoBucket(NodeBucket& bucket, Node* node) {
    if (node == nullptr || bucket.positions.contains(node)) {
        return;
    }
    bucket.positions.emplace(node, bucket.nodes.size());
    bucket.nodes.push_back(node);
    bucket.order_dirty = true;
}

bool SceneTree::RemoveFromBucket(NodeBucket& bucket, Node* node) {
    const auto it = bucket.positions.find(node);
    if (it == bucket.positions.end()) {
        return bucket.nodes.empty();
    }
    const std::size_t idx = it->second;
    const std::size_t last_idx = bucket.nodes.size() - 1;
    if (idx != last_idx) {
        Node* moved = bucket.nodes[last_idx];
        bucket.nodes[idx] = moved;
        bucket.positions[moved] = idx;
        bucket.order_dirty = true;
    }
    bucket.nodes.pop_back();
    bucket.positions.erase(it);
    return bucket.nodes.empty();
}

void SceneTree::RegisterNodeInTree(Node* node) {
    if (node == nullptr || node->indexed_in_tree_) {
        return;
    }
    node->indexed_in_tree_ = true;
    ++node_count_;
    ++tree_structure_epoch_;

    InsertIntoBucket(types_[node->GetType()], node);
    if (node->groups_ != nullptr) {
        for (const NodeGroupInfo& entry : node->groups_->entries) {
            auto [it, inserted] = groups_.try_emplace(entry.name);
            (void)inserted;
            InsertIntoBucket(it->second, node);
        }
    }
}

void SceneTree::UnregisterNodeFromTree(Node* node) {
    if (node == nullptr || !node->indexed_in_tree_) {
        return;
    }
    node->indexed_in_tree_ = false;
    --node_count_;
    ++tree_structure_epoch_;

    if (const auto type_it = types_.find(node->GetType()); type_it != types_.end()) {
        if (RemoveFromBucket(type_it->second, node)) {
            types_.erase(type_it);
        }
    }
    if (node->groups_ != nullptr) {
        for (const NodeGroupInfo& entry : node->groups_->entries) {
            if (const auto group_it = groups_.find(entry.name); group_it != groups_.end()) {
                if (RemoveFromBucket(group_it->second, node)) {
                    groups_.erase(group_it);
                }
            }
        }
    }
    node->tree_order_in_ = 0;
    node->tree_order_out_ = 0;
}

void SceneTree::RegisterNodeInGroup(Node* node, std::string_view group) {
    if (node == nullptr || !node->indexed_in_tree_ || group.empty()) {
        return;
    }
    auto it = groups_.find(group);
    if (it == groups_.end()) {
        it = groups_.emplace(std::string(group), NodeBucket{}).first;
    }
    InsertIntoBucket(it->second, node);
}

void SceneTree::UnregisterNodeFromGroup(Node* node, std::string_view group) {
    if (node == nullptr || !node->indexed_in_tree_ || group.empty()) {
        return;
    }
    if (const auto it = groups_.find(group); it != groups_.end()) {
        if (RemoveFromBucket(it->second, node)) {
            groups_.erase(it);
        }
    }
}

void SceneTree::OnNodeTreeOrderChanged() {
    ++tree_structure_epoch_;
}

bool SceneTree::IsValidScopeRoot(const Node* scope_root) const {
    if (root_ == nullptr) {
        return false;
    }
    if (scope_root == nullptr) {
        return true;
    }
    return scope_root->GetTreeOrNull() == this && scope_root->indexed_in_tree_;
}

void SceneTree::EnsureTreeOrderCache() const {
    if (root_ == nullptr || cached_order_epoch_ == tree_structure_epoch_) {
        return;
    }

    struct StackFrame {
        Node* node;
        std::size_t next_child;
    };

    std::vector<StackFrame> stack;
    stack.reserve(64);
    std::uint32_t counter = 0;
    root_->tree_order_in_ = ++counter;
    stack.push_back({root_, 0});

    while (!stack.empty()) {
        StackFrame& top = stack.back();
        if (top.next_child < top.node->children_.size()) {
            Node* child = top.node->children_[top.next_child++];
            if (child != nullptr) {
                child->tree_order_in_ = ++counter;
                stack.push_back({child, 0});
            }
        } else {
            top.node->tree_order_out_ = counter;
            stack.pop_back();
        }
    }

    cached_order_epoch_ = tree_structure_epoch_;
}

void SceneTree::EnsureBucketSorted(NodeBucket& bucket) const {
    if (!bucket.order_dirty && bucket.sorted_structure_epoch == tree_structure_epoch_) {
        return;
    }
    if (bucket.nodes.size() > 1) {
        EnsureTreeOrderCache();
        std::sort(bucket.nodes.begin(),
                  bucket.nodes.end(),
                  [](const Node* lhs, const Node* rhs) {
                      return lhs->tree_order_in_ < rhs->tree_order_in_;
                  });
        for (std::size_t i = 0; i < bucket.nodes.size(); ++i) {
            bucket.positions[bucket.nodes[i]] = i;
        }
    }
    bucket.order_dirty = false;
    bucket.sorted_structure_epoch = tree_structure_epoch_;
}

void SceneTree::CollectBucketSlice(NodeBucket& bucket,
                                   const Node* scope_root,
                                   std::vector<Node*>* out_nodes) const {
    if (out_nodes == nullptr || bucket.nodes.empty()) {
        return;
    }
    if (scope_root == nullptr || scope_root == root_) {
        EnsureBucketSorted(bucket);
        out_nodes->insert(out_nodes->end(), bucket.nodes.begin(), bucket.nodes.end());
        return;
    }

    EnsureTreeOrderCache();
    EnsureBucketSorted(bucket);
    const std::uint32_t range_begin = scope_root->tree_order_in_;
    const std::uint32_t range_end = scope_root->tree_order_out_;

    const auto first = std::lower_bound(
            bucket.nodes.begin(),
            bucket.nodes.end(),
            range_begin,
            [](const Node* node, std::uint32_t order) {
                return node->tree_order_in_ < order;
            });
    const auto last = std::upper_bound(
            first,
            bucket.nodes.end(),
            range_end,
            [](std::uint32_t order, const Node* node) {
                return order < node->tree_order_in_;
            });
    out_nodes->insert(out_nodes->end(), first, last);
}

bool SceneTree::HasGroup(std::string_view group, const Node* scope_root) const {
    if (group.empty() || !IsValidScopeRoot(scope_root)) {
        return false;
    }
    const auto it = groups_.find(group);
    if (it == groups_.end() || it->second.nodes.empty()) {
        return false;
    }
    if (scope_root == nullptr || scope_root == root_) {
        return true;
    }

    EnsureTreeOrderCache();
    EnsureBucketSorted(it->second);
    const std::uint32_t range_begin = scope_root->tree_order_in_;
    const std::uint32_t range_end = scope_root->tree_order_out_;
    const auto first = std::lower_bound(
            it->second.nodes.begin(),
            it->second.nodes.end(),
            range_begin,
            [](const Node* node, std::uint32_t order) {
                return node->tree_order_in_ < order;
            });
    return first != it->second.nodes.end() && (*first)->tree_order_in_ <= range_end;
}

std::size_t SceneTree::GetGroupNodeCount(std::string_view group, const Node* scope_root) const {
    if (group.empty() || !IsValidScopeRoot(scope_root)) {
        return 0;
    }
    const auto it = groups_.find(group);
    if (it == groups_.end() || it->second.nodes.empty()) {
        return 0;
    }
    if (scope_root == nullptr || scope_root == root_) {
        return it->second.nodes.size();
    }

    EnsureTreeOrderCache();
    EnsureBucketSorted(it->second);
    const std::uint32_t range_begin = scope_root->tree_order_in_;
    const std::uint32_t range_end = scope_root->tree_order_out_;
    const auto first = std::lower_bound(
            it->second.nodes.begin(),
            it->second.nodes.end(),
            range_begin,
            [](const Node* node, std::uint32_t order) {
                return node->tree_order_in_ < order;
            });
    const auto last = std::upper_bound(
            first,
            it->second.nodes.end(),
            range_end,
            [](std::uint32_t order, const Node* node) {
                return order < node->tree_order_in_;
            });
    return static_cast<std::size_t>(last - first);
}

std::vector<std::string> SceneTree::GetGroupNames(const Node* scope_root) const {
    if (!IsValidScopeRoot(scope_root) || groups_.empty()) {
        return {};
    }

    const bool whole_tree = (scope_root == nullptr || scope_root == root_);
    if (!whole_tree) {
        EnsureTreeOrderCache();
    }

    std::vector<std::string> names;
    names.reserve(groups_.size());
    for (auto& [name, bucket] : groups_) {
        if (bucket.nodes.empty()) {
            continue;
        }
        if (whole_tree) {
            names.push_back(name);
            continue;
        }
        EnsureBucketSorted(bucket);
        const std::uint32_t range_begin = scope_root->tree_order_in_;
        const std::uint32_t range_end = scope_root->tree_order_out_;
        const auto first = std::lower_bound(
                bucket.nodes.begin(),
                bucket.nodes.end(),
                range_begin,
                [](const Node* node, std::uint32_t order) {
                    return node->tree_order_in_ < order;
                });
        if (first != bucket.nodes.end() && (*first)->tree_order_in_ <= range_end) {
            names.push_back(name);
        }
    }

    std::sort(names.begin(), names.end());
    return names;
}

std::vector<Node*> SceneTree::GetNodesInGroup(std::string_view group, const Node* scope_root) const {
    if (group.empty() || !IsValidScopeRoot(scope_root)) {
        return {};
    }
    const auto it = groups_.find(group);
    if (it == groups_.end() || it->second.nodes.empty()) {
        return {};
    }

    std::vector<Node*> result;
    if (scope_root == nullptr || scope_root == root_) {
        result.reserve(it->second.nodes.size());
    }
    CollectBucketSlice(it->second, scope_root, &result);
    return result;
}

Node* SceneTree::GetFirstNodeInGroup(std::string_view group, const Node* scope_root) const {
    if (group.empty() || !IsValidScopeRoot(scope_root)) {
        return nullptr;
    }
    const auto it = groups_.find(group);
    if (it == groups_.end() || it->second.nodes.empty()) {
        return nullptr;
    }
    if (scope_root == nullptr || scope_root == root_) {
        EnsureBucketSorted(it->second);
        return it->second.nodes.front();
    }

    EnsureTreeOrderCache();
    EnsureBucketSorted(it->second);
    const std::uint32_t range_begin = scope_root->tree_order_in_;
    const std::uint32_t range_end = scope_root->tree_order_out_;
    const auto first = std::lower_bound(
            it->second.nodes.begin(),
            it->second.nodes.end(),
            range_begin,
            [](const Node* node, std::uint32_t order) {
                return node->tree_order_in_ < order;
            });
    if (first != it->second.nodes.end() && (*first)->tree_order_in_ <= range_end) {
        return *first;
    }
    return nullptr;
}

std::vector<Node*> SceneTree::GetNodesByType(
        const Type& type,
        const Node* scope_root,
        NodeTypeMatchMode match_mode) const {
    if (!IsValidScopeRoot(scope_root) || !type.is_valid()) {
        return {};
    }
    const Type node_base = Type::get<Node>();
    if (type != node_base && !type.is_derived_from(node_base)) {
        return {};
    }

    if (match_mode == NodeTypeMatchMode::ExactOnly) {
        const auto it = types_.find(type);
        if (it == types_.end() || it->second.nodes.empty()) {
            return {};
        }
        std::vector<Node*> result;
        if (scope_root == nullptr || scope_root == root_) {
            result.reserve(it->second.nodes.size());
        }
        CollectBucketSlice(it->second, scope_root, &result);
        return result;
    }

    std::vector<NodeBucket*> matching;
    matching.reserve(types_.size());
    std::size_t total_candidates = 0;
    for (auto& [bucket_type, bucket] : types_) {
        if (bucket.nodes.empty()) {
            continue;
        }
        if (bucket_type == type || bucket_type.is_derived_from(type)) {
            matching.push_back(&bucket);
            total_candidates += bucket.nodes.size();
        }
    }
    if (matching.empty()) {
        return {};
    }

    const bool whole_tree = (scope_root == nullptr || scope_root == root_);
    if (matching.size() == 1) {
        std::vector<Node*> result;
        if (whole_tree) {
            result.reserve(matching.front()->nodes.size());
        }
        CollectBucketSlice(*matching.front(), scope_root, &result);
        return result;
    }

    EnsureTreeOrderCache();
    std::vector<Node*> result;
    if (whole_tree) {
        result.reserve(total_candidates);
        for (NodeBucket* bucket : matching) {
            result.insert(result.end(), bucket->nodes.begin(), bucket->nodes.end());
        }
    } else {
        for (NodeBucket* bucket : matching) {
            CollectBucketSlice(*bucket, scope_root, &result);
        }
    }

    if (result.size() > 1) {
        std::sort(result.begin(),
                  result.end(),
                  [](const Node* lhs, const Node* rhs) {
                      return lhs->tree_order_in_ < rhs->tree_order_in_;
                  });
    }
    return result;
}

std::vector<Node*> SceneTree::GetNodesByType(
        std::string_view type_name,
        const Node* scope_root,
        NodeTypeMatchMode match_mode) const {
    if (type_name.empty()) {
        return {};
    }
    const Type resolved = Type::get_by_name(rttr::string_view(type_name.data(), type_name.size()));
    return GetNodesByType(resolved, scope_root, match_mode);
}

SceneTree::~SceneTree() {
    physics_process_driver_ = nullptr;
    TeardownRoot(/*delete_root=*/true);
}

} // End of namespace gobot
