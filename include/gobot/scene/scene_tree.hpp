/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 22-11-20
 * This file is modified by Zikun Yu, 23-1-20
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "gobot/core/object.hpp"
#include "gobot/scene/scene_query_types.hpp"
#include "gobot/scene/node.hpp"
#include "gobot/core/os/main_loop.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace gobot {

class Node;

class GOBOT_EXPORT SceneTree : public MainLoop {
    GOBCLASS(SceneTree, MainLoop)
public:
    using PhysicsNotification = std::function<void(double)>;
    using PhysicsProcessDriver = std::function<void(double, const PhysicsNotification&)>;

    SceneTree();

    ~SceneTree() override;

    [[nodiscard]] FORCE_INLINE Node* GetRoot() const { return root_; }

    [[nodiscard]] int GetNodeCount() const;

    void Initialize() override;

    void Finalize() override;

    bool PhysicsProcess(double time) override;

    void SetPhysicsProcessDriver(PhysicsProcessDriver driver);

    bool Process(double time) override;

    void RequestQuit();

    void ConfirmQuit();

    void CancelQuit();

    [[nodiscard]] FORCE_INLINE bool IsQuitRequested() const { return quit_requested_; }

    [[nodiscard]] FORCE_INLINE double GetPhysicsProcessTime() const { return physics_process_time_; }

    [[nodiscard]] FORCE_INLINE double GetProcessTime() const { return process_time_; }

    [[nodiscard]] bool HasGroup(std::string_view group, const Node* scope_root = nullptr) const;

    [[nodiscard]] std::size_t GetGroupNodeCount(std::string_view group, const Node* scope_root = nullptr) const;

    [[nodiscard]] std::vector<std::string> GetGroupNames(const Node* scope_root = nullptr) const;

    [[nodiscard]] std::vector<Node*> GetNodesInGroup(std::string_view group, const Node* scope_root = nullptr) const;

    [[nodiscard]] Node* GetFirstNodeInGroup(std::string_view group, const Node* scope_root = nullptr) const;

    [[nodiscard]] std::vector<Node*> GetNodesByType(
            const Type& type,
            const Node* scope_root = nullptr,
            NodeTypeMatchMode match_mode = NodeTypeMatchMode::IncludeDerived) const;

    [[nodiscard]] std::vector<Node*> GetNodesByType(
            std::string_view type_name,
            const Node* scope_root = nullptr,
            NodeTypeMatchMode match_mode = NodeTypeMatchMode::IncludeDerived) const;

    template <typename T>
    [[nodiscard]] std::vector<T*> GetNodesByType(
            const Node* scope_root = nullptr,
            NodeTypeMatchMode match_mode = NodeTypeMatchMode::IncludeDerived) const {
        static_assert(std::is_base_of_v<Node, T>, "T must derive from Node");
        const std::vector<Node*> raw = GetNodesByType(Type::get<T>(), scope_root, match_mode);
        std::vector<T*> typed;
        typed.reserve(raw.size());
        for (Node* node : raw) {
            if (auto* casted = Object::PointerCastTo<T>(node)) {
                typed.push_back(casted);
            }
        }
        return typed;
    }

private:
    struct TransparentStringHash {
        using is_transparent = void;

        std::size_t operator()(std::string_view value) const noexcept {
            return std::hash<std::string_view>{}(value);
        }

        std::size_t operator()(const std::string& value) const noexcept {
            return std::hash<std::string_view>{}(value);
        }

        std::size_t operator()(const char* value) const noexcept {
            return std::hash<std::string_view>{}(value);
        }
    };

    struct TransparentStringEqual {
        using is_transparent = void;

        bool operator()(std::string_view lhs, std::string_view rhs) const noexcept {
            return lhs == rhs;
        }
    };

    struct NodeBucket {
        std::vector<Node*> nodes;
        std::unordered_map<Node*, std::size_t> positions;
        bool order_dirty = false;
        std::uint64_t sorted_structure_epoch = 0;
    };

    void NotifyPhysicsProcess(double time);
    void TeardownRoot(bool delete_root);
    void OnRootNodePreDelete(Node* node);
    void OnRootNodeDestroyed(Node* node);

    void RegisterNodeInTree(Node* node);
    void UnregisterNodeFromTree(Node* node);
    void RegisterNodeInGroup(Node* node, std::string_view group);
    void UnregisterNodeFromGroup(Node* node, std::string_view group);
    void OnNodeTreeOrderChanged();

    static void InsertIntoBucket(NodeBucket& bucket, Node* node);
    static bool RemoveFromBucket(NodeBucket& bucket, Node* node);
    [[nodiscard]] bool IsValidScopeRoot(const Node* scope_root) const;
    void EnsureTreeOrderCache() const;
    void EnsureBucketSorted(NodeBucket& bucket) const;
    void CollectBucketSlice(NodeBucket& bucket,
                            const Node* scope_root,
                            std::vector<Node*>* out_nodes) const;

private:
    friend class Node;

    bool quit_ = false;
    bool quit_requested_ = false;
    bool tearing_down_root_ = false;

    Node* root_ = nullptr;
    int node_count_ = 0;

    std::uint64_t tree_structure_epoch_ = 1;
    mutable std::uint64_t cached_order_epoch_ = 0;
    mutable std::unordered_map<std::string, NodeBucket, TransparentStringHash, TransparentStringEqual> groups_;
    mutable std::unordered_map<Type, NodeBucket> types_;

    double physics_process_time_ = 0.0;
    double process_time_ = 0.0;
    PhysicsProcessDriver physics_process_driver_;
};

}
