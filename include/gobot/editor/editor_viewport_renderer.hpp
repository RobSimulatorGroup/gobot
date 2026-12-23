#pragma once

#include "gobot/core/math/geometry.hpp"
#include "gobot/core/rid.hpp"
#include "gobot/rendering/renderer_debug_draw.hpp"
#include "gobot/rendering/scene_render_items.hpp"

#include "gobot_export.h"

#include <unordered_set>
#include <vector>

struct ImDrawList;
struct ImVec2;

namespace gobot {

class Camera3D;
class Joint3D;
class Node;
struct PhysicsSceneState;
struct PhysicsWorldSettings;

enum class JointHandleDisplayMode {
    SelectedChain,
    All,
    Hidden,
};

class GOBOT_EXPORT EditorViewportRenderer {
public:
    void Render(const RID& viewport,
                const Node* scene_root,
                const Camera3D* camera,
                const PhysicsSceneState* physics_state = nullptr,
                const PhysicsWorldSettings* physics_settings = nullptr,
                const std::vector<DebugArrow>& debug_arrows = {},
                bool show_collision_debug = true,
                const std::vector<VisualMeshRenderItem>& overlay_meshes = {},
                const DebugPrimitivesData* debug_primitives = nullptr);

    std::vector<DebugArrow> CollectVelocityCommandDebugArrows(const Node* scene_root) const;

    static bool ShouldShowJointHandle(const Joint3D* joint,
                                      JointHandleDisplayMode mode,
                                      const Node* primary_selected_node,
                                      const std::unordered_set<const Node*>& selected_nodes,
                                      const Node* hovered_node = nullptr,
                                      const Node* motion_target_node = nullptr);

    Node* PickNode(Node* scene_root,
                   const Camera3D* camera,
                   const ImVec2& viewport_position,
                   const ImVec2& viewport_size,
                   const ImVec2& mouse_position,
                   Vector3* hit_point = nullptr,
                   bool prefer_mesh = false,
                   bool surface_only = false,
                   JointHandleDisplayMode joint_handle_mode = JointHandleDisplayMode::All,
                   const Node* motion_target_node = nullptr) const;

    static bool ComputeNodeWorldBounds(const Node* node,
                                       Vector3* out_min,
                                       Vector3* out_max);

    static bool ScreenPointToWorldRay(const Camera3D* camera,
                                      const ImVec2& viewport_position,
                                      const ImVec2& viewport_size,
                                      const ImVec2& mouse_position,
                                      Vector3* out_origin,
                                      Vector3* out_direction);

    static bool ProjectWorldPoint(const Camera3D* camera,
                                  const Vector3& world_point,
                                  const ImVec2& viewport_position,
                                  const ImVec2& viewport_size,
                                  ImVec2* out_screen);

    void RenderOverlay(const Node* scene_root,
                       const Camera3D* camera,
                       const ImVec2& viewport_position,
                       const ImVec2& viewport_size,
                       ImDrawList* draw_list,
                       const Node* hovered_node,
                       const Node* motion_target_node,
                       bool show_joint_handles = true,
                       JointHandleDisplayMode joint_handle_mode = JointHandleDisplayMode::SelectedChain);
};

}
