#pragma once

#include "gobot/core/math/geometry.hpp"
#include "gobot/core/rid.hpp"
#include "gobot/rendering/renderer_debug_draw.hpp"
#include "gobot/rendering/scene_render_items.hpp"

#include "gobot_export.h"

#include <vector>

struct ImDrawList;
struct ImVec2;

namespace gobot {

class Camera3D;
class Node;
struct PhysicsSceneState;
struct PhysicsWorldSettings;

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

    Node* PickNode(Node* scene_root,
                   const Camera3D* camera,
                   const ImVec2& viewport_position,
                   const ImVec2& viewport_size,
                   const ImVec2& mouse_position,
                   Vector3* hit_point = nullptr,
                   bool prefer_mesh = false,
                   bool surface_only = false) const;

    static bool ComputeNodeWorldBounds(const Node* node,
                                       Vector3* out_min,
                                       Vector3* out_max);

    void RenderOverlay(const Node* scene_root,
                       const Camera3D* camera,
                       const ImVec2& viewport_position,
                       const ImVec2& viewport_size,
                       ImDrawList* draw_list,
                       const Node* hovered_node,
                       const Node* motion_target_node,
                       bool show_joint_handles = true);
};

}
