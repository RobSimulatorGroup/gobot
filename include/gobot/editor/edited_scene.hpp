#pragma once

#include "gobot/scene/node.hpp"
#include "gobot/core/io/resource.hpp"
#include "gobot/scene/resources/packed_scene.hpp"

namespace gobot {

class Node3D;

class GOBOT_EXPORT EditedScene : public Node {
    GOBCLASS(EditedScene, Node)
public:
    EditedScene();

    Node3D* GetRoot() const { return root_; }

    bool NewScene();

    Ref<PackedScene> Pack() const;

    Ref<PackedScene> Pack(PackedScene::PackMode mode) const;

    bool SaveToPath(const std::string& path) const;

    bool ExportFlattenedSnapshot(const std::string& path,
                                 FlattenedExportReport* out_report = nullptr) const;

    bool LoadFromPath(const std::string& path);

    bool LoadFromPath(const std::string& path, bool default_robot_motion_mode);

    Node3D* AddSceneFromPath(const std::string& path);

private:
    bool SetRoot(Node3D* root);

    Node3D* root_{nullptr};
};

}
