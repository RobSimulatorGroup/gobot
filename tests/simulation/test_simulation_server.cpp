#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <thread>
#include <vector>

#include <gobot/scene/collision_shape_3d.hpp>
#include <gobot/scene/joint_3d.hpp>
#include <gobot/scene/link_3d.hpp>
#include <gobot/scene/robot_3d.hpp>
#include <gobot/scene/resources/box_shape_3d.hpp>
#include <gobot/scene/resources/capsule_shape_3d.hpp>
#include <gobot/scene/resources/physics_material_3d.hpp>
#include <gobot/scene/scene_command.hpp>
#include <gobot/scene/scene_tree.hpp>
#include <gobot/physics/backends/mujoco_physics_world.hpp>
#include <gobot/simulation/simulation_contact_state.hpp>
#include <gobot/simulation/simulation_server.hpp>

namespace gobot {

class CountingPhysicsNode : public Node {
    GOBCLASS(CountingPhysicsNode, Node)

public:
    void NotificationCallBack(NotificationType notification) {
        if (notification != NotificationType::PhysicsProcess) {
            return;
        }
        ++physics_process_count;
        physics_process_deltas.push_back(GetPhysicsProcessDeltaTime());
    }

    int physics_process_count{0};
    std::vector<double> physics_process_deltas;
};

class TestExternalSimulationDriver final : public ExternalSimulationDriver {
    GOBCLASS(TestExternalSimulationDriver, ExternalSimulationDriver)

public:
    bool Step(RealType fixed_delta) override {
        ++step_count;
        last_fixed_delta = fixed_delta;
        step_deltas.push_back(fixed_delta);
        if (asynchronous) ready = false;
        return step_result;
    }

    bool Reset() override {
        ++reset_count;
        if (reset_result && asynchronous) {
            ready = false;
            completion.reset();
        }
        if (reset_callback) {
            reset_callback();
        }
        return reset_result;
    }

    void OnSessionClockEpochChanged(std::uint64_t session_clock_epoch) override {
        notified_clock_epoch = session_clock_epoch;
        ++epoch_notification_count;
        if (epoch_changed_callback) {
            epoch_changed_callback(session_clock_epoch);
        }
    }

    bool SyncScene() override {
        ++sync_count;
        if (sync_callback) {
            sync_callback();
        }
        return sync_result;
    }

    void Close() override {
        ++close_count;
        if (close_callback) {
            close_callback();
        }
    }

    const std::string& GetLastError() const override {
        return last_error;
    }

    std::shared_ptr<const SimulationStateFrame> CaptureStateFrame() const override {
        if (throw_in_capture_frame) {
            throw std::runtime_error("injected CaptureStateFrame failure");
        }
        return frame;
    }
    std::shared_ptr<const SimulationStateFrame> frame;
    bool throw_in_capture_frame{false};

    bool IsAsynchronous() const override { return asynchronous; }
    bool CanRequestStep() override { return ready; }
    std::optional<ExternalSimulationCompletion> PollCompletion() override {
        auto result = std::move(completion);
        completion.reset();
        if (result) ready = true;
        return result;
    }

    bool asynchronous{false};
    bool ready{false};
    std::optional<ExternalSimulationCompletion> completion;

    int step_count{0};
    int reset_count{0};
    int sync_count{0};
    int close_count{0};
    std::uint64_t notified_clock_epoch{0};
    int epoch_notification_count{0};
    RealType last_fixed_delta{0.0};
    std::vector<RealType> step_deltas;
    std::string last_error;
    bool step_result{true};
    bool reset_result{true};
    bool sync_result{true};
    std::function<void()> reset_callback;
    std::function<void()> sync_callback;
    std::function<void()> close_callback;
    std::function<void(std::uint64_t)> epoch_changed_callback;
};

} // namespace gobot

namespace {

gobot::Robot3D* CreateRobotScene() {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");

    auto* base_link = gobot::Object::New<gobot::Link3D>();
    base_link->SetName("base");

    auto* joint = gobot::Object::New<gobot::Joint3D>();
    joint->SetName("joint");
    joint->SetJointType(gobot::JointType::Revolute);
    joint->SetParentLink("base");
    joint->SetChildLink("tip");
    joint->SetAxis({0.0, 0.0, 1.0});
    joint->SetLowerLimit(-1.0);
    joint->SetUpperLimit(1.0);
    joint->SetJointPosition(0.25);

    auto* tip_link = gobot::Object::New<gobot::Link3D>();
    tip_link->SetName("tip");

    robot->AddChild(base_link);
    robot->AddChild(joint);
    joint->AddChild(tip_link);
    return robot;
}

gobot::Robot3D* CreateTwoJointRobotScene() {
    auto* robot = CreateRobotScene();
    auto* first_joint = gobot::Object::PointerCastTo<gobot::Joint3D>(robot->GetChild(1));
    auto* tip_link = first_joint == nullptr ? nullptr : gobot::Object::PointerCastTo<gobot::Link3D>(first_joint->GetChild(0));
    if (tip_link == nullptr) {
        return robot;
    }

    auto* second_joint = gobot::Object::New<gobot::Joint3D>();
    second_joint->SetName("second_joint");
    second_joint->SetJointType(gobot::JointType::Revolute);
    second_joint->SetParentLink("tip");
    second_joint->SetChildLink("foot");
    second_joint->SetAxis({0.0, 1.0, 0.0});
    second_joint->SetLowerLimit(-2.0);
    second_joint->SetUpperLimit(2.0);

    auto* foot_link = gobot::Object::New<gobot::Link3D>();
    foot_link->SetName("foot");

    tip_link->AddChild(second_joint);
    second_joint->AddChild(foot_link);
    return robot;
}

gobot::CollisionShape3D* CreateBoxCollision(const std::string& name,
                                            const gobot::Vector3& size) {
    auto* collision = gobot::Object::New<gobot::CollisionShape3D>();
    collision->SetName(name);
    auto shape = gobot::MakeRef<gobot::BoxShape3D>();
    shape->SetSize(size);
    collision->SetShape(shape);
    return collision;
}

gobot::Affine3 ComputeTransformFromRoot(const gobot::Node3D* node) {
    if (node == nullptr) {
        return gobot::Affine3::Identity();
    }

    gobot::Affine3 transform = node->GetTransform();
    const gobot::Node* parent = node->GetParent();
    while (parent != nullptr) {
        if (auto* parent_3d = gobot::Object::PointerCastTo<gobot::Node3D>(parent)) {
            transform = parent_3d->GetTransform() * transform;
        }
        parent = parent->GetParent();
    }
    return transform;
}

gobot::Affine3 GetGlobalOrRootTransform(const gobot::Node3D* node) {
    if (node == nullptr) {
        return gobot::Affine3::Identity();
    }
    if (node->IsInsideTree()) {
        return node->GetGlobalTransform();
    }
    return ComputeTransformFromRoot(node);
}

gobot::Link3D* FindLinkByName(gobot::Node* node, const std::string& name) {
    if (node == nullptr) {
        return nullptr;
    }
    if (auto* link = gobot::Object::PointerCastTo<gobot::Link3D>(node);
        link != nullptr && link->GetName() == name) {
        return link;
    }

    for (std::size_t i = 0; i < node->GetChildCount(); ++i) {
        if (auto* found = FindLinkByName(node->GetChild(static_cast<int>(i)), name)) {
            return found;
        }
    }
    return nullptr;
}

gobot::Robot3D* CreateOffsetHingePendulumScene() {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("pendulum");

    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetRole(gobot::LinkRole::VirtualRoot);

    auto* joint = gobot::Object::New<gobot::Joint3D>();
    joint->SetName("hinge");
    joint->SetJointType(gobot::JointType::Continuous);
    joint->SetParentLink("base");
    joint->SetChildLink("pole");
    joint->SetAxis({0.0, 1.0, 0.0});
    joint->SetJointPosition(0.2);

    auto* pole = gobot::Object::New<gobot::Link3D>();
    pole->SetName("pole");
    pole->SetPosition({0.0, 0.0, 0.5});
    pole->SetHasInertial(true);
    pole->SetMass(0.1);
    pole->SetCenterOfMass({0.0, 0.0, 0.0});
    pole->SetInertiaDiagonal({0.003, 0.003, 0.0002});
    pole->AddChild(CreateBoxCollision("pole_collision", {0.05, 0.05, 1.0}));

    robot->AddChild(base);
    base->AddChild(joint);
    joint->AddChild(pole);
    return robot;
}

gobot::Robot3D* CreateActuatedLimitedHingeScene() {
    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("limited");

    auto* base = gobot::Object::New<gobot::Link3D>();
    base->SetName("base");
    base->SetRole(gobot::LinkRole::VirtualRoot);

    auto* joint = gobot::Object::New<gobot::Joint3D>();
    joint->SetName("calf");
    joint->SetJointType(gobot::JointType::Revolute);
    joint->SetParentLink("base");
    joint->SetChildLink("tip");
    joint->SetAxis({0.0, 1.0, 0.0});
    joint->SetLowerLimit(-2.818);
    joint->SetUpperLimit(-0.888);
    joint->SetJointPosition(-2.0);
    joint->SetInitialPosition(-2.0);
    joint->SetDriveMode(gobot::JointDriveMode::Position);
    joint->SetDriveStiffness(40.0);
    joint->SetControlLowerLimit(-2.818);
    joint->SetControlUpperLimit(-0.888);
    joint->SetForceLowerLimit(-40.0);
    joint->SetForceUpperLimit(40.0);

    auto* tip = gobot::Object::New<gobot::Link3D>();
    tip->SetName("tip");
    tip->SetPosition({0.0, 0.0, -0.25});
    tip->SetHasInertial(true);
    tip->SetMass(0.2);
    tip->SetInertiaDiagonal({0.002, 0.002, 0.002});

    robot->AddChild(base);
    base->AddChild(joint);
    joint->AddChild(tip);
    return robot;
}

gobot::Node3D* CreateSceneWithRobotAndGround(gobot::Robot3D* robot, gobot::CollisionShape3D** ground_out = nullptr) {
    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("scene");

    auto* ground = CreateBoxCollision("ground", {4.0, 4.0, 0.1});
    ground->SetPosition({0.0, 0.0, -0.05});
    auto material = gobot::MakeRef<gobot::PhysicsMaterial3D>();
    material->SetSlidingFriction(1.0);
    material->SetTorsionalFriction(0.005);
    material->SetRollingFriction(0.0001);
    material->SetContactCompliance(0.012 * 0.012);
    material->SetContactDamping(0.8);
    ground->SetPhysicsMaterial(material);
    ground->SetCollisionLayer(3);
    ground->SetCollisionMask(5);

    root->AddChild(ground);
    root->AddChild(robot);
    if (ground_out != nullptr) {
        *ground_out = ground;
    }
    return root;
}

} // namespace

TEST(TestSimulationServer, builds_world_from_scene_and_steps_with_fixed_time_step) {
    gobot::SimulationServer simulation_server;
    simulation_server.SetFixedTimeStep(0.1);
    simulation_server.SetPaused(false);

    gobot::Robot3D* robot = CreateRobotScene();
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));
    ASSERT_TRUE(simulation_server.HasWorld());
    ASSERT_TRUE(simulation_server.GetWorld().IsValid());
    EXPECT_EQ(simulation_server.GetWorld()->GetBackendType(), gobot::PhysicsBackendType::Null);
    EXPECT_EQ(simulation_server.GetFrameCount(), 0);
    EXPECT_DOUBLE_EQ(simulation_server.GetSimulationTime(), 0.0);

    EXPECT_EQ(simulation_server.Step(0.25), 2);
    EXPECT_EQ(simulation_server.GetLastStepCount(), 2);
    EXPECT_EQ(simulation_server.GetFrameCount(), 2);
    EXPECT_NEAR(simulation_server.GetSimulationTime(), 0.2, CMP_EPSILON);
    EXPECT_NEAR(simulation_server.GetAccumulator(), 0.05, CMP_EPSILON);

    EXPECT_EQ(simulation_server.Step(0.05), 1);
    EXPECT_EQ(simulation_server.GetLastStepCount(), 1);
    EXPECT_EQ(simulation_server.GetFrameCount(), 3);
    EXPECT_NEAR(simulation_server.GetSimulationTime(), 0.3, CMP_EPSILON);
    EXPECT_NEAR(simulation_server.GetAccumulator(), 0.0, CMP_EPSILON);

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, step_invokes_fixed_callback_before_each_world_step) {
    gobot::SimulationServer simulation_server;
    simulation_server.SetFixedTimeStep(0.002);
    simulation_server.SetMaxSubSteps(8);
    simulation_server.SetPaused(false);

    gobot::Robot3D* robot = CreateRobotScene();
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));

    int callback_count = 0;
    std::vector<double> callback_deltas;
    std::vector<std::uint64_t> frame_counts_before_step;
    EXPECT_EQ(simulation_server.Step(0.016, [&](gobot::RealType fixed_delta) {
        ++callback_count;
        callback_deltas.push_back(static_cast<double>(fixed_delta));
        frame_counts_before_step.push_back(simulation_server.GetFrameCount());
    }), 8);

    EXPECT_EQ(callback_count, 8);
    ASSERT_EQ(callback_deltas.size(), 8);
    ASSERT_EQ(frame_counts_before_step.size(), 8);
    for (std::size_t index = 0; index < callback_deltas.size(); ++index) {
        EXPECT_NEAR(callback_deltas[index], 0.002, CMP_EPSILON);
        EXPECT_EQ(frame_counts_before_step[index], index);
    }
    EXPECT_EQ(simulation_server.GetFrameCount(), 8);
    EXPECT_NEAR(simulation_server.GetSimulationTime(), 0.016, CMP_EPSILON);
    EXPECT_NEAR(simulation_server.GetAccumulator(), 0.0, CMP_EPSILON);

    callback_count = 0;
    EXPECT_EQ(simulation_server.Step(0.001, [&](gobot::RealType) {
        ++callback_count;
    }), 0);
    EXPECT_EQ(callback_count, 0);
    EXPECT_EQ(simulation_server.GetFrameCount(), 8);
    EXPECT_NEAR(simulation_server.GetAccumulator(), 0.001, CMP_EPSILON);

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, scene_tree_physics_notifications_follow_fixed_substeps_when_world_runs) {
    gobot::SceneTree tree;
    tree.Initialize();

    auto* counter = gobot::Object::New<gobot::CountingPhysicsNode>();
    counter->SetName("counter");
    tree.GetRoot()->AddChild(counter);

    gobot::SimulationServer simulation_server;
    tree.SetPhysicsProcessDriver([&](double delta, const gobot::SceneTree::PhysicsNotification& notify) {
        simulation_server.Step(static_cast<gobot::RealType>(delta), notify);
    });
    simulation_server.SetFixedTimeStep(0.002);
    simulation_server.SetMaxSubSteps(8);
    simulation_server.SetPaused(false);

    gobot::Robot3D* robot = CreateRobotScene();
    tree.GetRoot()->AddChild(robot);
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));

    tree.PhysicsProcess(0.016);

    EXPECT_EQ(counter->physics_process_count, 8);
    ASSERT_EQ(counter->physics_process_deltas.size(), 8);
    for (double delta : counter->physics_process_deltas) {
        EXPECT_NEAR(delta, 0.002, CMP_EPSILON);
    }
    EXPECT_EQ(simulation_server.GetFrameCount(), 8);

    tree.PhysicsProcess(0.001);
    EXPECT_EQ(counter->physics_process_count, 8);
    EXPECT_EQ(simulation_server.GetFrameCount(), 8);

    simulation_server.ClearWorld();
    tree.Finalize();
}

TEST(TestSimulationServer, scene_tree_without_driver_never_steps_another_context_world) {
    gobot::SimulationServer server;
    auto* robot = CreateRobotScene();
    ASSERT_TRUE(server.BuildWorldFromScene(robot));
    server.SetPaused(false);
    gobot::SceneTree tree;
    tree.Initialize();
    auto* counter = gobot::Object::New<gobot::CountingPhysicsNode>();
    tree.GetRoot()->AddChild(counter);
    tree.PhysicsProcess(0.016);
    EXPECT_EQ(server.GetFrameCount(), 0);
    EXPECT_EQ(counter->physics_process_count, 1);
    EXPECT_NEAR(counter->physics_process_deltas[0], 0.016, 1e-8);
    tree.Finalize();
    server.ClearWorld();
    gobot::Node::Delete(robot);
}

TEST(TestSimulationServer, scene_tree_driver_can_be_replaced_during_dispatch) {
    gobot::SceneTree tree;
    tree.Initialize();
    auto* counter = gobot::Object::New<gobot::CountingPhysicsNode>();
    tree.GetRoot()->AddChild(counter);
    tree.SetPhysicsProcessDriver([&](double, const gobot::SceneTree::PhysicsNotification& notify) {
        tree.SetPhysicsProcessDriver({});
        notify(0.002);
        notify(0.002);
    });
    tree.PhysicsProcess(0.016);
    tree.PhysicsProcess(0.016);
    EXPECT_EQ(counter->physics_process_count, 3);
    ASSERT_EQ(counter->physics_process_deltas.size(), 3);
    EXPECT_NEAR(counter->physics_process_deltas[0], 0.002, 1e-8);
    EXPECT_NEAR(counter->physics_process_deltas[2], 0.016, 1e-8);
    tree.Finalize();
}

TEST(TestSimulationServer, paused_step_does_not_advance_but_step_once_does) {
    gobot::SimulationServer simulation_server;
    simulation_server.SetFixedTimeStep(0.02);

    gobot::Robot3D* robot = CreateRobotScene();
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));
    EXPECT_TRUE(simulation_server.IsPaused());

    EXPECT_EQ(simulation_server.Step(1.0), 0);
    EXPECT_EQ(simulation_server.GetLastStepCount(), 0);
    EXPECT_EQ(simulation_server.GetFrameCount(), 0);
    EXPECT_DOUBLE_EQ(simulation_server.GetSimulationTime(), 0.0);

    ASSERT_TRUE(simulation_server.StepOnce());
    EXPECT_EQ(simulation_server.GetLastStepCount(), 1);
    EXPECT_EQ(simulation_server.GetFrameCount(), 1);
    EXPECT_NEAR(simulation_server.GetSimulationTime(), 0.02, CMP_EPSILON);
    EXPECT_NEAR(simulation_server.GetAccumulator(), 0.0, CMP_EPSILON);

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, reset_clears_clock_without_rebuilding_world) {
    gobot::SimulationServer simulation_server;
    simulation_server.SetFixedTimeStep(0.1);
    simulation_server.SetPaused(false);

    gobot::Robot3D* robot = CreateRobotScene();
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));
    EXPECT_EQ(simulation_server.Step(0.3), 3);
    EXPECT_EQ(simulation_server.GetFrameCount(), 3);

    ASSERT_TRUE(simulation_server.Reset());
    EXPECT_TRUE(simulation_server.HasWorld());
    EXPECT_EQ(simulation_server.GetLastStepCount(), 0);
    EXPECT_EQ(simulation_server.GetFrameCount(), 0);
    EXPECT_DOUBLE_EQ(simulation_server.GetSimulationTime(), 0.0);
    EXPECT_DOUBLE_EQ(simulation_server.GetAccumulator(), 0.0);

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, syncs_world_joint_state_to_motion_mode_robot) {
    gobot::SimulationServer simulation_server;

    gobot::Robot3D* robot = CreateRobotScene();
    auto* joint = gobot::Object::PointerCastTo<gobot::Joint3D>(robot->GetChild(1));
    ASSERT_NE(joint, nullptr);

    robot->SetMode(gobot::RobotMode::Motion);
    joint->SetJointPosition(0.0);

    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));
    EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 0.0);

    ASSERT_TRUE(simulation_server.SyncSceneFromWorld());
    EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 0.0);

    joint->SetJointPosition(0.75);
    ASSERT_TRUE(simulation_server.Reset());
    EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 0.0);

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, scene_sync_rejects_deleted_compiled_scene_root) {
    gobot::SimulationServer simulation_server;

    auto* root = gobot::Object::New<gobot::Node3D>();
    root->SetName("scene");
    root->AddChild(CreateRobotScene());
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(root));
    ASSERT_EQ(simulation_server.GetSceneRoot(), root);

    gobot::Object::Delete(root);

    EXPECT_EQ(simulation_server.GetSceneRoot(), nullptr);
    EXPECT_FALSE(simulation_server.SyncSceneFromWorld());
    EXPECT_NE(simulation_server.GetLastError().find("scene root is no longer alive"),
              std::string::npos);
    simulation_server.ClearWorld();
}

TEST(TestSimulationServer, scene_sync_rejects_deleted_bound_link) {
    gobot::SimulationServer simulation_server;

    gobot::Robot3D* robot = CreateRobotScene();
    auto* base = gobot::Object::PointerCastTo<gobot::Link3D>(robot->GetChild(0));
    ASSERT_NE(base, nullptr);
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));

    gobot::Object::Delete(base);

    EXPECT_FALSE(simulation_server.SyncSceneFromWorld());
    EXPECT_NE(simulation_server.GetLastError().find("link 'robot.base'"),
              std::string::npos);
    simulation_server.ClearWorld();
    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, scene_sync_rejects_bound_joint_moved_outside_compiled_root) {
    gobot::SimulationServer simulation_server;

    gobot::Robot3D* robot = CreateRobotScene();
    auto* joint = gobot::Object::PointerCastTo<gobot::Joint3D>(robot->GetChild(1));
    ASSERT_NE(joint, nullptr);
    auto* tip = gobot::Object::PointerCastTo<gobot::Link3D>(joint->GetChild(0));
    ASSERT_NE(tip, nullptr);
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));

    joint->RemoveChild(tip);
    robot->AddChild(tip);
    robot->RemoveChild(joint);

    EXPECT_FALSE(simulation_server.SyncSceneFromWorld());
    EXPECT_NE(simulation_server.GetLastError().find("joint 'robot.joint'"),
              std::string::npos);
    simulation_server.ClearWorld();
    gobot::Object::Delete(joint);
    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, can_defer_scene_sync_until_explicit_request) {
    gobot::SimulationServer simulation_server;

    gobot::Robot3D* robot = CreateRobotScene();
    auto* joint = gobot::Object::PointerCastTo<gobot::Joint3D>(robot->GetChild(1));
    ASSERT_NE(joint, nullptr);

    robot->SetMode(gobot::RobotMode::Motion);
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));
    ASSERT_TRUE(simulation_server.GetWorld().IsValid());

    gobot::PhysicsSceneState moved_state = simulation_server.GetWorld()->GetSceneState();
    ASSERT_EQ(moved_state.robots.size(), 1);
    ASSERT_GE(moved_state.robots[0].joints.size(), 1);
    moved_state.robots[0].joints[0].position = 0.8;
    ASSERT_TRUE(simulation_server.GetWorld()->RestoreCompatibleState(moved_state));

    simulation_server.SetSyncSceneOnFixedStep(false);
    ASSERT_TRUE(simulation_server.StepOnce());
    EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 0.25);

    ASSERT_TRUE(simulation_server.SyncSceneFromWorld());
    EXPECT_NEAR(joint->GetJointPosition(), 0.8, CMP_EPSILON);

    simulation_server.SetSyncSceneOnFixedStep(true);
    moved_state = simulation_server.GetWorld()->GetSceneState();
    moved_state.robots[0].joints[0].position = 0.2;
    ASSERT_TRUE(simulation_server.GetWorld()->RestoreCompatibleState(moved_state));
    ASSERT_TRUE(simulation_server.StepOnce());
    EXPECT_NEAR(joint->GetJointPosition(), 0.2, CMP_EPSILON);

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, syncs_world_link_transform_to_motion_mode_robot) {
    gobot::SimulationServer simulation_server;

    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");

    auto* floating_joint = gobot::Object::New<gobot::Joint3D>();
    floating_joint->SetName("floating_base_joint");
    floating_joint->SetJointType(gobot::JointType::Floating);
    floating_joint->SetChildLink("base");

    auto* base_link = gobot::Object::New<gobot::Link3D>();
    base_link->SetName("base");
    base_link->SetPosition({9.0, 9.0, 9.0});

    robot->AddChild(floating_joint);
    floating_joint->AddChild(base_link);
    ASSERT_NE(base_link, nullptr);

    robot->SetMode(gobot::RobotMode::Motion);

    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));
    ASSERT_TRUE(simulation_server.SyncSceneFromWorld());
    EXPECT_TRUE(base_link->GetTransform().translation().isApprox(gobot::Vector3(9.0, 9.0, 9.0), CMP_EPSILON));

    base_link->SetPosition({0.0, 0.0, 0.0});
    ASSERT_TRUE(simulation_server.Reset());
    EXPECT_TRUE(base_link->GetTransform().translation().isApprox(gobot::Vector3(9.0, 9.0, 9.0), CMP_EPSILON));

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, syncs_floating_joint_transform_to_motion_mode_robot) {
    gobot::SimulationServer simulation_server;

    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");

    auto* floating_joint = gobot::Object::New<gobot::Joint3D>();
    floating_joint->SetName("floating_base_joint");
    floating_joint->SetJointType(gobot::JointType::Floating);
    floating_joint->SetChildLink("base");
    floating_joint->SetPosition({1.0, 2.0, 3.0});

    auto* base_link = gobot::Object::New<gobot::Link3D>();
    base_link->SetName("base");
    base_link->SetPosition({0.0, 0.0, 0.5});

    robot->AddChild(floating_joint);
    floating_joint->AddChild(base_link);
    robot->SetMode(gobot::RobotMode::Motion);

    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));

    gobot::PhysicsSceneState moved_state = simulation_server.GetWorld()->GetSceneState();
    ASSERT_EQ(moved_state.robots.size(), 1);
    ASSERT_EQ(moved_state.robots[0].links.size(), 1);
    moved_state.robots[0].links[0].global_transform.translation() = gobot::Vector3(4.0, 5.0, 6.0);
    ASSERT_TRUE(simulation_server.GetWorld()->RestoreCompatibleState(moved_state));

    ASSERT_TRUE(simulation_server.SyncSceneFromWorld());
    EXPECT_TRUE(floating_joint->GetTransform().translation().isApprox(
            gobot::Vector3(4.0, 5.0, 5.5), CMP_EPSILON));
    EXPECT_TRUE(base_link->GetTransform().translation().isApprox(
            gobot::Vector3(0.0, 0.0, 0.5), CMP_EPSILON));
    EXPECT_TRUE((floating_joint->GetTransform() * base_link->GetTransform()).translation().isApprox(
            gobot::Vector3(4.0, 5.0, 6.0), CMP_EPSILON));

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, syncs_backend_link_pose_to_non_base_link_scene_transform) {
    gobot::SimulationServer simulation_server;
    auto* tree = gobot::SceneTree::New<gobot::SceneTree>();
    tree->Initialize();

    gobot::Robot3D* robot = CreateTwoJointRobotScene();
    auto* tip = FindLinkByName(robot, "tip");
    auto* foot = FindLinkByName(robot, "foot");
    ASSERT_NE(tip, nullptr);
    ASSERT_NE(foot, nullptr);
    auto* foot_collision = CreateBoxCollision("foot_collision", {0.1, 0.1, 0.1});
    foot->AddChild(foot_collision);
    tree->GetRoot()->AddChild(robot);
    robot->SetMode(gobot::RobotMode::Motion);

    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));
    gobot::PhysicsSceneState moved_state = simulation_server.GetWorld()->GetSceneState();
    ASSERT_EQ(moved_state.robots.size(), 1);
    ASSERT_GE(moved_state.robots[0].links.size(), 3);

    for (gobot::PhysicsLinkState& link_state : moved_state.robots[0].links) {
        if (link_state.link_name == "tip") {
            link_state.global_transform = gobot::Affine3::Identity();
            link_state.global_transform.translation() = gobot::Vector3(1.0, 2.0, 3.0);
        } else if (link_state.link_name == "foot") {
            link_state.global_transform = gobot::Affine3::Identity();
            link_state.global_transform.translation() = gobot::Vector3(4.0, 5.0, 6.0);
        }
    }
    ASSERT_TRUE(simulation_server.GetWorld()->RestoreCompatibleState(moved_state));
    ASSERT_TRUE(simulation_server.SyncSceneFromWorld());

    EXPECT_TRUE(ComputeTransformFromRoot(tip).translation().isApprox(gobot::Vector3(1.0, 2.0, 3.0),
                                                                      CMP_EPSILON));
    EXPECT_TRUE(GetGlobalOrRootTransform(foot).translation().isApprox(gobot::Vector3(4.0, 5.0, 6.0),
                                                                       CMP_EPSILON));
    EXPECT_TRUE(GetGlobalOrRootTransform(foot_collision).translation().isApprox(gobot::Vector3(4.0, 5.0, 6.0),
                                                                                CMP_EPSILON));

    tree->Finalize();
    gobot::SceneTree::Delete(tree);
}

TEST(TestSimulationServer, builds_runtime_scene_entities_with_base_articulation_and_control_types) {
    gobot::SimulationServer simulation_server;

    gobot::Robot3D* robot = CreateRobotScene();
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));
    const gobot::SimulationScene* runtime_scene = simulation_server.GetRuntimeScene();
    ASSERT_NE(runtime_scene, nullptr);
    ASSERT_EQ(runtime_scene->GetEntityCount(), 1);

    const gobot::SimulationEntity* entity = runtime_scene->GetEntity("robot");
    ASSERT_NE(entity, nullptr);
    EXPECT_TRUE(entity->IsFixedBase());
    EXPECT_FALSE(entity->IsFloatingBase());
    EXPECT_TRUE(entity->IsArticulated());
    EXPECT_TRUE(entity->IsActuated());
    EXPECT_TRUE(entity->HasJoint("joint"));
    EXPECT_TRUE(entity->HasLink("base"));
    EXPECT_TRUE(entity->HasControllableJoint("joint"));

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, reset_link_state_syncs_floating_base_to_motion_robot) {
    gobot::SimulationServer simulation_server;

    auto* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("robot");

    auto* floating_joint = gobot::Object::New<gobot::Joint3D>();
    floating_joint->SetName("floating_base_joint");
    floating_joint->SetJointType(gobot::JointType::Floating);
    floating_joint->SetChildLink("base");

    auto* base_link = gobot::Object::New<gobot::Link3D>();
    base_link->SetName("base");

    robot->AddChild(floating_joint);
    floating_joint->AddChild(base_link);
    robot->SetMode(gobot::RobotMode::Motion);

    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));
    ASSERT_NE(simulation_server.GetRuntimeScene(), nullptr);
    ASSERT_TRUE(simulation_server.GetRuntimeScene()->ResetLinkState("robot",
                                                                    "base",
                                                                    gobot::Vector3(1.0, 2.0, 3.0),
                                                                    gobot::Quaternion::Identity(),
                                                                    gobot::Vector3(0.1, 0.2, 0.3),
                                                                    gobot::Vector3(0.4, 0.5, 0.6)));
    ASSERT_TRUE(simulation_server.SyncSceneFromWorld());

    const gobot::PhysicsLinkState& link_state =
            simulation_server.GetWorld()->GetSceneState().robots[0].links[0];
    EXPECT_TRUE(link_state.global_transform.translation().isApprox(gobot::Vector3(1.0, 2.0, 3.0), CMP_EPSILON));
    EXPECT_TRUE(link_state.linear_velocity.isApprox(gobot::Vector3(0.1, 0.2, 0.3), CMP_EPSILON));
    EXPECT_TRUE(link_state.angular_velocity.isApprox(gobot::Vector3(0.4, 0.5, 0.6), CMP_EPSILON));
    EXPECT_TRUE(floating_joint->GetTransform().translation().isApprox(gobot::Vector3(1.0, 2.0, 3.0), CMP_EPSILON));

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, does_not_sync_world_joint_state_to_assembly_mode_robot) {
    gobot::SimulationServer simulation_server;

    gobot::Robot3D* robot = CreateRobotScene();
    auto* joint = gobot::Object::PointerCastTo<gobot::Joint3D>(robot->GetChild(1));
    ASSERT_NE(joint, nullptr);

    robot->SetMode(gobot::RobotMode::Motion);
    joint->SetJointPosition(0.0);
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));

    robot->SetMode(gobot::RobotMode::Assembly);
    joint->SetJointPosition(0.75);
    ASSERT_TRUE(simulation_server.Reset());
    EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 0.75);

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, sets_joint_control_targets_on_world) {
    gobot::SimulationServer simulation_server;

    gobot::Robot3D* robot = CreateRobotScene();
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));

    ASSERT_NE(simulation_server.GetRuntimeScene(), nullptr);
    ASSERT_TRUE(simulation_server.GetRuntimeScene()->SetJointPositionTarget("robot", "joint", 0.5));
    const gobot::PhysicsJointState& position_state =
            simulation_server.GetWorld()->GetSceneState().robots[0].joints[0];
    EXPECT_EQ(position_state.control_mode, gobot::PhysicsJointControlMode::Position);
    EXPECT_DOUBLE_EQ(position_state.target_position, 0.5);

    ASSERT_TRUE(simulation_server.GetRuntimeScene()->SetJointVelocityTarget("robot", "joint", 1.25));
    const gobot::PhysicsJointState& velocity_state =
            simulation_server.GetWorld()->GetSceneState().robots[0].joints[0];
    EXPECT_EQ(velocity_state.control_mode, gobot::PhysicsJointControlMode::Velocity);
    EXPECT_DOUBLE_EQ(velocity_state.target_velocity, 1.25);

    ASSERT_TRUE(simulation_server.GetRuntimeScene()->SetJointEffortTarget("robot", "joint", 2.5));
    const gobot::PhysicsJointState& effort_state =
            simulation_server.GetWorld()->GetSceneState().robots[0].joints[0];
    EXPECT_EQ(effort_state.control_mode, gobot::PhysicsJointControlMode::Effort);
    EXPECT_DOUBLE_EQ(effort_state.target_effort, 2.5);

    ASSERT_TRUE(simulation_server.GetRuntimeScene()->SetJointPassive("robot", "joint"));
    const gobot::PhysicsJointState& passive_state =
            simulation_server.GetWorld()->GetSceneState().robots[0].joints[0];
    EXPECT_EQ(passive_state.control_mode, gobot::PhysicsJointControlMode::Passive);

    EXPECT_FALSE(simulation_server.GetRuntimeScene()->SetJointPositionTarget("robot", "missing", 0.0));
    EXPECT_FALSE(simulation_server.GetRuntimeScene()->GetLastError().empty());

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, sets_batched_joint_control_modes_through_runtime_scene) {
    gobot::SimulationServer server;
    gobot::Robot3D* robot = CreateRobotScene();
    ASSERT_TRUE(server.BuildWorldFromScene(robot));
    auto* runtime = server.GetRuntimeScene();
    ASSERT_NE(runtime, nullptr);
    ASSERT_TRUE(runtime->SetEnvironmentJointControls(
            "robot", {"joint"}, gobot::PhysicsJointControlMode::Effort, {2.5}, 1));
    const auto& joint = server.GetWorld()->GetSceneState().robots[0].joints[0];
    EXPECT_EQ(joint.control_mode, gobot::PhysicsJointControlMode::Effort);
    EXPECT_DOUBLE_EQ(joint.target_effort, 2.5);
    ASSERT_TRUE(runtime->SetEnvironmentJointPositionTargets("robot", {"joint"}, {0.5}, 1));
    EXPECT_EQ(joint.control_mode, gobot::PhysicsJointControlMode::Position);
    EXPECT_DOUBLE_EQ(joint.target_position, 0.5);
    EXPECT_FALSE(runtime->SetEnvironmentJointControls(
            "missing", {"joint"}, gobot::PhysicsJointControlMode::Effort, {1.0}, 1));
    EXPECT_FALSE(runtime->GetLastError().empty());
    EXPECT_EQ(joint.control_mode, gobot::PhysicsJointControlMode::Position);
    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, invalidates_robot_controller_when_runtime_scene_session_changes) {
    gobot::SimulationServer simulation_server;

    gobot::Robot3D* robot = CreateRobotScene();
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));
    ASSERT_NE(simulation_server.GetRuntimeScene(), nullptr);

    gobot::RobotController stale_controller =
            simulation_server.GetRuntimeScene()->GetRobotController("robot");
    ASSERT_TRUE(stale_controller.IsValid());

    simulation_server.ClearWorld();
    EXPECT_FALSE(stale_controller.IsValid());
    EXPECT_FALSE(stale_controller.SetJointPositionTarget("joint", 0.75));
    EXPECT_EQ(stale_controller.GetLastError(), "Robot controller session is no longer active.");

    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));
    ASSERT_NE(simulation_server.GetRuntimeScene(), nullptr);
    EXPECT_FALSE(stale_controller.IsValid());

    gobot::RobotController current_controller =
            simulation_server.GetRuntimeScene()->GetRobotController("robot");
    ASSERT_TRUE(current_controller.IsValid());
    ASSERT_TRUE(current_controller.SetJointPositionTarget("joint", 0.5));
    EXPECT_DOUBLE_EQ(simulation_server.GetWorld()->GetSceneState().robots[0].joints[0].target_position,
                     0.5);

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, maps_normalized_robot_action_to_joint_position_targets) {
    gobot::SimulationServer simulation_server;

    gobot::Robot3D* robot = CreateRobotScene();
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));

    ASSERT_NE(simulation_server.GetRuntimeScene(), nullptr);
    ASSERT_TRUE(simulation_server.GetRuntimeScene()->SetRobotJointPositionTargetsFromNormalizedAction("robot", {-0.5}));
    const gobot::PhysicsJointState& joint_state =
            simulation_server.GetWorld()->GetSceneState().robots[0].joints[0];
    EXPECT_EQ(joint_state.control_mode, gobot::PhysicsJointControlMode::Position);
    EXPECT_DOUBLE_EQ(joint_state.target_position, -0.5);

    EXPECT_FALSE(simulation_server.GetRuntimeScene()->SetRobotJointPositionTargetsFromNormalizedAction("robot", {}));
    EXPECT_FALSE(simulation_server.GetRuntimeScene()->GetLastError().empty());
    EXPECT_FALSE(simulation_server.GetRuntimeScene()->SetRobotJointPositionTargetsFromNormalizedAction("robot", {0.0, 1.0}));
    EXPECT_FALSE(simulation_server.GetRuntimeScene()->GetLastError().empty());

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, maps_named_normalized_robot_action_to_selected_joints) {
    gobot::SimulationServer simulation_server;

    gobot::Robot3D* robot = CreateTwoJointRobotScene();
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));
    ASSERT_NE(simulation_server.GetRuntimeScene(), nullptr);

    ASSERT_TRUE(simulation_server.GetRuntimeScene()->SetRobotJointPositionTargetsFromNormalizedAction(
            "robot", std::vector<std::string>{"second_joint"}, std::vector<gobot::RealType>{0.5}));

    const auto& joint_states = simulation_server.GetWorld()->GetSceneState().robots[0].joints;
    ASSERT_EQ(joint_states.size(), 2);
    EXPECT_EQ(joint_states[0].control_mode, gobot::PhysicsJointControlMode::Passive);
    EXPECT_EQ(joint_states[1].control_mode, gobot::PhysicsJointControlMode::Position);
    EXPECT_DOUBLE_EQ(joint_states[1].target_position, 1.0);

    EXPECT_FALSE(simulation_server.GetRuntimeScene()->SetRobotJointPositionTargetsFromNormalizedAction(
            "robot", std::vector<std::string>{"missing"}, std::vector<gobot::RealType>{0.0}));
    EXPECT_FALSE(simulation_server.GetRuntimeScene()->GetLastError().empty());

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, default_joint_gains_update_existing_world_settings) {
    gobot::SimulationServer simulation_server;

    gobot::Robot3D* robot = CreateRobotScene();
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));

    gobot::JointControllerGains gains;
    gains.position_stiffness = 40.0;
    gains.velocity_damping = 4.0;
    gains.integral_gain = 1.5;
    gains.integral_limit = 0.25;
    simulation_server.SetDefaultJointGains(gains);

    const gobot::JointControllerGains& server_gains = simulation_server.GetDefaultJointGains();
    EXPECT_DOUBLE_EQ(server_gains.position_stiffness, 40.0);
    EXPECT_DOUBLE_EQ(server_gains.velocity_damping, 4.0);
    EXPECT_DOUBLE_EQ(server_gains.integral_gain, 1.5);
    EXPECT_DOUBLE_EQ(server_gains.integral_limit, 0.25);

    const gobot::JointControllerGains& world_gains =
            simulation_server.GetWorld()->GetSettings().default_joint_gains;
    EXPECT_DOUBLE_EQ(world_gains.position_stiffness, 40.0);
    EXPECT_DOUBLE_EQ(world_gains.velocity_damping, 4.0);
    EXPECT_DOUBLE_EQ(world_gains.integral_gain, 1.5);
    EXPECT_DOUBLE_EQ(world_gains.integral_limit, 0.25);

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, mujoco_world_uses_training_solver_defaults) {
#ifdef GOBOT_HAS_MUJOCO
    gobot::SimulationServer simulation_server(gobot::PhysicsBackendType::MuJoCoCpu);
    simulation_server.SetFixedTimeStep(0.002);
    simulation_server.SetPaused(false);

    gobot::Robot3D* robot = CreateActuatedLimitedHingeScene();
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot)) << simulation_server.GetLastError();

    auto world = gobot::dynamic_pointer_cast<gobot::MuJoCoPhysicsWorld>(simulation_server.GetWorld());
    ASSERT_TRUE(world.IsValid());
    const gobot::MuJoCoPhysicsWorld::Diagnostics diagnostics = world->GetDiagnostics();
    EXPECT_NEAR(diagnostics.timestep, 0.002, CMP_EPSILON);
    EXPECT_EQ(diagnostics.solver, gobot::PhysicsSolverType::Newton);
    EXPECT_EQ(diagnostics.integrator, gobot::PhysicsIntegratorType::Euler);
    EXPECT_EQ(diagnostics.cone, gobot::PhysicsFrictionConeType::Pyramidal);
    EXPECT_EQ(diagnostics.jacobian, gobot::PhysicsJacobianType::Auto);
    EXPECT_EQ(diagnostics.iterations, 100);
    EXPECT_EQ(diagnostics.line_search_iterations, 50);
    EXPECT_EQ(diagnostics.no_slip_iterations, 0);
    EXPECT_EQ(diagnostics.convex_collision_iterations, 35);
    EXPECT_NEAR(diagnostics.tolerance, 1.0e-8, 1.0e-12);
    EXPECT_NEAR(diagnostics.line_search_tolerance, 0.01, 1.0e-8);
    EXPECT_NEAR(diagnostics.no_slip_tolerance, 1.0e-6, 1.0e-12);
    EXPECT_NEAR(diagnostics.convex_collision_tolerance, 1.0e-6, 1.0e-12);
    EXPECT_NEAR(diagnostics.impedance_ratio, 1.0, 1.0e-12);

    gobot::Object::Delete(robot);
#endif
}

TEST(TestSimulationServer, mujoco_position_actuator_keeps_training_stiffness_and_damping) {
#ifdef GOBOT_HAS_MUJOCO
    gobot::SimulationServer simulation_server(gobot::PhysicsBackendType::MuJoCoCpu);
    simulation_server.SetFixedTimeStep(0.002);
    simulation_server.SetPaused(false);
    gobot::JointControllerGains gains;
    gains.position_stiffness = 40.0;
    gains.velocity_damping = 1.0;
    simulation_server.SetDefaultJointGains(gains);

    gobot::Robot3D* robot = CreateActuatedLimitedHingeScene();
    ASSERT_EQ(robot->GetChildCount(), 1);
    auto* base = robot->GetChild(0);
    ASSERT_NE(base, nullptr);
    ASSERT_EQ(base->GetChildCount(), 1);
    auto* joint = gobot::Object::PointerCastTo<gobot::Joint3D>(base->GetChild(0));
    ASSERT_NE(joint, nullptr);
    joint->SetDamping(1.0);

    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot)) << simulation_server.GetLastError();

    auto world = gobot::dynamic_pointer_cast<gobot::MuJoCoPhysicsWorld>(simulation_server.GetWorld());
    ASSERT_TRUE(world.IsValid());
    const gobot::MuJoCoPhysicsWorld::Diagnostics diagnostics = world->GetDiagnostics();
    EXPECT_EQ(diagnostics.actuator_count, 1);
    EXPECT_NEAR(diagnostics.first_position_actuator_stiffness, 40.0, 1.0e-9);
    EXPECT_NEAR(diagnostics.first_controllable_joint_damping, 1.0, 1.0e-9);

    gobot::Object::Delete(robot);
#endif
}

TEST(TestSimulationServer, mujoco_authored_contact_parameters_match_scene_values) {
#ifdef GOBOT_HAS_MUJOCO
    gobot::SimulationServer simulation_server(gobot::PhysicsBackendType::MuJoCoCpu);
    simulation_server.SetFixedTimeStep(0.002);
    simulation_server.SetPaused(false);

    gobot::Node3D* root = CreateSceneWithRobotAndGround(CreateActuatedLimitedHingeScene());
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(root)) << simulation_server.GetLastError();

    auto world = gobot::dynamic_pointer_cast<gobot::MuJoCoPhysicsWorld>(simulation_server.GetWorld());
    ASSERT_TRUE(world.IsValid());
    const gobot::MuJoCoPhysicsWorld::Diagnostics diagnostics = world->GetDiagnostics();
    EXPECT_NEAR(diagnostics.first_collision_friction.x(), 1.0, CMP_EPSILON);
    EXPECT_NEAR(diagnostics.first_collision_friction.y(), 0.005, CMP_EPSILON);
    EXPECT_NEAR(diagnostics.first_collision_friction.z(), 0.0001, CMP_EPSILON);
    EXPECT_EQ(diagnostics.first_collision_contact_dimension, 6);
    EXPECT_NEAR(diagnostics.first_collision_solref.x(), 0.012, CMP_EPSILON);
    EXPECT_NEAR(diagnostics.first_collision_solref.y(), 0.8, CMP_EPSILON);

    gobot::Object::Delete(root);
#endif
}

TEST(TestSimulationServer, rebuild_world_preserves_compatible_joint_state_by_name) {
    gobot::SimulationServer simulation_server;

    gobot::Robot3D* robot = CreateRobotScene();
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));
    ASSERT_NE(simulation_server.GetRuntimeScene(), nullptr);
    ASSERT_TRUE(simulation_server.GetRuntimeScene()->SetJointPositionTarget("robot", "joint", 0.5));

    gobot::PhysicsJointState preserved_state =
            simulation_server.GetWorld()->GetSceneState().robots[0].joints[0];
    preserved_state.position = 0.42;
    preserved_state.velocity = 1.25;
    preserved_state.effort = 2.5;

    gobot::PhysicsSceneState previous_state = simulation_server.GetWorld()->GetSceneState();
    previous_state.robots[0].joints[0] = preserved_state;
    ASSERT_TRUE(simulation_server.GetWorld()->RestoreCompatibleState(previous_state));

    auto* joint = gobot::Object::PointerCastTo<gobot::Joint3D>(robot->GetChild(1));
    ASSERT_NE(joint, nullptr);
    joint->SetJointPosition(-0.25);

    ASSERT_TRUE(simulation_server.RebuildWorldFromScene(robot, true));
    const gobot::PhysicsJointState& rebuilt_state =
            simulation_server.GetWorld()->GetSceneState().robots[0].joints[0];
    EXPECT_NEAR(rebuilt_state.position, 0.42, CMP_EPSILON);
    EXPECT_DOUBLE_EQ(rebuilt_state.velocity, 1.25);
    EXPECT_DOUBLE_EQ(rebuilt_state.effort, 2.5);
    EXPECT_EQ(rebuilt_state.control_mode, gobot::PhysicsJointControlMode::Position);
    EXPECT_DOUBLE_EQ(rebuilt_state.target_position, 0.5);

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, rebuild_world_does_not_preserve_incompatible_joint_type) {
    gobot::SimulationServer simulation_server;

    gobot::Robot3D* robot = CreateRobotScene();
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));

    gobot::PhysicsSceneState previous_state = simulation_server.GetWorld()->GetSceneState();
    previous_state.robots[0].joints[0].position = 0.75;
    ASSERT_TRUE(simulation_server.GetWorld()->RestoreCompatibleState(previous_state));

    auto* joint = gobot::Object::PointerCastTo<gobot::Joint3D>(robot->GetChild(1));
    ASSERT_NE(joint, nullptr);
    joint->SetJointType(gobot::JointType::Prismatic);
    joint->SetJointPosition(-0.25);

    ASSERT_TRUE(simulation_server.RebuildWorldFromScene(robot, true));
    const gobot::PhysicsJointState& rebuilt_state =
            simulation_server.GetWorld()->GetSceneState().robots[0].joints[0];
    EXPECT_DOUBLE_EQ(rebuilt_state.position, -0.25);
    EXPECT_EQ(rebuilt_state.joint_type, static_cast<int>(gobot::JointType::Prismatic));

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, reports_error_when_stepping_without_world) {
    gobot::SimulationServer simulation_server;
    simulation_server.SetPaused(false);

    EXPECT_EQ(simulation_server.Step(0.1), 0);
    EXPECT_FALSE(simulation_server.GetLastError().empty());
    EXPECT_FALSE(simulation_server.Reset());
    EXPECT_FALSE(simulation_server.StepOnce());
}

TEST(TestSimulationServer, external_driver_uses_fixed_clock_and_generation_checked_lifecycle) {
    gobot::SimulationServer simulation_server;
    simulation_server.SetFixedTimeStep(1.0 / 120.0);
    simulation_server.SetMaxSubSteps(3);
    simulation_server.SetSyncSceneOnFixedStep(false);

    auto* scene_root = gobot::Object::New<gobot::Node>();
    auto first_driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    const std::uint64_t first_token = simulation_server.BeginExternalSession(
            first_driver, scene_root, 0.005, 4);
    ASSERT_NE(first_token, 0);
    EXPECT_TRUE(simulation_server.HasExternalSession());
    EXPECT_TRUE(simulation_server.HasActiveSession());
    EXPECT_FALSE(simulation_server.HasWorld());
    EXPECT_EQ(simulation_server.GetSceneRoot(), scene_root);
    EXPECT_NEAR(simulation_server.GetFixedTimeStep(), 0.005, CMP_EPSILON);
    EXPECT_EQ(simulation_server.GetMaxSubSteps(), 4);
    gobot::ExternalSessionDiagnostics diagnostics;
    diagnostics.provider_name = "Newton";
    diagnostics.device = "cuda:0";
    diagnostics.environment_count = 4;
    diagnostics.controlled_joint_count = 43;
    diagnostics.capacities = "{nconmax:64}";
    diagnostics.graph_status = "Captured";
    diagnostics.status = "Running";
    EXPECT_TRUE(simulation_server.SetExternalSessionDiagnostics(first_token, diagnostics));
    EXPECT_EQ(simulation_server.GetExternalSessionDiagnostics().provider_name, "Newton");

    simulation_server.SetFixedTimeStep(0.01);
    EXPECT_NEAR(simulation_server.GetFixedTimeStep(), 0.005, CMP_EPSILON);
    EXPECT_NE(simulation_server.GetLastError().find("external simulation session"),
              std::string::npos);
    simulation_server.SetMaxSubSteps(2);
    EXPECT_EQ(simulation_server.GetMaxSubSteps(), 4);
    EXPECT_NE(simulation_server.GetLastError().find("external simulation session"),
              std::string::npos);
    gobot::PhysicsWorldSettings changed_settings = simulation_server.GetPhysicsWorldSettings();
    changed_settings.fixed_time_step = 0.02;
    simulation_server.SetPhysicsWorldSettings(changed_settings);
    EXPECT_NEAR(simulation_server.GetFixedTimeStep(), 0.005, CMP_EPSILON);

    simulation_server.SetPaused(false);
    int callback_count = 0;
    EXPECT_EQ(simulation_server.Step(0.011, [&](gobot::RealType fixed_delta) {
        ++callback_count;
        EXPECT_NEAR(fixed_delta, 0.005, CMP_EPSILON);
    }), 2);
    EXPECT_EQ(callback_count, 2);
    EXPECT_EQ(first_driver->step_count, 2);
    EXPECT_GE(simulation_server.GetExternalSessionDiagnostics().last_step_latency_ms, 0.0);
    EXPECT_GE(simulation_server.GetExternalSessionDiagnostics().average_step_latency_ms, 0.0);
    EXPECT_NEAR(first_driver->last_fixed_delta, 0.005, CMP_EPSILON);
    EXPECT_EQ(first_driver->sync_count, 0);
    EXPECT_TRUE(simulation_server.SyncSceneFromWorld());
    EXPECT_EQ(first_driver->sync_count, 1);

    EXPECT_TRUE(simulation_server.ResetExternalSession(first_token));
    EXPECT_EQ(first_driver->reset_count, 1);
    EXPECT_EQ(first_driver->sync_count, 2);

    auto second_driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    const std::uint64_t second_token = simulation_server.BeginExternalSession(
            second_driver, scene_root, 0.002, 6);
    ASSERT_NE(second_token, 0);
    EXPECT_NE(second_token, first_token);
    EXPECT_EQ(first_driver->close_count, 1);
    EXPECT_FALSE(simulation_server.EndExternalSession(first_token));
    EXPECT_TRUE(simulation_server.EndExternalSession(second_token));
    EXPECT_EQ(second_driver->close_count, 1);
    EXPECT_FALSE(simulation_server.HasActiveSession());
    EXPECT_NEAR(simulation_server.GetFixedTimeStep(), 1.0 / 120.0, CMP_EPSILON);
    EXPECT_EQ(simulation_server.GetMaxSubSteps(), 3);

    gobot::Object::Delete(scene_root);
}

TEST(TestSimulationServer, asynchronous_provider_only_counts_completed_steps_and_callbacks) {
    gobot::SimulationServer simulation;
    auto* root = gobot::Object::New<gobot::Node>();
    auto driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    driver->asynchronous = true;
    ASSERT_NE(simulation.BeginExternalSession(driver, root, .002, 1), 0);
    simulation.SetPaused(false);
    int controls = 0;
    auto control = [&](gobot::RealType dt) { ++controls; EXPECT_NEAR(dt, .002, 1e-9); };
    for (int i = 0; i < 5; ++i) EXPECT_EQ(simulation.AdvanceRealtime(.016, control), 0);
    EXPECT_EQ(controls, 0); // The provider is still building.
    driver->completion = gobot::ExternalSimulationCompletion{.step = {.completed = true}};
    EXPECT_EQ(simulation.AdvanceRealtime(.016, control), 0);
    EXPECT_EQ(controls, 1);
    EXPECT_EQ(driver->step_count, 1);
    EXPECT_EQ(driver->sync_count, 1);
    for (int i = 0; i < 5; ++i) EXPECT_EQ(simulation.AdvanceRealtime(.016, control), 0);
    EXPECT_EQ(controls, 1);
    EXPECT_EQ(simulation.GetSimulationTime(), 0);
    driver->completion = gobot::ExternalSimulationCompletion{
            .step = {.completed = true, .advanced_time = .002}, .tick = 1,
            .simulation_time = .002, .physics_step = true};
    simulation.SetPaused(true);
    EXPECT_EQ(simulation.AdvanceRealtime(.016, control), 1);
    EXPECT_EQ(simulation.GetFrameCount(), 1);
    EXPECT_NEAR(simulation.GetSimulationTime(), .002, 1e-9);
    EXPECT_EQ(controls, 1); // Pausing still polls the in-flight completion.
    EXPECT_FALSE(simulation.StepOnce());
    EXPECT_TRUE(simulation.Reset());
    EXPECT_EQ(driver->sync_count, 2); // Reset has not published its frame yet.
    driver->completion = gobot::ExternalSimulationCompletion{.step = {.completed = true}};
    EXPECT_EQ(simulation.AdvanceRealtime(0), 0);
    EXPECT_EQ(driver->sync_count, 3);
    EXPECT_DOUBLE_EQ(simulation.GetSimulationTime(), 0);
    simulation.ClearWorld();
    EXPECT_EQ(driver->close_count, 1);
    gobot::Object::Delete(root);
}

TEST(TestSimulationServer, asynchronous_provider_failure_retains_partial_time_and_pauses) {
    gobot::SimulationServer simulation;
    auto* root = gobot::Object::New<gobot::Node>();
    auto driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    driver->asynchronous = true;
    driver->ready = true;
    ASSERT_NE(simulation.BeginExternalSession(driver, root, .004, 1), 0);
    ASSERT_TRUE(simulation.RequestStep());
    driver->completion = gobot::ExternalSimulationCompletion{
            .step = {.advanced_time = .002, .error = "second microstep rolled back"},
            .simulation_time = .002, .physics_step = true};
    simulation.SetPaused(false);
    EXPECT_EQ(simulation.AdvanceRealtime(.016), 0);
    EXPECT_TRUE(simulation.IsPaused());
    EXPECT_NEAR(simulation.GetSimulationTime(), .002, 1e-9);
    EXPECT_EQ(simulation.GetFrameCount(), 0);
    EXPECT_EQ(driver->sync_count, 1);
    EXPECT_EQ(driver->step_count, 1);
    EXPECT_FALSE(simulation.RequestStep());
    EXPECT_TRUE(simulation.Reset());
    driver->completion = gobot::ExternalSimulationCompletion{.step = {.completed = true}};
    simulation.AdvanceRealtime(0);
    EXPECT_TRUE(simulation.RequestStep());
    simulation.ClearWorld();
    gobot::Object::Delete(root);
}

TEST(TestSimulationServer, asynchronous_sync_replacing_session_preserves_replacement_clock) {
    gobot::SimulationServer simulation;
    auto* root = gobot::Object::New<gobot::Node>();
    auto driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    auto replacement = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    driver->asynchronous = true;
    ASSERT_NE(simulation.BeginExternalSession(driver, root, .002, 1), 0);
    driver->completion = gobot::ExternalSimulationCompletion{.step = {.completed = true}};
    driver->sync_callback = [&] { simulation.BeginExternalSession(replacement, root, .01, 1); };
    simulation.SetPaused(false);
    simulation.AdvanceRealtime(.016);
    EXPECT_EQ(replacement->step_count, 0);
    EXPECT_EQ(simulation.GetSimulationTime(), 0);
    simulation.ClearWorld();
    gobot::Object::Delete(root);
}

TEST(TestSimulationServer, rejects_non_finite_timing_at_external_and_frame_boundaries) {
    gobot::SimulationServer simulation_server;
    auto* scene_root = gobot::Object::New<gobot::Node>();
    auto driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    const gobot::RealType original_fixed_dt = simulation_server.GetFixedTimeStep();

    simulation_server.SetFixedTimeStep(std::numeric_limits<gobot::RealType>::quiet_NaN());
    EXPECT_DOUBLE_EQ(simulation_server.GetFixedTimeStep(), original_fixed_dt);
    simulation_server.SetFixedTimeStep(std::numeric_limits<gobot::RealType>::infinity());
    EXPECT_DOUBLE_EQ(simulation_server.GetFixedTimeStep(), original_fixed_dt);
    simulation_server.SetTimeScale(std::numeric_limits<gobot::RealType>::quiet_NaN());
    EXPECT_DOUBLE_EQ(simulation_server.GetTimeScale(), 1.0);
    simulation_server.SetTimeScale(std::numeric_limits<gobot::RealType>::infinity());
    EXPECT_DOUBLE_EQ(simulation_server.GetTimeScale(), 1.0);

    EXPECT_EQ(simulation_server.BeginExternalSession(
                      driver,
                      scene_root,
                      std::numeric_limits<gobot::RealType>::quiet_NaN(),
                      4),
              0);
    EXPECT_EQ(simulation_server.BeginExternalSession(
                      driver,
                      scene_root,
                      std::numeric_limits<gobot::RealType>::infinity(),
                      4),
              0);
    EXPECT_FALSE(simulation_server.HasActiveSession());

    const std::uint64_t token = simulation_server.BeginExternalSession(
            driver, scene_root, 0.005, 4);
    ASSERT_NE(token, 0);
    simulation_server.SetPaused(false);
    EXPECT_EQ(simulation_server.Step(
                      std::numeric_limits<gobot::RealType>::quiet_NaN()),
              0);
    EXPECT_TRUE(simulation_server.IsFaulted());
    EXPECT_TRUE(simulation_server.IsPaused());
    EXPECT_TRUE(std::isfinite(simulation_server.GetAccumulator()));
    EXPECT_EQ(driver->step_count, 0);

    EXPECT_TRUE(simulation_server.EndExternalSession(token));
    gobot::Object::Delete(scene_root);
}

TEST(TestSimulationServer, external_close_rejects_reentrant_session_begin) {
    gobot::SimulationServer simulation_server;
    auto* scene_root = gobot::Object::New<gobot::Node>();
    auto first_driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    auto reentrant_driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    std::uint64_t reentrant_token = 1;
    first_driver->close_callback = [&]() {
        reentrant_token = simulation_server.BeginExternalSession(
                reentrant_driver, scene_root, 0.002, 3);
    };
    ASSERT_NE(simulation_server.BeginExternalSession(
                      first_driver, scene_root, 0.005, 4),
              0);

    simulation_server.ClearWorld();

    EXPECT_EQ(reentrant_token, 0);
    EXPECT_EQ(first_driver->close_count, 1);
    EXPECT_EQ(reentrant_driver->close_count, 0);
    EXPECT_FALSE(simulation_server.HasActiveSession());
    EXPECT_NE(simulation_server.GetLastError().find("while another session is closing"),
              std::string::npos);
    gobot::Object::Delete(scene_root);
}

TEST(TestSimulationServer, session_transitions_revalidate_scene_roots_after_close_callbacks) {
    gobot::SimulationServer simulation_server;
    auto* active_root = gobot::Object::New<gobot::Node>();
    auto* pending_root = gobot::Object::New<gobot::Node>();
    auto first_driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    auto pending_driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    first_driver->close_callback = [&]() {
        gobot::Object::Delete(pending_root);
        pending_root = nullptr;
    };
    ASSERT_NE(simulation_server.BeginExternalSession(
                      first_driver, active_root, 0.005, 4),
              0);

    EXPECT_EQ(simulation_server.BeginExternalSession(
                      pending_driver, pending_root, 0.002, 3),
              0);
    EXPECT_EQ(first_driver->close_count, 1);
    EXPECT_EQ(pending_driver->close_count, 0);
    EXPECT_FALSE(simulation_server.HasActiveSession());
    EXPECT_NE(simulation_server.GetLastError().find("scene root was deleted"),
              std::string::npos);

    auto build_driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    auto* pending_robot = CreateRobotScene();
    build_driver->close_callback = [&]() {
        gobot::Object::Delete(pending_robot);
        pending_robot = nullptr;
    };
    ASSERT_NE(simulation_server.BeginExternalSession(
                      build_driver, active_root, 0.005, 4),
              0);
    EXPECT_FALSE(simulation_server.BuildWorldFromScene(pending_robot));
    EXPECT_EQ(build_driver->close_count, 1);
    EXPECT_FALSE(simulation_server.HasActiveSession());
    EXPECT_NE(simulation_server.GetLastError().find("scene root was deleted"),
              std::string::npos);

    gobot::Object::Delete(active_root);
}

TEST(TestSimulationServer, manual_external_sync_failure_latches_and_pauses_session) {
    gobot::SimulationServer simulation_server;
    simulation_server.SetSyncSceneOnFixedStep(false);
    auto* scene_root = gobot::Object::New<gobot::Node>();
    auto driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    driver->sync_result = false;
    driver->last_error = "render-rate external sync failed";
    const std::uint64_t token = simulation_server.BeginExternalSession(
            driver, scene_root, 0.005, 4);
    ASSERT_NE(token, 0);
    simulation_server.SetPaused(false);

    EXPECT_FALSE(simulation_server.SyncSceneFromWorld());
    EXPECT_TRUE(simulation_server.IsFaulted());
    EXPECT_TRUE(simulation_server.IsPaused());
    EXPECT_EQ(simulation_server.GetLastError(), "render-rate external sync failed");
    EXPECT_EQ(driver->sync_count, 1);

    driver->sync_result = true;
    EXPECT_TRUE(simulation_server.ResetExternalSession(token));
    EXPECT_FALSE(simulation_server.IsFaulted());
    EXPECT_EQ(driver->sync_count, 2);
    EXPECT_TRUE(simulation_server.EndExternalSession(token));
    gobot::Object::Delete(scene_root);
}

TEST(TestSimulationServer, external_sync_failure_after_advance_counts_and_consumes_tick) {
    gobot::SimulationServer simulation_server;
    auto* scene_root = gobot::Object::New<gobot::Node>();
    auto driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    driver->sync_result = false;
    driver->last_error = "external scene sync failed";
    const std::uint64_t token = simulation_server.BeginExternalSession(
            driver, scene_root, 0.005, 4);
    ASSERT_NE(token, 0);

    simulation_server.SetPaused(false);
    EXPECT_EQ(simulation_server.Step(0.005), 1);
    EXPECT_EQ(driver->step_count, 1);
    EXPECT_EQ(driver->sync_count, 1);
    EXPECT_EQ(simulation_server.GetFrameCount(), 1);
    EXPECT_NEAR(simulation_server.GetSimulationTime(), 0.005, CMP_EPSILON);
    EXPECT_NEAR(simulation_server.GetAccumulator(), 0.0, CMP_EPSILON);
    EXPECT_EQ(simulation_server.GetLastStepCount(), 1);
    EXPECT_EQ(simulation_server.GetLastError(), "external scene sync failed");
    EXPECT_TRUE(simulation_server.IsFaulted());
    EXPECT_TRUE(simulation_server.IsPaused());

    simulation_server.SetPaused(false);
    EXPECT_EQ(simulation_server.Step(0.005), 0);
    EXPECT_EQ(driver->step_count, 1);
    EXPECT_TRUE(simulation_server.IsPaused());

    driver->sync_result = true;
    EXPECT_TRUE(simulation_server.ResetExternalSession(token));
    EXPECT_FALSE(simulation_server.IsFaulted());
    EXPECT_EQ(driver->reset_count, 1);
    EXPECT_EQ(driver->sync_count, 2);
    simulation_server.SetPaused(false);
    EXPECT_EQ(simulation_server.Step(0.005), 1);
    EXPECT_EQ(driver->step_count, 2);

    EXPECT_TRUE(simulation_server.EndExternalSession(token));
    gobot::Object::Delete(scene_root);
}

TEST(TestSimulationServer, native_sync_failure_after_advance_counts_step_once_tick) {
    gobot::SimulationServer simulation_server;
    simulation_server.SetFixedTimeStep(0.01);
    gobot::Robot3D* robot = CreateRobotScene();
    auto* base = gobot::Object::PointerCastTo<gobot::Link3D>(robot->GetChild(0));
    ASSERT_NE(base, nullptr);
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));

    gobot::Object::Delete(base);

    EXPECT_FALSE(simulation_server.StepOnce());
    EXPECT_EQ(simulation_server.GetFrameCount(), 1);
    EXPECT_NEAR(simulation_server.GetSimulationTime(), 0.01, CMP_EPSILON);
    EXPECT_NEAR(simulation_server.GetAccumulator(), 0.0, CMP_EPSILON);
    EXPECT_EQ(simulation_server.GetLastStepCount(), 1);
    EXPECT_TRUE(simulation_server.IsFaulted());
    EXPECT_TRUE(simulation_server.IsPaused());
    EXPECT_NE(simulation_server.GetLastError().find("link 'robot.base'"),
              std::string::npos);

    simulation_server.ClearWorld();
    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, second_fixed_callback_replacing_session_preserves_new_clock) {
    gobot::SimulationServer simulation_server;
    simulation_server.SetSyncSceneOnFixedStep(false);
    auto* scene_root = gobot::Object::New<gobot::Node>();
    auto first_driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    auto second_driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    const std::uint64_t first_token = simulation_server.BeginExternalSession(
            first_driver, scene_root, 0.005, 4);
    ASSERT_NE(first_token, 0);

    simulation_server.SetPaused(false);
    std::uint64_t second_token = 0;
    int callback_count = 0;
    EXPECT_EQ(simulation_server.Step(0.011, [&](gobot::RealType) {
        ++callback_count;
        if (callback_count == 2) {
            second_token = simulation_server.BeginExternalSession(
                    second_driver, scene_root, 0.002, 6);
        }
    }), 0);

    ASSERT_NE(second_token, 0);
    EXPECT_EQ(callback_count, 2);
    EXPECT_EQ(first_driver->step_count, 1);
    EXPECT_EQ(first_driver->close_count, 1);
    EXPECT_EQ(second_driver->step_count, 0);
    EXPECT_TRUE(simulation_server.HasExternalSession());
    EXPECT_NEAR(simulation_server.GetFixedTimeStep(), 0.002, CMP_EPSILON);
    EXPECT_EQ(simulation_server.GetFrameCount(), 0);
    EXPECT_DOUBLE_EQ(simulation_server.GetSimulationTime(), 0.0);
    EXPECT_DOUBLE_EQ(simulation_server.GetAccumulator(), 0.0);
    EXPECT_EQ(simulation_server.GetLastStepCount(), 0);
    EXPECT_NE(simulation_server.GetLastError().find("session changed"), std::string::npos);

    EXPECT_TRUE(simulation_server.EndExternalSession(second_token));
    gobot::Object::Delete(scene_root);
}

TEST(TestSimulationServer, fixed_callback_resetting_current_session_aborts_without_negative_accumulator) {
    gobot::SimulationServer simulation_server;
    simulation_server.SetSyncSceneOnFixedStep(false);
    auto* scene_root = gobot::Object::New<gobot::Node>();
    auto driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    const std::uint64_t token = simulation_server.BeginExternalSession(
            driver, scene_root, 0.005, 4);
    ASSERT_NE(token, 0);

    simulation_server.SetPaused(false);
    EXPECT_EQ(simulation_server.Step(0.005, [&](gobot::RealType) {
        EXPECT_TRUE(simulation_server.ResetExternalSession(token));
    }), 0);
    EXPECT_EQ(driver->reset_count, 1);
    EXPECT_EQ(driver->step_count, 0);
    EXPECT_EQ(simulation_server.GetFrameCount(), 0);
    EXPECT_DOUBLE_EQ(simulation_server.GetSimulationTime(), 0.0);
    EXPECT_DOUBLE_EQ(simulation_server.GetAccumulator(), 0.0);
    EXPECT_EQ(simulation_server.GetLastStepCount(), 0);
    EXPECT_NE(simulation_server.GetLastError().find("session changed"), std::string::npos);

    EXPECT_EQ(simulation_server.Step(0.005), 1);
    EXPECT_EQ(driver->step_count, 1);
    EXPECT_NEAR(simulation_server.GetAccumulator(), 0.0, CMP_EPSILON);

    EXPECT_TRUE(simulation_server.EndExternalSession(token));
    gobot::Object::Delete(scene_root);
}

TEST(TestSimulationServer, fixed_callback_closing_external_session_aborts_tick) {
    gobot::SimulationServer simulation_server;
    simulation_server.SetSyncSceneOnFixedStep(false);

    auto* scene_root = gobot::Object::New<gobot::Node>();
    auto driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    const std::uint64_t token = simulation_server.BeginExternalSession(
            driver, scene_root, 0.005, 4);
    ASSERT_NE(token, 0);

    EXPECT_FALSE(simulation_server.StepOnce([&](gobot::RealType) {
        EXPECT_TRUE(simulation_server.EndExternalSession(token));
    }));
    EXPECT_EQ(driver->step_count, 0);
    EXPECT_EQ(driver->close_count, 1);
    EXPECT_FALSE(simulation_server.HasActiveSession());
    EXPECT_EQ(simulation_server.GetFrameCount(), 0);
    EXPECT_DOUBLE_EQ(simulation_server.GetSimulationTime(), 0.0);
    EXPECT_DOUBLE_EQ(simulation_server.GetAccumulator(), 0.0);
    EXPECT_EQ(simulation_server.GetLastStepCount(), 0);
    EXPECT_NE(simulation_server.GetLastError().find("session changed"), std::string::npos);

    gobot::Object::Delete(scene_root);
}

TEST(TestSimulationServer, external_reset_callback_closing_session_is_detected) {
    gobot::SimulationServer simulation_server;
    auto* scene_root = gobot::Object::New<gobot::Node>();
    auto driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    const std::uint64_t token = simulation_server.BeginExternalSession(
            driver, scene_root, 0.005, 4);
    ASSERT_NE(token, 0);
    driver->reset_callback = [&]() {
        EXPECT_TRUE(simulation_server.EndExternalSession(token));
    };

    EXPECT_FALSE(simulation_server.ResetExternalSession(token));
    EXPECT_EQ(driver->reset_count, 1);
    EXPECT_EQ(driver->close_count, 1);
    EXPECT_FALSE(simulation_server.HasActiveSession());
    EXPECT_NE(simulation_server.GetLastError().find("session changed"), std::string::npos);

    gobot::Object::Delete(scene_root);
}

TEST(TestSimulationServer, fixed_callback_clearing_native_world_aborts_tick) {
    gobot::SimulationServer simulation_server;
    auto* robot = CreateRobotScene();
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot));

    EXPECT_FALSE(simulation_server.StepOnce([&](gobot::RealType) {
        simulation_server.ClearWorld();
    }));
    EXPECT_FALSE(simulation_server.HasActiveSession());
    EXPECT_EQ(simulation_server.GetFrameCount(), 0);
    EXPECT_DOUBLE_EQ(simulation_server.GetSimulationTime(), 0.0);
    EXPECT_NE(simulation_server.GetLastError().find("session changed"), std::string::npos);

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, unavailable_backend_build_failure_does_not_keep_world) {
    gobot::SimulationServer simulation_server(gobot::PhysicsBackendType::MuJoCoCpu);

    gobot::Robot3D* robot = CreateRobotScene();
    robot->SetSourcePath("res://missing.urdf");

#ifndef GOBOT_HAS_MUJOCO
    EXPECT_FALSE(simulation_server.BuildWorldFromScene(robot));
    EXPECT_FALSE(simulation_server.HasWorld());
    EXPECT_FALSE(simulation_server.GetLastError().empty());
#endif

    gobot::Object::Delete(robot);
}

TEST(TestSimulationServer, mujoco_does_not_load_robot_source_as_runtime_fallback) {
#ifdef GOBOT_HAS_MUJOCO
    gobot::SimulationServer simulation_server(gobot::PhysicsBackendType::MuJoCoCpu);
    gobot::Robot3D* robot = gobot::Object::New<gobot::Robot3D>();
    robot->SetName("source_only_robot");
    robot->SetSourcePath("tests/fixtures/mjcf/simple_robot.xml");

    EXPECT_FALSE(simulation_server.BuildWorldFromScene(robot));
    EXPECT_FALSE(simulation_server.HasWorld());
    EXPECT_NE(simulation_server.GetLastError().find("no authored links or joints"), std::string::npos);

    gobot::Object::Delete(robot);
#endif
}

TEST(TestSimulationServer, mujoco_authored_offset_hinge_pendulum_falls_under_gravity) {
#ifdef GOBOT_HAS_MUJOCO
    gobot::SimulationServer simulation_server(gobot::PhysicsBackendType::MuJoCoCpu);
    simulation_server.SetFixedTimeStep(1.0 / 240.0);
    simulation_server.SetPaused(false);

    gobot::Robot3D* robot = CreateOffsetHingePendulumScene();
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot)) << simulation_server.GetLastError();

    const auto& initial_joints = simulation_server.GetWorld()->GetSceneState().robots[0].joints;
    ASSERT_EQ(initial_joints.size(), 1);
    const gobot::RealType initial_position = initial_joints[0].position;

    for (int tick = 0; tick < 120; ++tick) {
        ASSERT_TRUE(simulation_server.StepOnce());
    }

    const auto& stepped_joints = simulation_server.GetWorld()->GetSceneState().robots[0].joints;
    ASSERT_EQ(stepped_joints.size(), 1);
    EXPECT_TRUE(std::isfinite(stepped_joints[0].position));
    EXPECT_GT(std::abs(stepped_joints[0].position - initial_position), 0.01);

    gobot::Object::Delete(robot);
#endif
}

TEST(TestSimulationServer, mujoco_authored_position_actuator_respects_imported_limits) {
#ifdef GOBOT_HAS_MUJOCO
    gobot::SimulationServer simulation_server(gobot::PhysicsBackendType::MuJoCoCpu);
    simulation_server.SetFixedTimeStep(1.0 / 240.0);
    simulation_server.SetPaused(false);
    auto settings = simulation_server.GetPhysicsWorldSettings();
    settings.default_joint_gains.velocity_damping = 0.0;
    simulation_server.SetPhysicsWorldSettings(settings);

    gobot::Robot3D* robot = CreateActuatedLimitedHingeScene();
    // Use the authored servo damping, without the separate fallback damping force.
    auto* joint = gobot::Object::PointerCastTo<gobot::Joint3D>(robot->GetChild(0)->GetChild(0));
    ASSERT_NE(joint, nullptr);
    joint->SetDriveDamping(1.0);
    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot)) << simulation_server.GetLastError();
    ASSERT_NE(simulation_server.GetRuntimeScene(), nullptr);
    ASSERT_TRUE(simulation_server.GetRuntimeScene()->SetJointPositionTarget("limited", "calf", 0.0));

    for (int tick = 0; tick < 240; ++tick) {
        ASSERT_TRUE(simulation_server.StepOnce()) << simulation_server.GetLastError();
    }

    const auto& joints = simulation_server.GetWorld()->GetSceneState().robots[0].joints;
    ASSERT_EQ(joints.size(), 1);
    EXPECT_TRUE(std::isfinite(joints[0].position));
    EXPECT_LE(joints[0].position, -0.888 + 1.0e-3);
    EXPECT_GT(joints[0].position, -2.0);

    gobot::Object::Delete(robot);
#endif
}

TEST(TestSimulationServer, mujoco_automatic_instability_reset_is_reported_as_failure) {
#ifdef GOBOT_HAS_MUJOCO
    gobot::SimulationServer server(gobot::PhysicsBackendType::MuJoCoCpu);
    server.SetFixedTimeStep(1.0 / 240.0);
    auto* robot = CreateActuatedLimitedHingeScene();
    ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();
    ASSERT_TRUE(server.GetRuntimeScene()->SetJointPositionTarget("limited", "calf", 0.0));
    for (int tick = 0; tick < 240 && !server.IsFaulted(); ++tick) {
        server.StepOnce();
    }
    EXPECT_TRUE(server.IsFaulted());
    EXPECT_FALSE(server.GetLastPhysicsStepResult().state_valid);
    EXPECT_FALSE(server.GetLastError().empty());
    gobot::Object::Delete(robot);
#endif
}

TEST(TestSimulationServer, mujoco_position_actuator_without_control_range_allows_out_of_range_targets) {
#ifdef GOBOT_HAS_MUJOCO
    gobot::SimulationServer simulation_server(gobot::PhysicsBackendType::MuJoCoCpu);
    simulation_server.SetFixedTimeStep(1.0 / 240.0);
    simulation_server.SetPaused(false);

    gobot::Robot3D* robot = CreateActuatedLimitedHingeScene();
    ASSERT_EQ(robot->GetChildCount(), 1);
    auto* base = robot->GetChild(0);
    ASSERT_NE(base, nullptr);
    ASSERT_EQ(base->GetChildCount(), 1);
    auto* joint = gobot::Object::PointerCastTo<gobot::Joint3D>(base->GetChild(0));
    ASSERT_NE(joint, nullptr);
    joint->SetControlLowerLimit(0.0);
    joint->SetControlUpperLimit(0.0);

    ASSERT_TRUE(simulation_server.BuildWorldFromScene(robot)) << simulation_server.GetLastError();
    ASSERT_NE(simulation_server.GetRuntimeScene(), nullptr);
    ASSERT_TRUE(simulation_server.GetRuntimeScene()->SetJointPositionTarget("limited", "calf", 0.0));
    ASSERT_TRUE(simulation_server.StepOnce()) << simulation_server.GetLastError();

    auto world = gobot::dynamic_pointer_cast<gobot::MuJoCoPhysicsWorld>(simulation_server.GetWorld());
    ASSERT_TRUE(world.IsValid());
    const gobot::MuJoCoPhysicsWorld::Diagnostics diagnostics = world->GetDiagnostics();
    EXPECT_EQ(diagnostics.first_position_actuator_control_limited, 0);
    EXPECT_NEAR(diagnostics.first_position_actuator_control_value, 0.0, CMP_EPSILON);
    EXPECT_EQ(diagnostics.first_position_actuator_force_limited, 1);
    EXPECT_NEAR(diagnostics.first_position_actuator_force_range.x(), -40.0, CMP_EPSILON);
    EXPECT_NEAR(diagnostics.first_position_actuator_force_range.y(), 40.0, CMP_EPSILON);

    gobot::Object::Delete(robot);
#endif
}

TEST(TestSimulationServer, external_contact_frame_is_available_without_world_and_cleared_on_stop) {
    gobot::SimulationServer server;
    auto* root = gobot::Object::New<gobot::Node3D>();
    auto driver = gobot::MakeRef<gobot::TestExternalSimulationDriver>();
    auto frame = std::make_shared<gobot::SimulationStateFrame>();
    frame->state.contacts.emplace_back();
    frame->state.contacts.back().force = gobot::Vector3(0, 0, 100);
    driver->frame = frame;
    const auto token = server.BeginExternalSession(driver, root, .02);
    ASSERT_NE(token, 0);
    EXPECT_FALSE(server.HasWorld());
    auto retained = server.CaptureStateFrame();
    ASSERT_TRUE(retained);
    EXPECT_EQ(retained->state.contacts.size(), 1);
    server.SetPaused(true);
    auto settings = server.GetPhysicsWorldSettings();
    settings.debug_draw_contact_forces = true;
    server.SetPhysicsWorldSettings(settings);
    EXPECT_EQ(server.CaptureStateFrame(), retained);
    EXPECT_TRUE(server.EndExternalSession(token));
    EXPECT_FALSE(server.CaptureStateFrame());
    EXPECT_EQ(retained->state.contacts.size(), 1);
    gobot::Object::Delete(root);
}

TEST(TestSimulationServer, mujoco_affine_position_actuator_damping_does_not_inject_explicit_default_damping) {
#ifdef GOBOT_HAS_MUJOCO
    const auto run_with_default_damping = [](gobot::RealType default_velocity_damping) {
        gobot::SimulationServer server(gobot::PhysicsBackendType::MuJoCoCpu);
        server.SetFixedTimeStep(0.005);
        server.SetPaused(false);
        gobot::JointControllerGains gains;
        gains.position_stiffness = 100.0;
        gains.velocity_damping = default_velocity_damping;
        server.SetDefaultJointGains(gains);

        gobot::Robot3D* robot = CreateActuatedLimitedHingeScene();
        auto* base = robot->GetChild(0);
        auto* joint = gobot::Object::PointerCastTo<gobot::Joint3D>(base->GetChild(0));
        joint->SetDamping(0.0);
        joint->SetDriveStiffness(25.0);
        joint->SetDriveDamping(1.5);
        joint->SetControlLowerLimit(0.0);
        joint->SetControlUpperLimit(0.0);

        EXPECT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();
        EXPECT_TRUE(server.GetRuntimeScene()->SetJointPositionTarget("limited", "calf", -1.5));
        for (int step = 0; step < 60; ++step) {
            EXPECT_TRUE(server.StepOnce()) << "step=" << step << " err=" << server.GetLastError();
        }
        const gobot::RealType final_pos = joint->GetJointPosition();
        gobot::Object::Delete(robot);
        return final_pos;
    };

    const gobot::RealType pos_without_default = run_with_default_damping(0.0);
    const gobot::RealType pos_with_large_default = run_with_default_damping(10.0);
    EXPECT_NEAR(pos_with_large_default, pos_without_default, 1.0e-6);
#endif
}

TEST(TestSimulationServer, p20_review_tombstoned_scene_root_blocks_simulation_and_recovers_on_undo) {
    auto* world = gobot::Object::New<gobot::Node3D>();
    world->SetName("world");
    gobot::Robot3D* robot = CreateRobotScene();
    world->AddChild(robot);

    gobot::SceneCommandStack stack;
    gobot::SimulationServer server;
    ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();
    ASSERT_EQ(server.GetSceneRoot(), robot);
    ASSERT_TRUE(server.StepOnce()) << server.GetLastError();
    const std::uint64_t frames_before_delete = server.GetFrameCount();

    // Deleting the compiled subtree tombstones it in undo history: SimulationServer must reject it.
    ASSERT_TRUE(stack.Execute(std::make_unique<gobot::RemoveChildNodeCommand>(
            world->GetInstanceId(), robot->GetInstanceId(), true)));
    EXPECT_EQ(server.GetSceneRoot(), nullptr);
    EXPECT_FALSE(server.SyncSceneFromWorld());
    EXPECT_FALSE(server.StepOnce());
    EXPECT_EQ(server.GetFrameCount(), frames_before_delete);

    // Building a new world directly from a tombstoned subtree must also be rejected.
    gobot::SimulationServer second_server;
    EXPECT_FALSE(second_server.BuildWorldFromScene(robot));

    // Undoing delete revives the same ObjectID so the existing simulation world recovers cleanly.
    ASSERT_TRUE(stack.Undo());
    EXPECT_EQ(server.GetSceneRoot(), robot);
    ASSERT_TRUE(server.Reset()) << server.GetLastError();
    ASSERT_TRUE(server.SyncSceneFromWorld()) << server.GetLastError();
    ASSERT_TRUE(server.StepOnce()) << server.GetLastError();

    server.ClearWorld();
    gobot::Object::Delete(world);
}

TEST(TestSimulationServer, p20_r2_async_native_and_control_callback_reject_deleted_scene_root) {
    using namespace gobot;

    auto drain = [](SimulationServer& server) {
        for (int attempt = 0; attempt < 2000; ++attempt) {
            server.AdvanceRealtime(0.0);
            if (!server.IsAsyncOperationPending()) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return false;
    };

    // 1. Native async mode with scene sync: deleting the scene root rejects new RequestStep.
    {
        auto* world = Object::New<Node3D>();
        world->SetName("world");
        Robot3D* robot = CreateRobotScene();
        world->AddChild(robot);

        SceneCommandStack stack;
        SimulationServer server(PhysicsBackendType::Null, false);
        ASSERT_TRUE(server.SetAsyncSteppingEnabled(true));
        server.SetSyncSceneOnFixedStep(true);
        ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();
        ASSERT_TRUE(drain(server));
        ASSERT_TRUE(server.IsWorldReady());

        ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
                world->GetInstanceId(), robot->GetInstanceId(), true)));
        EXPECT_EQ(server.GetSceneRoot(), nullptr);
        EXPECT_FALSE(server.RequestStep());
        ASSERT_TRUE(drain(server));
        EXPECT_EQ(server.GetFrameCount(), 0u);

        // Undoing delete revives the root and allows async stepping again.
        ASSERT_TRUE(stack.Undo());
        EXPECT_EQ(server.GetSceneRoot(), robot);
        EXPECT_TRUE(server.RequestStep()) << server.GetLastError();
        ASSERT_TRUE(drain(server));
        EXPECT_EQ(server.GetFrameCount(), 1u);

        // Async control callback deleting the root must abort submission before advancing.
        EXPECT_FALSE(server.RequestStep([&](RealType) {
            ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
                    world->GetInstanceId(), robot->GetInstanceId(), true)));
        }));
        ASSERT_TRUE(drain(server));
        EXPECT_EQ(server.GetFrameCount(), 1u);

        server.ClearWorld();
        Object::Delete(world);
    }

    // 2. Sync native mode with scene sync: control callback deleting scene root aborts before backend advances.
    {
        auto* world = Object::New<Node3D>();
        world->SetName("world");
        Robot3D* robot = CreateRobotScene();
        world->AddChild(robot);

        SceneCommandStack stack;
        SimulationServer server(PhysicsBackendType::Null, false);
        server.SetSyncSceneOnFixedStep(true);
        ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();

        EXPECT_FALSE(server.StepOnce([&](RealType) {
            ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
                    world->GetInstanceId(), robot->GetInstanceId(), true)));
        }));
        EXPECT_EQ(server.GetFrameCount(), 0u);

        server.ClearWorld();
        Object::Delete(world);
    }
}

TEST(TestSimulationServer, p20_world_only_stepping_does_not_depend_on_authoring_scene_root) {
    using namespace gobot;

    auto drain = [](SimulationServer& server) {
        for (int attempt = 0; attempt < 2000; ++attempt) {
            server.AdvanceRealtime(0.0);
            if (!server.IsAsyncOperationPending()) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return false;
    };

    // Compiled worlds are runtime artifacts: with scene sync disabled, stepping and checkpoints keep
    // working while the authoring root is tombstoned; scene-facing calls are still rejected.
    {
        auto* world = Object::New<Node3D>();
        world->SetName("world");
        Robot3D* robot = CreateRobotScene();
        world->AddChild(robot);

        SceneCommandStack stack;
        SimulationServer server(PhysicsBackendType::Null, false);
        server.SetSyncSceneOnFixedStep(false);
        ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();

        ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
                world->GetInstanceId(), robot->GetInstanceId(), true)));
        EXPECT_EQ(server.GetSceneRoot(), nullptr);
        EXPECT_TRUE(server.StepOnce()) << server.GetLastError();
        EXPECT_EQ(server.GetFrameCount(), 1u);
        EXPECT_TRUE(server.RequestCheckpoint()) << server.GetLastError();
        const SimulationCheckpoint checkpoint = server.GetCompletedCheckpoint();
        ASSERT_TRUE(checkpoint.physics.IsValid());
        EXPECT_FALSE(server.SyncSceneFromWorld());
        EXPECT_FALSE(server.Reset());
        EXPECT_FALSE(server.RequestRestoreCheckpoint(checkpoint));
        EXPECT_TRUE(server.IsWorldReady());
        EXPECT_EQ(server.GetFrameCount(), 1u);

        ASSERT_TRUE(stack.Undo());
        EXPECT_TRUE(server.SyncSceneFromWorld()) << server.GetLastError();
        EXPECT_TRUE(server.RequestRestoreCheckpoint(checkpoint)) << server.GetLastError();
        EXPECT_TRUE(server.Reset()) << server.GetLastError();

        server.ClearWorld();
        Object::Delete(world);
    }

    // Async native mode without scene sync keeps accepting world-only steps, while scene-facing
    // resets, restores, and syncs reject upfront without clobbering state or faulting the server.
    {
        auto* world = Object::New<Node3D>();
        world->SetName("world");
        Robot3D* robot = CreateRobotScene();
        world->AddChild(robot);

        SceneCommandStack stack;
        SimulationServer server(PhysicsBackendType::Null, false);
        ASSERT_TRUE(server.SetAsyncSteppingEnabled(true));
        server.SetSyncSceneOnFixedStep(false);
        ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();
        ASSERT_TRUE(drain(server));

        ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
                world->GetInstanceId(), robot->GetInstanceId(), true)));
        EXPECT_FALSE(server.SyncSceneFromWorld());
        EXPECT_TRUE(server.RequestStep()) << server.GetLastError();
        ASSERT_TRUE(drain(server));
        EXPECT_EQ(server.GetFrameCount(), 1u);
        EXPECT_TRUE(server.RequestCheckpoint()) << server.GetLastError();
        ASSERT_TRUE(drain(server));
        const SimulationCheckpoint checkpoint = server.GetCompletedCheckpoint();
        ASSERT_TRUE(checkpoint.physics.IsValid());
        EXPECT_FALSE(server.Reset());
        EXPECT_FALSE(server.RequestRestoreCheckpoint(checkpoint));
        EXPECT_TRUE(server.IsWorldReady());
        EXPECT_EQ(server.GetFrameCount(), 1u);
        EXPECT_TRUE(server.GetCompletedCheckpoint().physics.IsValid());

        ASSERT_TRUE(stack.Undo());
        EXPECT_TRUE(server.SyncSceneFromWorld()) << server.GetLastError();
        EXPECT_TRUE(server.RequestRestoreCheckpoint(checkpoint)) << server.GetLastError();
        ASSERT_TRUE(drain(server));
        EXPECT_TRUE(server.IsWorldReady());
        EXPECT_TRUE(server.Reset()) << server.GetLastError();
        ASSERT_TRUE(drain(server));
        EXPECT_TRUE(server.IsWorldReady());
        server.ClearWorld();
        Object::Delete(world);
    }
}

TEST(TestSimulationServer, p20_r2_external_session_blocks_deleted_root_on_reset_callback_and_inflight_sync) {
    using namespace gobot;

    // 1. Synchronous external session: ResetExternalSession(token) and control callback reject deleted root.
    {
        auto* world = Object::New<Node3D>();
        auto* child = Object::New<Node3D>();
        child->SetName("scene");
        world->AddChild(child);

        SceneCommandStack stack;
        SimulationServer server(PhysicsBackendType::Null, false);
        auto driver = MakeRef<TestExternalSimulationDriver>();
        const auto token = server.BeginExternalSession(driver, child, static_cast<RealType>(0.01), 1);
        ASSERT_NE(token, 0u);

        ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
                world->GetInstanceId(), child->GetInstanceId(), true)));
        EXPECT_EQ(server.GetSceneRoot(), nullptr);
        EXPECT_FALSE(server.Reset());
        EXPECT_FALSE(server.ResetExternalSession(token));
        EXPECT_EQ(driver->reset_count, 0);
        EXPECT_EQ(driver->sync_count, 0);

        // Undo revives root; deleting root inside sync control callback aborts before Step().
        ASSERT_TRUE(stack.Undo());
        EXPECT_FALSE(server.StepOnce([&](RealType) {
            ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
                    world->GetInstanceId(), child->GetInstanceId(), true)));
        }));
        EXPECT_EQ(driver->step_count, 0);
        EXPECT_EQ(server.GetFrameCount(), 0u);

        // Undo again; deleting root inside driver->Reset() must skip driver->SyncScene().
        ASSERT_TRUE(stack.Undo());
        driver->reset_callback = [&]() {
            ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
                    world->GetInstanceId(), child->GetInstanceId(), true)));
        };
        EXPECT_FALSE(server.ResetExternalSession(token));
        EXPECT_EQ(driver->reset_count, 1);
        EXPECT_EQ(driver->sync_count, 0);

        ASSERT_TRUE(server.EndExternalSession(token));
        Object::Delete(world);
    }

    // 2. Asynchronous external session: in-flight completion skips SyncScene(), and callback deletion aborts Step().
    {
        auto* world = Object::New<Node3D>();
        auto* child = Object::New<Node3D>();
        child->SetName("async_scene");
        world->AddChild(child);

        SceneCommandStack stack;
        SimulationServer server(PhysicsBackendType::Null, false);
        auto driver = MakeRef<TestExternalSimulationDriver>();
        driver->asynchronous = true;
        driver->ready = true;
        const RealType dt = static_cast<RealType>(0.01);
        const auto token = server.BeginExternalSession(driver, child, dt, 1);
        ASSERT_NE(token, 0u);
        server.SetSyncSceneOnFixedStep(true);

        // Callback deleting root in async RequestStep must abort before driver->Step().
        EXPECT_FALSE(server.RequestStep([&](RealType) {
            ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
                    world->GetInstanceId(), child->GetInstanceId(), true)));
        }));
        EXPECT_EQ(driver->step_count, 0);

        // Restore root, submit an in-flight step, delete root before completion, then poll.
        ASSERT_TRUE(stack.Undo());
        ASSERT_TRUE(server.RequestStep()) << server.GetLastError();
        EXPECT_EQ(driver->step_count, 1);
        ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
                world->GetInstanceId(), child->GetInstanceId(), true)));
        EXPECT_EQ(server.GetSceneRoot(), nullptr);

        driver->completion = ExternalSimulationCompletion{
                .step = {.completed = true, .advanced_time = dt, .state_valid = true},
                .tick = 1,
                .simulation_time = dt,
                .physics_step = true};
        server.AdvanceRealtime(0.0);
        EXPECT_EQ(driver->sync_count, 0);
        EXPECT_TRUE(server.IsFaulted());

        ASSERT_TRUE(server.EndExternalSession(token));
        Object::Delete(world);
    }
}

TEST(TestSimulationServer, async_inflight_completion_defers_sync_while_scene_root_is_tombstoned) {
    using namespace gobot;

    auto drain = [](SimulationServer& server) {
        for (int attempt = 0; attempt < 2000; ++attempt) {
            server.AdvanceRealtime(0.0);
            if (!server.IsAsyncOperationPending()) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return false;
    };

    // 1. In-flight async Reset and Step defer scene sync while the root is tombstoned, avoid
    // faulting the world, and automatically flush to the revived root on the next poll after Undo.
    {
        auto* world = Object::New<Node3D>();
        world->SetName("world");
        Robot3D* robot = CreateRobotScene();
        auto* joint = Object::PointerCastTo<Joint3D>(robot->GetChild(1));
        ASSERT_NE(joint, nullptr);
        robot->SetMode(RobotMode::Motion);
        joint->SetJointPosition(0.0);
        world->AddChild(robot);

        SceneCommandStack stack;
        SimulationServer server(PhysicsBackendType::Null, false);
        ASSERT_TRUE(server.SetAsyncSteppingEnabled(true));
        server.SetSyncSceneOnFixedStep(false);
        ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();
        ASSERT_TRUE(drain(server));

        // Queue async Reset, then tombstone the compiled root before polling its completion.
        joint->SetJointPosition(0.75);
        ASSERT_TRUE(server.Reset()) << server.GetLastError();
        ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
                world->GetInstanceId(), robot->GetInstanceId(), true)));
        ASSERT_TRUE(drain(server));

        EXPECT_FALSE(server.IsFaulted());
        EXPECT_TRUE(server.IsWorldReady());
        EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 0.75);
        EXPECT_FALSE(server.SyncSceneFromWorld());
        EXPECT_FALSE(server.IsFaulted());

        // Polling again while still tombstoned keeps deferring without writing or faulting.
        server.AdvanceRealtime(0.0);
        EXPECT_FALSE(server.IsFaulted());
        EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 0.75);

        // Undoing delete revives the root; the next poll automatically flushes the deferred reset.
        ASSERT_TRUE(stack.Undo());
        server.AdvanceRealtime(0.0);
        EXPECT_FALSE(server.IsFaulted());
        EXPECT_TRUE(server.IsWorldReady());
        EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 0.0);

        // Same check for an in-flight Step with scene sync enabled.
        server.SetSyncSceneOnFixedStep(true);
        joint->SetJointPosition(0.5);
        ASSERT_TRUE(server.RequestStep()) << server.GetLastError();
        ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
                world->GetInstanceId(), robot->GetInstanceId(), true)));
        ASSERT_TRUE(drain(server));

        EXPECT_FALSE(server.IsFaulted());
        EXPECT_TRUE(server.IsWorldReady());
        EXPECT_EQ(server.GetFrameCount(), 1u);
        EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 0.5);

        ASSERT_TRUE(stack.Undo());
        server.AdvanceRealtime(0.0);
        EXPECT_FALSE(server.IsFaulted());
        EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 0.0);

        server.ClearWorld();
        Object::Delete(world);
    }

    // 2. In-flight async RequestRestoreCheckpoint defers sync while tombstoned and can also be
    // flushed explicitly via SyncSceneFromWorld() after Undo.
    {
        auto* world = Object::New<Node3D>();
        world->SetName("world");
        Robot3D* robot = CreateRobotScene();
        auto* joint = Object::PointerCastTo<Joint3D>(robot->GetChild(1));
        ASSERT_NE(joint, nullptr);
        robot->SetMode(RobotMode::Motion);
        joint->SetJointPosition(0.0);
        world->AddChild(robot);

        SceneCommandStack stack;
        SimulationServer server(PhysicsBackendType::Null, false);
        ASSERT_TRUE(server.SetAsyncSteppingEnabled(true));
        server.SetSyncSceneOnFixedStep(false);
        ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();
        ASSERT_TRUE(drain(server));

        ASSERT_TRUE(server.RequestCheckpoint()) << server.GetLastError();
        ASSERT_TRUE(drain(server));
        const SimulationCheckpoint checkpoint = server.GetCompletedCheckpoint();
        ASSERT_TRUE(checkpoint.physics.IsValid());

        joint->SetJointPosition(0.6);
        ASSERT_TRUE(server.RequestRestoreCheckpoint(checkpoint)) << server.GetLastError();
        ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
                world->GetInstanceId(), robot->GetInstanceId(), true)));
        ASSERT_TRUE(drain(server));

        EXPECT_FALSE(server.IsFaulted());
        EXPECT_TRUE(server.IsWorldReady());
        EXPECT_NEAR(joint->GetJointPosition(), 0.6, CMP_EPSILON);

        ASSERT_TRUE(stack.Undo());
        EXPECT_TRUE(server.SyncSceneFromWorld()) << server.GetLastError();
        EXPECT_FALSE(server.IsFaulted());
        EXPECT_DOUBLE_EQ(joint->GetJointPosition(), 0.0);

        server.ClearWorld();
        Object::Delete(world);
    }

    // 3. If the tombstoned root is permanently destroyed while a deferred sync is pending, the
    // next poll latches a scene synchronization failure instead of staying silently ready.
    {
        auto* world = Object::New<Node3D>();
        world->SetName("world");
        Robot3D* robot = CreateRobotScene();
        world->AddChild(robot);

        SceneCommandStack stack;
        SimulationServer server(PhysicsBackendType::Null, false);
        ASSERT_TRUE(server.SetAsyncSteppingEnabled(true));
        server.SetSyncSceneOnFixedStep(false);
        ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();
        ASSERT_TRUE(drain(server));

        ASSERT_TRUE(server.Reset()) << server.GetLastError();
        ASSERT_TRUE(stack.Execute(std::make_unique<RemoveChildNodeCommand>(
                world->GetInstanceId(), robot->GetInstanceId(), true)));
        ASSERT_TRUE(drain(server));
        EXPECT_FALSE(server.IsFaulted());
        EXPECT_TRUE(server.IsWorldReady());

        // Clearing the undo stack frees the tombstoned root permanently.
        stack.Clear();
        server.AdvanceRealtime(0.0);
        EXPECT_TRUE(server.IsFaulted());
        EXPECT_TRUE(server.IsPaused());
        EXPECT_FALSE(server.IsWorldReady());

        server.ClearWorld();
        Object::Delete(world);
    }
}

TEST(TestSimulationServer, b3a_sync_fixed_step_completed_fires_per_substep_and_pause_abort_clears_accumulator) {
    using namespace gobot;
    SimulationServer server(PhysicsBackendType::Null, false);
    server.SetFixedTimeStep(0.002);
    server.SetMaxSubSteps(8);
    server.SetPaused(false);

    Robot3D* robot = CreateRobotScene();
    ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();

    std::vector<std::uint64_t> ticks;
    std::vector<RealType> times;
    const auto epoch = server.GetSessionClockEpoch();
    const auto cb_id = server.SetFixedStepCompletedCallback(
            [&](const std::shared_ptr<const SimulationStateFrame>& frame) {
                ASSERT_NE(frame, nullptr);
                EXPECT_EQ(frame->epoch, epoch);
                EXPECT_TRUE(frame->has_full_physics_state);
                EXPECT_TRUE(frame->has_contact_state);
                EXPECT_TRUE(frame->step.completed);
                EXPECT_TRUE(frame->step.state_valid);
                EXPECT_EQ(frame->state.robots.size(), 1u);
                ticks.push_back(frame->tick);
                times.push_back(frame->simulation_time);
                if (frame->tick == 3) {
                    // Abort mid-frame on substep 2 of an 8-substep budget.
                    server.SetPaused(true);
                }
            },
            true);
    ASSERT_NE(cb_id, 0u);

    // 1. Single synchronous step triggers exactly once.
    ASSERT_TRUE(server.StepOnce());
    ASSERT_EQ(ticks.size(), 1u);
    EXPECT_EQ(ticks.back(), 1u);
    EXPECT_NEAR(times.back(), 0.002, CMP_EPSILON);

    // 2. Multi-substep budget (8 substeps = 0.016 s) must halt immediately on tick 3 (2 substeps).
    EXPECT_EQ(server.Step(0.016), 2);
    EXPECT_EQ(server.GetFrameCount(), 3u);
    EXPECT_EQ(server.GetLastStepCount(), 2);
    EXPECT_TRUE(server.IsPaused());
    EXPECT_FALSE(server.IsFaulted());
    EXPECT_DOUBLE_EQ(server.GetAccumulator(), 0.0);
    ASSERT_EQ(ticks.size(), 3u);
    EXPECT_EQ(ticks, (std::vector<std::uint64_t>{1u, 2u, 3u}));

    // 3. Resuming after abort must NOT catch up the 6 cancelled substeps.
    server.SetPaused(false);
    EXPECT_EQ(server.Step(0.002), 1);
    EXPECT_EQ(server.GetFrameCount(), 4u);
    EXPECT_EQ(server.GetLastStepCount(), 1);
    EXPECT_EQ(ticks.size(), 4u);
    EXPECT_EQ(ticks.back(), 4u);

    EXPECT_TRUE(server.ClearFixedStepCompletedCallback(cb_id));
    server.ClearWorld();
    Object::Delete(robot);
}

TEST(TestSimulationServer, b3a_completed_callback_rejects_recursive_stepping_and_preserves_counts_and_frame) {
    using namespace gobot;
    Robot3D* robot = CreateRobotScene();

    // 1. Synchronous recursive stepping rejection.
    {
        SimulationServer server(PhysicsBackendType::Null, false);
        server.SetFixedTimeStep(0.002);
        server.SetPaused(false);
        ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();

        int calls = 0;
        std::shared_ptr<const SimulationStateFrame> observed_frame;
        server.SetFixedStepCompletedCallback(
                [&](const std::shared_ptr<const SimulationStateFrame>& frame) {
                    ++calls;
                    observed_frame = frame;
                    EXPECT_FALSE(server.StepOnce());
                    EXPECT_FALSE(server.GetLastError().empty());
                    EXPECT_EQ(server.Step(0.002), 0);
                    EXPECT_EQ(server.AdvanceRealtime(0.002), 0);
                    EXPECT_FALSE(server.RequestStep());
                    EXPECT_EQ(server.GetFrameCount(), 1u);
                });

        ASSERT_TRUE(server.StepOnce());
        EXPECT_EQ(calls, 1);
        EXPECT_EQ(server.GetFrameCount(), 1u);
        EXPECT_EQ(server.GetLastStepCount(), 1);
        EXPECT_FALSE(server.IsFaulted());
        ASSERT_NE(observed_frame, nullptr);
        EXPECT_EQ(observed_frame->tick, 1u);
        server.ClearWorld();
    }

    // 2. Asynchronous recursive RequestStep / AdvanceRealtime rejection.
    {
        SimulationServer server(PhysicsBackendType::Null, false);
        server.SetFixedTimeStep(0.002);
        ASSERT_TRUE(server.SetAsyncSteppingEnabled(true));
        ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();

        auto drain = [](SimulationServer& sim) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            while (std::chrono::steady_clock::now() < deadline) {
                sim.AdvanceRealtime(0.0);
                if (!sim.IsAsyncOperationPending() && sim.IsWorldReady()) {
                    return true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return false;
        };
        ASSERT_TRUE(drain(server));

        int calls = 0;
        server.SetFixedStepCompletedCallback(
                [&](const std::shared_ptr<const SimulationStateFrame>& frame) {
                    ++calls;
                    EXPECT_EQ(frame->tick, 1u);
                    EXPECT_FALSE(server.RequestStep());
                    EXPECT_FALSE(server.GetLastError().empty());
                    EXPECT_EQ(server.AdvanceRealtime(0.002), 0);
                    EXPECT_FALSE(server.StepOnce());
                    server.SetPaused(true);
                });

        ASSERT_TRUE(server.RequestStep());
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (calls == 0 && std::chrono::steady_clock::now() < deadline) {
            server.AdvanceRealtime(0.002);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_EQ(calls, 1);
        EXPECT_EQ(server.GetFrameCount(), 1u);
        EXPECT_FALSE(server.IsAsyncOperationPending());
        EXPECT_FALSE(server.IsFaulted());
        server.ClearWorld();
    }

    Object::Delete(robot);
}

TEST(TestSimulationServer, b3a_completed_callback_exception_preserves_error_and_stops_remaining_substeps) {
    using namespace gobot;
    Robot3D* robot = CreateRobotScene();

    // 1. Sync multi-substep: throw on substep 2 halts remaining 6 substeps and preserves exact error.
    {
        SimulationServer server(PhysicsBackendType::Null, false);
        server.SetFixedTimeStep(0.002);
        server.SetMaxSubSteps(8);
        server.SetPaused(false);
        ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();

        server.SetFixedStepCompletedCallback(
                [](const std::shared_ptr<const SimulationStateFrame>& frame) {
                    if (frame->tick == 2) {
                        throw std::runtime_error("unexpected contact threshold exceeded");
                    }
                });

        EXPECT_EQ(server.Step(0.016), 2);
        EXPECT_EQ(server.GetFrameCount(), 2u);
        EXPECT_EQ(server.GetLastStepCount(), 2);
        EXPECT_TRUE(server.IsFaulted());
        EXPECT_TRUE(server.IsPaused());
        EXPECT_DOUBLE_EQ(server.GetAccumulator(), 0.0);
        EXPECT_EQ(server.GetLastError(), "unexpected contact threshold exceeded");
        server.ClearWorld();
    }

    // 2. Sync StepOnce exception preserves error, faulted flag, and completed count.
    {
        SimulationServer server(PhysicsBackendType::Null, false);
        server.SetFixedTimeStep(0.002);
        ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();
        server.SetFixedStepCompletedCallback(
                [](const std::shared_ptr<const SimulationStateFrame>&) {
                    throw std::runtime_error("step_once_abort");
                });

        EXPECT_FALSE(server.StepOnce());
        EXPECT_EQ(server.GetFrameCount(), 1u);
        EXPECT_EQ(server.GetLastStepCount(), 1);
        EXPECT_TRUE(server.IsFaulted());
        EXPECT_TRUE(server.IsPaused());
        EXPECT_EQ(server.GetLastError(), "step_once_abort");
        server.ClearWorld();
    }

    // 3. Callback resets/changes epoch before throwing: new session must NOT be faulted or polluted.
    {
        SimulationServer server(PhysicsBackendType::Null, false);
        server.SetFixedTimeStep(0.002);
        server.SetPaused(false);
        ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();
        server.SetFixedStepCompletedCallback(
                [&](const std::shared_ptr<const SimulationStateFrame>&) {
                    ASSERT_TRUE(server.Reset());
                    throw std::runtime_error("old_epoch_error");
                },
                true);

        EXPECT_EQ(server.Step(0.008), 1);
        EXPECT_FALSE(server.IsFaulted());
        EXPECT_TRUE(server.GetLastError().empty()) << server.GetLastError();
        EXPECT_EQ(server.GetFrameCount(), 0u);
        EXPECT_EQ(server.GetLastStepCount(), 0);
        server.ClearWorld();
    }

    // 4. Async worker completion callback exception latches failure and blocks next submission.
    {
        SimulationServer server(PhysicsBackendType::Null, false);
        server.SetFixedTimeStep(0.002);
        ASSERT_TRUE(server.SetAsyncSteppingEnabled(true));
        ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();

        const auto deadline_init = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (std::chrono::steady_clock::now() < deadline_init) {
            server.AdvanceRealtime(0.0);
            if (!server.IsAsyncOperationPending() && server.IsWorldReady()) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_TRUE(server.IsWorldReady());

        server.SetFixedStepCompletedCallback(
                [](const std::shared_ptr<const SimulationStateFrame>&) {
                    throw std::runtime_error("async_safety_abort");
                });
        server.SetPaused(false);
        ASSERT_EQ(server.AdvanceRealtime(0.016), 0);
        ASSERT_TRUE(server.IsAsyncOperationPending());

        int polled_total = 0;
        const auto deadline_step = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (polled_total == 0 && std::chrono::steady_clock::now() < deadline_step) {
            polled_total += server.AdvanceRealtime(0.016);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_EQ(polled_total, 1);
        EXPECT_EQ(server.GetFrameCount(), 1u);
        EXPECT_TRUE(server.IsFaulted());
        EXPECT_TRUE(server.IsPaused());
        EXPECT_FALSE(server.IsAsyncOperationPending());
        EXPECT_EQ(server.GetLastError(), "async_safety_abort");
        server.ClearWorld();
    }

    Object::Delete(robot);
}

TEST(TestSimulationServer, b3a_async_fixed_step_completed_order_pause_abort_and_non_step_filtering) {
    using namespace gobot;
    Robot3D* robot = CreateRobotScene();
    SimulationServer server(PhysicsBackendType::Null, false);
    server.SetFixedTimeStep(0.002);
    server.SetMaxSubSteps(8);
    ASSERT_TRUE(server.SetAsyncSteppingEnabled(true));

    std::vector<std::uint64_t> ticks;
    bool pause_on_tick_2 = false;
    server.SetFixedStepCompletedCallback(
            [&](const std::shared_ptr<const SimulationStateFrame>& frame) {
                ASSERT_NE(frame, nullptr);
                EXPECT_TRUE(frame->has_full_physics_state);
                EXPECT_TRUE(frame->has_contact_state);
                // Frame must already be published before callback runs, and next step not submitted yet.
                auto published = server.CaptureStateFrame();
                ASSERT_NE(published, nullptr);
                EXPECT_EQ(published->tick, frame->tick);
                EXPECT_FALSE(server.IsAsyncOperationPending());
                ticks.push_back(frame->tick);
                if (pause_on_tick_2 && frame->tick == 2) {
                    server.SetPaused(true);
                }
            });

    auto drain_paused = [&]() {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (std::chrono::steady_clock::now() < deadline) {
            server.AdvanceRealtime(0.0);
            if (!server.IsAsyncOperationPending() && server.IsWorldReady()) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return false;
    };

    // 1. Install, CaptureCheckpoint, RestoreCheckpoint, Reset must NOT fire FixedStepCompleted.
    ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();
    ASSERT_TRUE(drain_paused());
    EXPECT_TRUE(ticks.empty());

    ASSERT_TRUE(server.RequestCheckpoint()) << server.GetLastError();
    ASSERT_TRUE(drain_paused());
    const SimulationCheckpoint cp = server.GetCompletedCheckpoint();
    ASSERT_TRUE(cp.physics.IsValid());
    EXPECT_TRUE(ticks.empty());

    ASSERT_TRUE(server.RequestRestoreCheckpoint(cp)) << server.GetLastError();
    ASSERT_TRUE(drain_paused());
    EXPECT_TRUE(ticks.empty());

    ASSERT_TRUE(server.Reset()) << server.GetLastError();
    ASSERT_TRUE(drain_paused());
    EXPECT_TRUE(ticks.empty());

    // 2. Single step while paused fires exactly once.
    ASSERT_TRUE(server.IsPaused());
    ASSERT_TRUE(server.RequestStep());
    ASSERT_TRUE(drain_paused());
    EXPECT_EQ(ticks, (std::vector<std::uint64_t>{1u}));

    // 3. Realtime AdvanceRealtime: pause on tick 2 completion blocks next RequestStep and clears accumulator.
    pause_on_tick_2 = true;
    server.SetPaused(false);
    ASSERT_EQ(server.AdvanceRealtime(0.016), 0);
    ASSERT_TRUE(server.IsAsyncOperationPending());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (ticks.size() < 2u && std::chrono::steady_clock::now() < deadline) {
        server.AdvanceRealtime(0.016);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_EQ(ticks, (std::vector<std::uint64_t>{1u, 2u}));
    EXPECT_TRUE(server.IsPaused());
    EXPECT_FALSE(server.IsAsyncOperationPending());
    EXPECT_DOUBLE_EQ(server.GetAccumulator(), 0.0);

    // 4. Unpausing with dt=0.002 submits only 1 step (no cancelled debt catch-up).
    pause_on_tick_2 = false;
    server.SetPaused(false);
    ASSERT_EQ(server.AdvanceRealtime(0.002), 0);
    EXPECT_DOUBLE_EQ(server.GetAccumulator(), 0.0);
    ASSERT_TRUE(server.IsAsyncOperationPending());
    server.SetPaused(true);
    ASSERT_TRUE(drain_paused());
    EXPECT_EQ(ticks, (std::vector<std::uint64_t>{1u, 2u, 3u}));

    server.ClearWorld();
    Object::Delete(robot);
}

TEST(TestSimulationServer, b3a_completed_callback_ownership_ids_epoch_expiry_and_reentrant_session_changes) {
    using namespace gobot;
    Robot3D* robot = CreateRobotScene();
    SimulationServer server(PhysicsBackendType::Null, false);
    server.SetFixedTimeStep(0.002);
    server.SetMaxSubSteps(8);
    server.SetPaused(false);
    ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();

    // 1. Same-epoch ownership IDs prevent old registrant from clearing replacement.
    int count_a = 0;
    int count_b = 0;
    const auto id_a = server.SetFixedStepCompletedCallback(
            [&](const std::shared_ptr<const SimulationStateFrame>&) { ++count_a; }, true);
    const auto id_b = server.SetFixedStepCompletedCallback(
            [&](const std::shared_ptr<const SimulationStateFrame>&) { ++count_b; }, true);
    EXPECT_NE(id_a, 0u);
    EXPECT_NE(id_b, 0u);
    EXPECT_NE(id_a, id_b);
    EXPECT_FALSE(server.ClearFixedStepCompletedCallback(id_a));
    ASSERT_TRUE(server.StepOnce());
    EXPECT_EQ(count_a, 0);
    EXPECT_EQ(count_b, 1);

    // 2. Epoch-bound callback automatically expires across Reset / ClearWorld / BuildWorldFromScene.
    ASSERT_TRUE(server.Reset());
    EXPECT_FALSE(server.ClearFixedStepCompletedCallback(id_b));
    ASSERT_TRUE(server.StepOnce());
    EXPECT_EQ(count_b, 1);

    // 3. Reentrant BuildWorldFromScene + installing a new epoch-bound callback inside FixedStepCompleted.
    int old_epoch_calls = 0;
    int new_epoch_calls = 0;
    server.SetFixedStepCompletedCallback(
            [&](const std::shared_ptr<const SimulationStateFrame>& frame) {
                ++old_epoch_calls;
                if (frame->tick == 2) {
                    ASSERT_TRUE(server.BuildWorldFromScene(robot)) << server.GetLastError();
                    server.SetFixedStepCompletedCallback(
                            [&](const std::shared_ptr<const SimulationStateFrame>&) {
                                ++new_epoch_calls;
                            },
                            true);
                }
            },
            true);

    // Step(0.016) starts at tick 1 -> tick 2 rebuilds world -> remaining substeps stop immediately!
    EXPECT_EQ(server.Step(0.016), 1);
    EXPECT_EQ(old_epoch_calls, 1);
    EXPECT_EQ(new_epoch_calls, 0);
    EXPECT_EQ(server.GetFrameCount(), 0u);
    EXPECT_EQ(server.GetLastStepCount(), 0);
    EXPECT_TRUE(server.GetLastError().empty()) << server.GetLastError();

    // Next step uses the replacement callback cleanly.
    ASSERT_TRUE(server.StepOnce());
    EXPECT_EQ(old_epoch_calls, 1);
    EXPECT_EQ(new_epoch_calls, 1);

    // 4. Reentrant ClearWorld inside StepOnce leaves cleared server clean with no bogus error.
    server.SetFixedStepCompletedCallback(
            [&](const std::shared_ptr<const SimulationStateFrame>&) {
                server.ClearWorld();
            },
            true);
    EXPECT_TRUE(server.StepOnce());
    EXPECT_FALSE(server.HasWorld());
    EXPECT_EQ(server.GetFrameCount(), 0u);
    EXPECT_EQ(server.GetLastStepCount(), 0);
    EXPECT_TRUE(server.GetLastError().empty()) << server.GetLastError();

    Object::Delete(robot);
}

TEST(TestSimulationServer, b3a_external_driver_missing_throwing_stale_and_contact_only_state_frames) {
    using namespace gobot;
    auto* root = Object::New<Node>();

    // 1. Sync external driver: nullptr frame, throwing CaptureStateFrame, and stale tick frame.
    {
        SimulationServer server(PhysicsBackendType::Null, false);
        auto driver = MakeRef<TestExternalSimulationDriver>();
        ASSERT_NE(server.BeginExternalSession(driver, root, 0.002, 4), 0u);
        server.SetPaused(false);

        std::vector<std::shared_ptr<const SimulationStateFrame>> frames;
        server.SetFixedStepCompletedCallback(
                [&](const std::shared_ptr<const SimulationStateFrame>& frame) {
                    frames.push_back(frame);
                },
                true);

        // (a) Missing frame -> valid clock, explicit has_full_physics_state=false, has_contact_state=false.
        driver->frame.reset();
        ASSERT_TRUE(server.StepOnce());
        ASSERT_EQ(frames.size(), 1u);
        EXPECT_EQ(frames[0]->tick, 1u);
        EXPECT_NEAR(frames[0]->simulation_time, 0.002, 1e-6);
        EXPECT_FALSE(frames[0]->has_full_physics_state);
        EXPECT_FALSE(frames[0]->has_contact_state);
        EXPECT_TRUE(frames[0]->state.robots.empty());

        // (b) CaptureStateFrame throws -> isolated cleanly, still notifies clock-only frame without faulting.
        driver->throw_in_capture_frame = true;
        ASSERT_TRUE(server.StepOnce());
        EXPECT_FALSE(server.IsFaulted());
        ASSERT_EQ(frames.size(), 2u);
        EXPECT_EQ(frames[1]->tick, 2u);
        EXPECT_FALSE(frames[1]->has_full_physics_state);
        EXPECT_FALSE(frames[1]->has_contact_state);
        driver->throw_in_capture_frame = false;

        // (c) Stale tick frame (tick=1 when current tick=3) -> state discarded, clock-only frame delivered.
        auto stale = std::make_shared<SimulationStateFrame>();
        stale->epoch = server.GetSessionClockEpoch();
        stale->tick = 1u;
        stale->state.robots.push_back(PhysicsRobotState{.name = "stale_bot"});
        driver->frame = stale;
        ASSERT_TRUE(server.StepOnce());
        ASSERT_EQ(frames.size(), 3u);
        EXPECT_EQ(frames[2]->tick, 3u);
        EXPECT_FALSE(frames[2]->has_full_physics_state);
        EXPECT_FALSE(frames[2]->has_contact_state);
        EXPECT_TRUE(frames[2]->state.robots.empty());

        server.ClearWorld();
    }

    // 2. Async external driver: contact-only snapshot preserves has_contact_state=true & has_full_physics_state=false,
    //    non-physics completion fires 0x, and callback pause blocks next RequestStep.
    {
        SimulationServer server(PhysicsBackendType::Null, false);
        auto driver = MakeRef<TestExternalSimulationDriver>();
        driver->asynchronous = true;
        ASSERT_NE(server.BeginExternalSession(driver, root, 0.002, 4), 0u);
        server.SetPaused(false);

        std::vector<std::shared_ptr<const SimulationStateFrame>> frames;
        server.SetFixedStepCompletedCallback(
                [&](const std::shared_ptr<const SimulationStateFrame>& frame) {
                    frames.push_back(frame);
                    server.SetPaused(true);
                },
                true);

        // Non-physics completion (init/reset ready) must NOT fire callback.
        driver->completion = ExternalSimulationCompletion{.step = {.completed = true}, .physics_step = false};
        EXPECT_EQ(server.AdvanceRealtime(0.002), 0);
        EXPECT_TRUE(frames.empty());
        EXPECT_EQ(driver->step_count, 1);

        // Physics completion with CaptureContactStateFrame (contact-only, matching tick=1).
        SimulationSnapshot snap;
        snap.epoch = server.GetSessionClockEpoch();
        snap.clocks.push_back({.tick = 1u, .microstep = 1u, .time = 0.002});
        SimulationContact contact;
        contact.body.robot_name = "bot";
        contact.body.link_name = "foot";
        contact.normal = {0.0, 0.0, 1.0};
        contact.force = {0.0, 0.0, 12.0};
        snap.contacts.push_back(contact);
        driver->frame = CaptureContactStateFrame(snap);
        driver->completion = ExternalSimulationCompletion{
                .step = {.completed = true, .advanced_time = 0.002},
                .tick = 1u,
                .simulation_time = 0.002,
                .physics_step = true};

        EXPECT_EQ(server.AdvanceRealtime(0.016), 1);
        ASSERT_EQ(frames.size(), 1u);
        EXPECT_EQ(frames[0]->tick, 1u);
        EXPECT_FALSE(frames[0]->has_full_physics_state);
        EXPECT_TRUE(frames[0]->has_contact_state);
        EXPECT_EQ(frames[0]->state.contacts.size(), 1u);
        EXPECT_TRUE(server.IsPaused());
        EXPECT_EQ(driver->step_count, 1);  // Callback pause prevented submitting step 2.

        server.ClearWorld();
    }

    Object::Delete(root);
}

TEST(TestSimulationServer, b3a_p1_external_freshness_epoch_contract_and_p2_stateful_callback) {
    using namespace gobot;
    auto* root = Object::New<Node>();

    // 1. P1: Repeated initialization frame (same epoch, tick=0) must NEVER impersonate tick 1 or 2.
    {
        SimulationServer server(PhysicsBackendType::Null, false);
        auto driver = MakeRef<TestExternalSimulationDriver>();
        ASSERT_NE(server.BeginExternalSession(driver, root, 0.002, 4), 0u);
        ASSERT_EQ(driver->epoch_notification_count, 1);
        ASSERT_EQ(driver->notified_clock_epoch, server.GetSessionClockEpoch());
        server.SetPaused(false);

        auto init_frame = std::make_shared<SimulationStateFrame>();
        init_frame->epoch = driver->notified_clock_epoch;
        init_frame->tick = 0u;
        init_frame->has_full_physics_state = true;
        init_frame->has_contact_state = true;
        init_frame->state.robots.push_back(PhysicsRobotState{.name = "init_bot"});
        driver->frame = init_frame;

        std::vector<std::shared_ptr<const SimulationStateFrame>> frames;
        server.SetFixedStepCompletedCallback(
                [&](const std::shared_ptr<const SimulationStateFrame>& frame) {
                    frames.push_back(frame);
                },
                false);

        ASSERT_TRUE(server.StepOnce());
        ASSERT_TRUE(server.StepOnce());
        ASSERT_EQ(frames.size(), 2u);
        for (std::size_t i = 0; i < 2; ++i) {
            EXPECT_EQ(frames[i]->epoch, server.GetSessionClockEpoch());
            EXPECT_EQ(frames[i]->tick, i + 1u);
            EXPECT_FALSE(frames[i]->has_full_physics_state);
            EXPECT_FALSE(frames[i]->has_contact_state);
            EXPECT_TRUE(frames[i]->state.robots.empty());
            EXPECT_TRUE(frames[i]->state.contacts.empty());
        }

        // 2. P1: Unmapped private provider epoch (epoch=1 while server epoch >= 3) with matching tick
        //    cannot prove session freshness and must downgrade to clock-only; honoring
        //    OnSessionClockEpochChanged preserves contacts before and after Reset(), while a stale
        //    pre-reset (old_epoch, tick=1) frame is rejected on post-reset step 1.
        ASSERT_GE(server.GetSessionClockEpoch(), 3u);
        SimulationSnapshot private_epoch_snap;
        private_epoch_snap.epoch = 1u;  // Private provider counter != server_clock_epoch_.
        private_epoch_snap.clocks.push_back({.tick = 3u, .microstep = 3u, .time = 0.006});
        SimulationContact contact;
        contact.body.robot_name = "bot";
        contact.body.link_name = "foot";
        contact.normal = {0.0, 0.0, 1.0};
        contact.force = {0.0, 0.0, 25.0};
        private_epoch_snap.contacts.push_back(contact);
        driver->frame = CaptureContactStateFrame(private_epoch_snap);

        ASSERT_TRUE(server.StepOnce());
        ASSERT_EQ(frames.size(), 3u);
        EXPECT_EQ(frames[2]->tick, 3u);
        EXPECT_FALSE(frames[2]->has_full_physics_state);
        EXPECT_FALSE(frames[2]->has_contact_state);
        EXPECT_TRUE(frames[2]->state.contacts.empty());

        // Driver maps snapshot to server's notified_clock_epoch -> contacts preserved on tick 4.
        const std::uint64_t pre_reset_epoch = driver->notified_clock_epoch;
        SimulationSnapshot mapped_snap = private_epoch_snap;
        mapped_snap.epoch = pre_reset_epoch;
        mapped_snap.clocks[0] = {.tick = 4u, .microstep = 4u, .time = 0.008};
        driver->frame = CaptureContactStateFrame(mapped_snap);

        ASSERT_TRUE(server.StepOnce());
        ASSERT_EQ(frames.size(), 4u);
        EXPECT_EQ(frames[3]->epoch, pre_reset_epoch);
        EXPECT_EQ(frames[3]->tick, 4u);
        EXPECT_FALSE(frames[3]->has_full_physics_state);
        EXPECT_TRUE(frames[3]->has_contact_state);
        ASSERT_EQ(frames[3]->state.contacts.size(), 1u);

        // Reset advances server clock epoch and notifies driver BEFORE post-reset SyncScene().
        std::uint64_t epoch_seen_in_sync_after_reset = 0;
        driver->sync_callback = [&]() {
            epoch_seen_in_sync_after_reset = driver->notified_clock_epoch;
        };
        ASSERT_TRUE(server.Reset());
        driver->sync_callback = {};
        const std::uint64_t post_reset_epoch = server.GetSessionClockEpoch();
        EXPECT_GT(post_reset_epoch, pre_reset_epoch);
        EXPECT_EQ(driver->notified_clock_epoch, post_reset_epoch);
        EXPECT_EQ(epoch_seen_in_sync_after_reset, post_reset_epoch);

        // Pre-reset stale frame (pre_reset_epoch, tick=1) must be rejected on post-reset tick 1.
        SimulationSnapshot stale_pre_reset_tick1 = private_epoch_snap;
        stale_pre_reset_tick1.epoch = pre_reset_epoch;
        stale_pre_reset_tick1.clocks[0] = {.tick = 1u, .microstep = 1u, .time = 0.002};
        driver->frame = CaptureContactStateFrame(stale_pre_reset_tick1);
        ASSERT_TRUE(server.StepOnce());
        ASSERT_EQ(frames.size(), 5u);
        EXPECT_EQ(frames[4]->epoch, post_reset_epoch);
        EXPECT_EQ(frames[4]->tick, 1u);
        EXPECT_FALSE(frames[4]->has_full_physics_state);
        EXPECT_FALSE(frames[4]->has_contact_state);
        EXPECT_TRUE(frames[4]->state.contacts.empty());

        // Reset again and stamp fresh post-reset tick=1 with notified epoch -> accepted.
        ASSERT_TRUE(server.Reset());
        const std::uint64_t post_reset_epoch2 = server.GetSessionClockEpoch();
        EXPECT_EQ(driver->notified_clock_epoch, post_reset_epoch2);
        SimulationSnapshot fresh_post_reset_tick1 = private_epoch_snap;
        fresh_post_reset_tick1.epoch = driver->notified_clock_epoch;
        fresh_post_reset_tick1.clocks[0] = {.tick = 1u, .microstep = 1u, .time = 0.002};
        driver->frame = CaptureContactStateFrame(fresh_post_reset_tick1);
        ASSERT_TRUE(server.StepOnce());
        ASSERT_EQ(frames.size(), 6u);
        EXPECT_EQ(frames[5]->epoch, post_reset_epoch2);
        EXPECT_EQ(frames[5]->tick, 1u);
        EXPECT_FALSE(frames[5]->has_full_physics_state);
        EXPECT_TRUE(frames[5]->has_contact_state);
        ASSERT_EQ(frames[5]->state.contacts.size(), 1u);

        server.ClearWorld();
    }

    // 3. P2-1: Stateful mutable lambda preserves internal state across sync substeps,
    //    async completions, and self-clearing without UAF.
    {
        auto* robot = CreateRobotScene();
        SimulationServer server(PhysicsBackendType::Null, false);
        server.SetFixedTimeStep(0.002);
        server.SetMaxSubSteps(8);
        ASSERT_TRUE(server.BuildWorldFromScene(robot));
        server.SetPaused(false);

        std::vector<int> observed_counts;
        server.SetFixedStepCompletedCallback(
                [n = 0, &server, &observed_counts](const std::shared_ptr<const SimulationStateFrame>&) mutable {
                    observed_counts.push_back(++n);
                    if (n == 2) {
                        server.SetPaused(true);
                    }
                },
                true);

        EXPECT_EQ(server.Step(0.010), 2);
        EXPECT_TRUE(server.IsPaused());
        EXPECT_EQ(server.GetFrameCount(), 2u);
        EXPECT_NEAR(server.GetAccumulator(), 0.0, 1e-12);
        EXPECT_EQ(observed_counts, (std::vector<int>{1, 2}));

        // Self-clearing stateful callback on 2nd call survives safely and stops firing.
        server.SetPaused(false);
        std::vector<int> self_clear_counts;
        SimulationServer::FixedStepCompletedCallbackId self_id = 0;
        self_id = server.SetFixedStepCompletedCallback(
                [n = 0, &server, &self_id, &self_clear_counts](
                        const std::shared_ptr<const SimulationStateFrame>&) mutable {
                    self_clear_counts.push_back(++n);
                    if (n == 2) {
                        EXPECT_TRUE(server.ClearFixedStepCompletedCallback(self_id));
                    }
                },
                true);
        EXPECT_EQ(server.Step(0.008), 4);
        EXPECT_EQ(self_clear_counts, (std::vector<int>{1, 2}));

        server.ClearWorld();

        // Async worker path also preserves mutable lambda state across completions.
        ASSERT_TRUE(server.SetAsyncSteppingEnabled(true));
        ASSERT_TRUE(server.BuildWorldFromScene(robot));
        const auto wait_ready = [&]() {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            while (std::chrono::steady_clock::now() < deadline) {
                server.AdvanceRealtime(0.0);
                if (server.IsWorldReady() && !server.IsAsyncOperationPending()) return true;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return false;
        };
        ASSERT_TRUE(wait_ready());

        std::vector<int> async_counts;
        server.SetFixedStepCompletedCallback(
                [n = 0, &server, &async_counts](const std::shared_ptr<const SimulationStateFrame>&) mutable {
                    async_counts.push_back(++n);
                    if (n == 2) {
                        server.SetPaused(true);
                    }
                },
                true);
        server.SetPaused(false);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (!server.IsPaused() && std::chrono::steady_clock::now() < deadline) {
            server.AdvanceRealtime(0.002);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_TRUE(server.IsPaused());
        EXPECT_EQ(server.GetFrameCount(), 2u);
        EXPECT_EQ(async_counts, (std::vector<int>{1, 2}));
        EXPECT_FALSE(server.IsAsyncOperationPending());

        server.ClearWorld();
        const auto retire_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (server.IsWorkerRetiring() && std::chrono::steady_clock::now() < retire_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        Object::Delete(robot);
    }

    Object::Delete(root);
}

TEST(TestSimulationServer, fixed_step_completed_callback_ownership_query_and_pre_step_pause) {
    using namespace gobot;
    Robot3D* robot = CreateRobotScene();

    SimulationServer server(PhysicsBackendType::Null, false);
    server.SetFixedTimeStep(0.002);
    server.SetMaxSubSteps(8);
    ASSERT_TRUE(server.BuildWorldFromScene(robot));

    EXPECT_FALSE(server.IsFixedStepCompletedCallbackActive(0));
    EXPECT_FALSE(server.IsFixedStepCompletedCallbackActive(1));

    const auto id1 = server.SetFixedStepCompletedCallback(
            [](const std::shared_ptr<const SimulationStateFrame>&) {},
            /*bind_to_current_epoch=*/true);
    ASSERT_NE(id1, 0u);
    EXPECT_TRUE(server.IsFixedStepCompletedCallbackActive(id1));

    // Overwriting with another callback invalidates id1 immediately.
    const auto id2 = server.SetFixedStepCompletedCallback(
            [](const std::shared_ptr<const SimulationStateFrame>&) {},
            /*bind_to_current_epoch=*/true);
    ASSERT_NE(id2, 0u);
    ASSERT_NE(id2, id1);
    EXPECT_FALSE(server.IsFixedStepCompletedCallbackActive(id1));
    EXPECT_TRUE(server.IsFixedStepCompletedCallbackActive(id2));

    // Epoch advance invalidates epoch-bound callback even before Clear.
    ASSERT_TRUE(server.Reset());
    EXPECT_FALSE(server.IsFixedStepCompletedCallbackActive(id2));

    // Unbound callback remains active across Reset until cleared.
    const auto id3 = server.SetFixedStepCompletedCallback(
            [](const std::shared_ptr<const SimulationStateFrame>&) {},
            /*bind_to_current_epoch=*/false);
    EXPECT_TRUE(server.IsFixedStepCompletedCallbackActive(id3));
    ASSERT_TRUE(server.Reset());
    EXPECT_TRUE(server.IsFixedStepCompletedCallbackActive(id3));
    EXPECT_TRUE(server.ClearFixedStepCompletedCallback(id3));
    EXPECT_FALSE(server.IsFixedStepCompletedCallbackActive(id3));

    // Pausing from inside the pre-step callback halts BEFORE advancing that substep.
    server.SetPaused(false);
    int pre_calls = 0;
    const int steps = server.Step(0.016, [&](RealType) {
        ++pre_calls;
        if (pre_calls == 2) {
            server.SetPaused(true);
        }
    });
    EXPECT_EQ(pre_calls, 2);
    EXPECT_EQ(steps, 1);
    EXPECT_EQ(server.GetFrameCount(), 1u);
    EXPECT_TRUE(server.IsPaused());
    EXPECT_FALSE(server.IsFaulted());

    // Explicit CancelCurrentFixedStep() cancels paused StepOnce() cleanly (returns false, 0 steps)
    // and cancels Step() without infinite looping even when not pausing.
    EXPECT_TRUE(server.IsPaused());
    EXPECT_FALSE(server.StepOnce([&](RealType) { server.CancelCurrentFixedStep(); }));
    EXPECT_EQ(server.GetFrameCount(), 1u);
    EXPECT_EQ(server.GetLastStepCount(), 0);
    EXPECT_FALSE(server.IsFaulted());

    // Normal paused StepOnce() without cancellation still advances 1 step and returns true.
    EXPECT_TRUE(server.StepOnce([&](RealType) {}));
    EXPECT_EQ(server.GetFrameCount(), 2u);
    EXPECT_EQ(server.GetLastStepCount(), 1);

    // Calling CancelCurrentFixedStep() without SetPaused(true) in Step() exits cleanly with 0 steps.
    server.SetPaused(false);
    int cancel_calls = 0;
    EXPECT_EQ(server.Step(0.016, [&](RealType) {
        ++cancel_calls;
        server.CancelCurrentFixedStep();
    }), 0);
    EXPECT_EQ(cancel_calls, 1);
    EXPECT_EQ(server.GetFrameCount(), 2u);
    EXPECT_FALSE(server.IsFaulted());

    server.ClearWorld();

    // Async paused RequestStep(): CancelCurrentFixedStep() cancels submission AND discards queued commands.
    server.SetPaused(true);
    ASSERT_TRUE(server.SetAsyncSteppingEnabled(true));
    ASSERT_TRUE(server.BuildWorldFromScene(robot));
    const auto wait_async_idle = [&]() {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (std::chrono::steady_clock::now() < deadline) {
            server.AdvanceRealtime(0.0);
            if (server.IsWorldReady() && !server.IsAsyncOperationPending()) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return false;
    };
    ASSERT_TRUE(wait_async_idle());
    EXPECT_TRUE(server.IsPaused());

    ASSERT_NE(server.GetRuntimeScene(), nullptr);
    EXPECT_FALSE(server.RequestStep([&](RealType) {
        EXPECT_TRUE(server.GetRuntimeScene()->SetJointPositionTarget("robot", "joint", 0.77));
        server.CancelCurrentFixedStep();
    }));
    EXPECT_FALSE(server.IsAsyncOperationPending());
    EXPECT_EQ(server.GetFrameCount(), 0u);
    EXPECT_FALSE(server.IsFaulted());

    // Next normal paused RequestStep() succeeds and must NOT see the discarded 0.77 position target.
    EXPECT_TRUE(server.RequestStep([&](RealType) {}));
    ASSERT_TRUE(wait_async_idle());
    EXPECT_EQ(server.GetFrameCount(), 1u);
    const auto frame_after = server.CaptureStateFrame();
    ASSERT_NE(frame_after, nullptr);
    ASSERT_EQ(frame_after->state.robots.size(), 1u);
    ASSERT_EQ(frame_after->state.robots[0].joints.size(), 1u);
    EXPECT_EQ(frame_after->state.robots[0].joints[0].control_mode, PhysicsJointControlMode::Passive);
    EXPECT_NEAR(frame_after->state.robots[0].joints[0].target_position, 0.25, 1e-6);

    server.ClearWorld();
    const auto retire_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (server.IsWorkerRetiring() && std::chrono::steady_clock::now() < retire_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    Object::Delete(robot);
}

TEST(TestSimulationServer, pre_step_callback_rejects_recursive_stepping_and_preserves_cancellation) {
    using namespace gobot;
    Robot3D* robot = CreateRobotScene();

    // 1. Synchronous paused StepOnce() + realtime Step(): recursive stepping is rejected,
    //    cancellation flag is preserved, 0 physics ticks run, and no fault is latched.
    {
        SimulationServer server(PhysicsBackendType::Null, false);
        server.SetFixedTimeStep(0.002);
        server.SetMaxSubSteps(8);
        ASSERT_TRUE(server.BuildWorldFromScene(robot));
        server.SetPaused(true);

        bool inner_request = true;
        bool inner_step_once = true;
        int inner_step = 99;
        int inner_advance = 99;
        const bool outer_paused = server.StepOnce([&](RealType) {
            server.CancelCurrentFixedStep();
            inner_request = server.RequestStep([](RealType) {});
            inner_step_once = server.StepOnce([](RealType) {});
            inner_step = server.Step(0.016, [](RealType) {});
            inner_advance = server.AdvanceRealtime(0.016, [](RealType) {});
        });
        EXPECT_FALSE(outer_paused);
        EXPECT_FALSE(inner_request);
        EXPECT_FALSE(inner_step_once);
        EXPECT_EQ(inner_step, 0);
        EXPECT_EQ(inner_advance, 0);
        EXPECT_EQ(server.GetFrameCount(), 0u);
        EXPECT_FALSE(server.IsFaulted());
        EXPECT_FALSE(server.GetLastError().empty());

        // Realtime Step() with CancelCurrentFixedStep() + recursive calls also runs 0 ticks.
        server.SetPaused(false);
        inner_request = true;
        inner_step_once = true;
        inner_step = 99;
        inner_advance = 99;
        const int outer_rt = server.Step(0.016, [&](RealType) {
            server.CancelCurrentFixedStep();
            inner_request = server.RequestStep([](RealType) {});
            inner_step_once = server.StepOnce([](RealType) {});
            inner_step = server.Step(0.016, [](RealType) {});
            inner_advance = server.AdvanceRealtime(0.016, [](RealType) {});
        });
        EXPECT_EQ(outer_rt, 0);
        EXPECT_FALSE(inner_request);
        EXPECT_FALSE(inner_step_once);
        EXPECT_EQ(inner_step, 0);
        EXPECT_EQ(inner_advance, 0);
        EXPECT_EQ(server.GetFrameCount(), 0u);
        EXPECT_FALSE(server.IsFaulted());

        // Without CancelCurrentFixedStep(), recursive calls are still rejected while outer tick succeeds.
        server.SetPaused(true);
        inner_request = true;
        EXPECT_TRUE(server.StepOnce([&](RealType) {
            inner_request = server.RequestStep([](RealType) {});
        }));
        EXPECT_FALSE(inner_request);
        EXPECT_EQ(server.GetFrameCount(), 1u);
        EXPECT_FALSE(server.IsFaulted());

        server.ClearWorld();
    }

    // 2. Asynchronous paused RequestStep() + realtime AdvanceRealtime(): recursive stepping and
    //    polling are rejected, cancellation survives, queued commands are discarded, 0 ticks run.
    {
        SimulationServer server(PhysicsBackendType::Null, false);
        server.SetFixedTimeStep(0.002);
        server.SetMaxSubSteps(8);
        server.SetPaused(true);
        ASSERT_TRUE(server.SetAsyncSteppingEnabled(true));
        ASSERT_TRUE(server.BuildWorldFromScene(robot));

        const auto wait_async_idle = [&]() {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            while (std::chrono::steady_clock::now() < deadline) {
                server.AdvanceRealtime(0.0);
                if (server.IsWorldReady() && !server.IsAsyncOperationPending()) {
                    return true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return false;
        };
        ASSERT_TRUE(wait_async_idle());

        bool inner_request = true;
        bool inner_step_once = true;
        int inner_step = 99;
        int inner_advance_zero = 99;
        int inner_advance = 99;
        const bool outer_paused = server.RequestStep([&](RealType) {
            EXPECT_TRUE(server.GetRuntimeScene()->SetJointPositionTarget("robot", "joint", 0.66));
            server.CancelCurrentFixedStep();
            inner_request = server.RequestStep([](RealType) {});
            inner_step_once = server.StepOnce([](RealType) {});
            inner_step = server.Step(0.016, [](RealType) {});
            inner_advance_zero = server.AdvanceRealtime(0.0);
            inner_advance = server.AdvanceRealtime(0.016, [](RealType) {});
        });
        EXPECT_FALSE(outer_paused);
        EXPECT_FALSE(inner_request);
        EXPECT_FALSE(inner_step_once);
        EXPECT_EQ(inner_step, 0);
        EXPECT_EQ(inner_advance_zero, 0);
        EXPECT_EQ(inner_advance, 0);
        EXPECT_FALSE(server.IsAsyncOperationPending());
        EXPECT_EQ(server.GetFrameCount(), 0u);
        EXPECT_FALSE(server.IsFaulted());

        // Async realtime AdvanceRealtime() with CancelCurrentFixedStep() + recursion also submits 0 ticks.
        server.SetPaused(false);
        inner_request = true;
        inner_advance = 99;
        EXPECT_EQ(server.AdvanceRealtime(0.016, [&](RealType) {
            server.CancelCurrentFixedStep();
            inner_request = server.RequestStep([](RealType) {});
            inner_advance = server.AdvanceRealtime(0.016, [](RealType) {});
        }), 0);
        EXPECT_FALSE(inner_request);
        EXPECT_EQ(inner_advance, 0);
        EXPECT_FALSE(server.IsAsyncOperationPending());
        EXPECT_EQ(server.GetFrameCount(), 0u);
        EXPECT_FALSE(server.IsFaulted());

        // Next valid paused RequestStep() advances 1 tick and must not observe discarded 0.66 target.
        server.SetPaused(true);
        EXPECT_TRUE(server.RequestStep([](RealType) {}));
        ASSERT_TRUE(wait_async_idle());
        EXPECT_EQ(server.GetFrameCount(), 1u);
        const auto frame = server.CaptureStateFrame();
        ASSERT_NE(frame, nullptr);
        ASSERT_EQ(frame->state.robots.size(), 1u);
        ASSERT_EQ(frame->state.robots[0].joints.size(), 1u);
        EXPECT_EQ(frame->state.robots[0].joints[0].control_mode, PhysicsJointControlMode::Passive);
        EXPECT_NEAR(frame->state.robots[0].joints[0].target_position, 0.25, 1e-6);

        server.ClearWorld();
        const auto retire_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (server.IsWorkerRetiring() && std::chrono::steady_clock::now() < retire_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    // 3. Asynchronous external driver: recursive RequestStep/AdvanceRealtime/PollExternalWorker rejected.
    {
        SimulationServer server(PhysicsBackendType::Null, false);
        auto* root = Object::New<Node3D>();
        auto driver = MakeRef<TestExternalSimulationDriver>();
        driver->asynchronous = true;
        driver->ready = true;
        ASSERT_NE(server.BeginExternalSession(driver, root, 0.002, 4), 0u);
        server.SetPaused(true);

        bool callback_ran = false;
        bool inner_request = true;
        int inner_advance = 99;
        const bool outer = server.RequestStep([&](RealType) {
            callback_ran = true;
            server.CancelCurrentFixedStep();
            inner_request = server.RequestStep([](RealType) {});
            inner_advance = server.AdvanceRealtime(0.0);
        });
        EXPECT_TRUE(callback_ran);
        EXPECT_FALSE(outer);
        EXPECT_FALSE(inner_request);
        EXPECT_EQ(inner_advance, 0);
        EXPECT_EQ(driver->step_count, 0);
        EXPECT_FALSE(server.IsFaulted());

        server.ClearWorld();
        Object::Delete(root);
    }

    Object::Delete(robot);
}

TEST(TestSimulationServer, external_session_fixed_dt_survives_debug_visualization_and_settings_updates) {
    using namespace gobot;
    constexpr RealType kUnderlyingDt = static_cast<RealType>(0.005); // 200 Hz underlying physics_dt
    constexpr RealType kExternalDt1 = static_cast<RealType>(0.02);   // 50 Hz external policy step_dt
    constexpr RealType kExternalDt2 = static_cast<RealType>(0.01);   // 100 Hz second external session
    constexpr RealType kEps = static_cast<RealType>(1e-6);

    SimulationServer server(PhysicsBackendType::Null, false);
    server.SetFixedTimeStep(kUnderlyingDt);
    server.SetMaxSubSteps(6);
    server.SetSyncSceneOnFixedStep(false);

    auto* root = Object::New<Node>();
    auto driver1 = MakeRef<TestExternalSimulationDriver>();
    const std::uint64_t token1 = server.BeginExternalSession(driver1, root, kExternalDt1, 8);
    ASSERT_NE(token1, 0u);
    EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt1, kEps);
    EXPECT_EQ(server.GetMaxSubSteps(), 8);

    // 1. Toggle Contact points / normals ON and OFF -> stays 50 Hz.
    server.SetDebugVisualizationSettings(true, false, static_cast<RealType>(0.08), static_cast<RealType>(0.8));
    EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt1, kEps);
    EXPECT_TRUE(server.GetPhysicsWorldSettings().debug_draw_contacts);
    EXPECT_FALSE(server.GetPhysicsWorldSettings().debug_draw_contact_forces);
    EXPECT_TRUE(server.GetConfiguredPhysicsSettings().debug_draw_contacts);

    server.SetDebugVisualizationSettings(false, false, static_cast<RealType>(0.08), static_cast<RealType>(0.8));
    EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt1, kEps);
    EXPECT_FALSE(server.GetPhysicsWorldSettings().debug_draw_contacts);

    // 2. Toggle Contact force arrows ON and OFF -> stays 50 Hz.
    server.SetDebugVisualizationSettings(false, true, static_cast<RealType>(0.08), static_cast<RealType>(0.8));
    EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt1, kEps);
    EXPECT_TRUE(server.GetPhysicsWorldSettings().debug_draw_contact_forces);

    server.SetDebugVisualizationSettings(true, true, static_cast<RealType>(0.08), static_cast<RealType>(0.8));
    EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt1, kEps);
    EXPECT_TRUE(server.GetPhysicsWorldSettings().debug_draw_contacts);
    EXPECT_TRUE(server.GetPhysicsWorldSettings().debug_draw_contact_forces);

    // 3. Continuous Force scale and Max force length adjustments -> stays 50 Hz.
    for (int i = 1; i <= 5; ++i) {
        const RealType scale = static_cast<RealType>(0.01 * i);
        const RealType max_len = static_cast<RealType>(0.5 + 0.1 * i);
        server.SetDebugVisualizationSettings(true, true, scale, max_len);
        EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt1, kEps);
        EXPECT_NEAR(server.GetPhysicsWorldSettings().debug_contact_force_scale, scale, kEps);
        EXPECT_NEAR(server.GetPhysicsWorldSettings().debug_contact_force_max_length, max_len, kEps);
    }

    // 4. Gravity, solver, default gains, and SetPhysicsWorldSettings -> external dt stays 50 Hz.
    const Vector3 custom_gravity(0.0, 0.0, -3.71);
    server.SetGravity(custom_gravity);
    EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt1, kEps);
    EXPECT_NEAR(server.GetPhysicsWorldSettings().gravity.z(), static_cast<RealType>(-3.71), kEps);

    MuJoCoSolverSettings solver_settings = server.GetPhysicsWorldSettings().mujoco_solver;
    solver_settings.iterations = 25;
    server.SetMuJoCoSolverSettings(solver_settings);
    EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt1, kEps);
    EXPECT_EQ(server.GetPhysicsWorldSettings().mujoco_solver.iterations, 25);

    JointControllerGains gains = server.GetDefaultJointGains();
    gains.position_stiffness = static_cast<RealType>(42.0);
    server.SetDefaultJointGains(gains);
    EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt1, kEps);

    PhysicsWorldSettings current_settings = server.GetPhysicsWorldSettings();
    current_settings.debug_draw_contacts = false;
    server.SetPhysicsWorldSettings(current_settings);
    EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt1, kEps);
    EXPECT_FALSE(server.GetPhysicsWorldSettings().debug_draw_contacts);

    // 5. Pause, resume, and Reset preserve external dt and reset clocks cleanly.
    server.SetPaused(false);
    EXPECT_EQ(server.Step(static_cast<RealType>(0.05)), 2);
    EXPECT_EQ(driver1->step_count, 2);
    EXPECT_EQ(server.GetFrameCount(), 2u);
    EXPECT_NEAR(server.GetSimulationTime(), static_cast<RealType>(0.04), kEps);
    EXPECT_NEAR(server.GetAccumulator(), static_cast<RealType>(0.01), kEps);

    server.SetPaused(true);
    server.SetDebugVisualizationSettings(true, true, static_cast<RealType>(0.08), static_cast<RealType>(0.8));
    EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt1, kEps);
    EXPECT_EQ(server.Step(static_cast<RealType>(0.04)), 0);
    EXPECT_EQ(driver1->step_count, 2);

    server.SetPaused(false);
    EXPECT_EQ(server.Step(static_cast<RealType>(0.02)), 1);
    EXPECT_EQ(driver1->step_count, 3);
    EXPECT_NEAR(server.GetSimulationTime(), static_cast<RealType>(0.06), kEps);

    ASSERT_TRUE(server.ResetExternalSession(token1));
    EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt1, kEps);
    EXPECT_EQ(server.GetFrameCount(), 0u);
    EXPECT_NEAR(server.GetSimulationTime(), static_cast<RealType>(0.0), kEps);
    EXPECT_NEAR(server.GetAccumulator(), static_cast<RealType>(0.0), kEps);
    server.SetDebugVisualizationSettings(false, true, static_cast<RealType>(0.08), static_cast<RealType>(0.8));
    EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt1, kEps);

    // 6. End external session -> restores original 200 Hz and max_sub_steps = 6.
    ASSERT_TRUE(server.EndExternalSession(token1));
    EXPECT_FALSE(server.HasExternalSession());
    EXPECT_NEAR(server.GetFixedTimeStep(), kUnderlyingDt, kEps);
    EXPECT_EQ(server.GetMaxSubSteps(), 6);

    // 7. Consecutive external sessions with different step sizes (direct replace + explicit end) leave no residue.
    auto driver2 = MakeRef<TestExternalSimulationDriver>();
    const std::uint64_t token2 = server.BeginExternalSession(driver2, root, kExternalDt1, 4);
    ASSERT_NE(token2, 0u);
    server.SetDebugVisualizationSettings(true, true, static_cast<RealType>(0.05), static_cast<RealType>(0.6));
    EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt1, kEps);
    EXPECT_EQ(server.GetMaxSubSteps(), 4);

    auto driver3 = MakeRef<TestExternalSimulationDriver>();
    const std::uint64_t token3 = server.BeginExternalSession(driver3, root, kExternalDt2, 3);
    ASSERT_NE(token3, 0u);
    EXPECT_EQ(driver2->close_count, 1);
    EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt2, kEps);
    EXPECT_EQ(server.GetMaxSubSteps(), 3);
    server.SetDebugVisualizationSettings(false, false, static_cast<RealType>(0.05), static_cast<RealType>(0.6));
    EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt2, kEps);
    EXPECT_EQ(server.GetMaxSubSteps(), 3);

    ASSERT_TRUE(server.EndExternalSession(token3));
    EXPECT_NEAR(server.GetFixedTimeStep(), kUnderlyingDt, kEps);
    EXPECT_EQ(server.GetMaxSubSteps(), 6);

    // 8. Normal non-external simulation preserves standard fixed_time_step ownership and debug toggles.
    auto* normal_root = Object::New<Node3D>();
    ASSERT_TRUE(server.BuildWorldFromScene(normal_root));
    EXPECT_NEAR(server.GetFixedTimeStep(), kUnderlyingDt, kEps);
    server.SetDebugVisualizationSettings(true, true, static_cast<RealType>(0.08), static_cast<RealType>(0.8));
    EXPECT_NEAR(server.GetFixedTimeStep(), kUnderlyingDt, kEps);
    server.SetFixedTimeStep(static_cast<RealType>(0.004));
    EXPECT_NEAR(server.GetFixedTimeStep(), static_cast<RealType>(0.004), kEps);
    server.SetDebugVisualizationSettings(false, false, static_cast<RealType>(0.08), static_cast<RealType>(0.8));
    EXPECT_NEAR(server.GetFixedTimeStep(), static_cast<RealType>(0.004), kEps);

    server.ClearWorld();
    Object::Delete(normal_root);
    Object::Delete(root);
}

TEST(TestSimulationServer, debug_visualization_does_not_alter_external_mock_driver_scheduling) {
    using namespace gobot;
    constexpr RealType kUnderlyingDt = static_cast<RealType>(0.005); // 200 Hz
    constexpr RealType kExternalDt = static_cast<RealType>(0.02);    // 50 Hz
    constexpr int kMaxSubSteps = 4;
    constexpr RealType kEps = static_cast<RealType>(1e-6);

    // Deterministic schedule covering sub-dt, normal 60 Hz frames, multi-step frames, and
    // overload frames exceeding max_sub_steps * kExternalDt (0.08 s).
    const std::vector<RealType> frame_deltas = {
            static_cast<RealType>(0.016),
            static_cast<RealType>(0.016),
            static_cast<RealType>(0.017),
            static_cast<RealType>(0.033),
            static_cast<RealType>(0.005),
            static_cast<RealType>(0.095), // exceeds max_sub_steps * 0.02 -> clamps at 4 & clears accumulator
            static_cast<RealType>(0.025),
            static_cast<RealType>(0.016),
            static_cast<RealType>(0.064),
            static_cast<RealType>(0.110), // second max_sub_steps clamp
            static_cast<RealType>(0.018),
            static_cast<RealType>(0.016),
    };

    struct ScheduleTrace {
        int total_driver_calls{0};
        std::vector<RealType> driver_deltas;
        std::vector<int> steps_per_frame;
        std::vector<std::uint64_t> ticks_per_frame;
        std::vector<RealType> sim_times;
        std::vector<RealType> accumulators;
        RealType final_dt{0};
        int final_max_sub_steps{0};
    };

    auto run_schedule = [&](bool toggle_debug_viz) -> ScheduleTrace {
        SimulationServer server(PhysicsBackendType::Null, false);
        server.SetFixedTimeStep(kUnderlyingDt);
        server.SetMaxSubSteps(6);
        server.SetSyncSceneOnFixedStep(false);

        auto* root = Object::New<Node>();
        auto driver = MakeRef<TestExternalSimulationDriver>();
        const std::uint64_t token = server.BeginExternalSession(driver, root, kExternalDt, kMaxSubSteps);
        EXPECT_NE(token, 0u);
        server.SetPaused(false);

        ScheduleTrace trace;
        for (std::size_t i = 0; i < frame_deltas.size(); ++i) {
            if (toggle_debug_viz) {
                if (i == 0) {
                    server.SetDebugVisualizationSettings(true, false, static_cast<RealType>(0.08), static_cast<RealType>(0.8));
                } else if (i == 2) {
                    server.SetDebugVisualizationSettings(true, true, static_cast<RealType>(0.12), static_cast<RealType>(1.0));
                } else if (i == 5) {
                    server.SetDebugVisualizationSettings(false, true, static_cast<RealType>(0.04), static_cast<RealType>(0.6));
                } else if (i == 8) {
                    server.SetDebugVisualizationSettings(false, false, static_cast<RealType>(0.08), static_cast<RealType>(0.8));
                } else if (i == 10) {
                    server.SetDebugVisualizationSettings(true, true, static_cast<RealType>(0.08), static_cast<RealType>(0.8));
                }
            }
            const int stepped = server.Step(frame_deltas[i]);
            EXPECT_LE(stepped, kMaxSubSteps);
            EXPECT_EQ(server.GetLastStepCount(), stepped);
            EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt, kEps);
            EXPECT_EQ(server.GetMaxSubSteps(), kMaxSubSteps);

            trace.steps_per_frame.push_back(stepped);
            trace.ticks_per_frame.push_back(server.GetFrameCount());
            trace.sim_times.push_back(server.GetSimulationTime());
            trace.accumulators.push_back(server.GetAccumulator());
        }

        trace.total_driver_calls = driver->step_count;
        trace.driver_deltas = driver->step_deltas;
        trace.final_dt = server.GetFixedTimeStep();
        trace.final_max_sub_steps = server.GetMaxSubSteps();

        EXPECT_TRUE(server.EndExternalSession(token));
        EXPECT_NEAR(server.GetFixedTimeStep(), kUnderlyingDt, kEps);
        EXPECT_EQ(server.GetMaxSubSteps(), 6);
        Object::Delete(root);
        return trace;
    };

    const ScheduleTrace baseline = run_schedule(false);
    const ScheduleTrace with_debug_viz = run_schedule(true);

    // Exact scheduling invariance: debug visualization must never alter driver calls, ticks,
    // simulation time, accumulator remainder, or max_sub_steps clamping.
    ASSERT_GT(baseline.total_driver_calls, 0);
    EXPECT_EQ(with_debug_viz.total_driver_calls, baseline.total_driver_calls);
    EXPECT_EQ(with_debug_viz.steps_per_frame, baseline.steps_per_frame);
    EXPECT_EQ(with_debug_viz.ticks_per_frame, baseline.ticks_per_frame);
    ASSERT_EQ(with_debug_viz.driver_deltas.size(), baseline.driver_deltas.size());
    for (std::size_t i = 0; i < baseline.driver_deltas.size(); ++i) {
        EXPECT_NEAR(with_debug_viz.driver_deltas[i], kExternalDt, kEps);
        EXPECT_NEAR(with_debug_viz.driver_deltas[i], baseline.driver_deltas[i], kEps);
    }
    ASSERT_EQ(with_debug_viz.sim_times.size(), baseline.sim_times.size());
    for (std::size_t i = 0; i < baseline.sim_times.size(); ++i) {
        EXPECT_NEAR(with_debug_viz.sim_times[i], baseline.sim_times[i], kEps);
        EXPECT_NEAR(with_debug_viz.accumulators[i], baseline.accumulators[i], kEps);
    }
    // Verify the overload frame (index 5, delta=0.095 > 4*0.02) actually exercised max_sub_steps clamp.
    EXPECT_EQ(baseline.steps_per_frame[5], kMaxSubSteps);
    EXPECT_NEAR(baseline.accumulators[5], static_cast<RealType>(0.0), kEps);
    EXPECT_EQ(with_debug_viz.steps_per_frame[5], kMaxSubSteps);
    EXPECT_NEAR(with_debug_viz.accumulators[5], static_cast<RealType>(0.0), kEps);
}

TEST(TestSimulationServer, async_external_session_fixed_dt_survives_debug_visualization) {
    using namespace gobot;
    constexpr RealType kUnderlyingDt = static_cast<RealType>(0.005);
    constexpr RealType kExternalDt = static_cast<RealType>(0.02);
    constexpr RealType kEps = static_cast<RealType>(1e-6);

    SimulationServer server(PhysicsBackendType::Null, false);
    server.SetFixedTimeStep(kUnderlyingDt);
    server.SetMaxSubSteps(6);

    auto* root = Object::New<Node>();
    auto driver = MakeRef<TestExternalSimulationDriver>();
    driver->asynchronous = true;
    driver->ready = true;
    const std::uint64_t token = server.BeginExternalSession(driver, root, kExternalDt, 4);
    ASSERT_NE(token, 0u);
    server.SetPaused(false);

    // Mark async session ready via install completion.
    driver->completion = ExternalSimulationCompletion{.step = {.completed = true}};
    server.SetDebugVisualizationSettings(true, true, static_cast<RealType>(0.08), static_cast<RealType>(0.8));
    EXPECT_NEAR(server.GetFixedTimeStep(), kExternalDt, kEps);

    // 0.015 s is below kExternalDt (0.02 s) but above kUnderlyingDt (0.005 s): must NOT dispatch a step!
    EXPECT_EQ(server.AdvanceRealtime(static_cast<RealType>(0.015)), 0);
    EXPECT_EQ(driver->step_count, 0);
    EXPECT_NEAR(server.GetAccumulator(), static_cast<RealType>(0.015), kEps);

    // Adding 0.006 s crosses 0.02 s -> dispatches exactly 1 step with dt == 0.02 s.
    EXPECT_EQ(server.AdvanceRealtime(static_cast<RealType>(0.006)), 0);
    EXPECT_EQ(driver->step_count, 1);
    ASSERT_EQ(driver->step_deltas.size(), 1u);
    EXPECT_NEAR(driver->step_deltas[0], kExternalDt, kEps);
    EXPECT_NEAR(server.GetAccumulator(), static_cast<RealType>(0.001), kEps);

    ASSERT_TRUE(server.EndExternalSession(token));
    EXPECT_NEAR(server.GetFixedTimeStep(), kUnderlyingDt, kEps);
    EXPECT_EQ(server.GetMaxSubSteps(), 6);
    Object::Delete(root);
}

TEST(TestSimulationServer, external_simulation_driver_episode_id_increments_on_sync_and_async_reset) {
    using namespace gobot;

    // 1. Synchronous ExternalSimulationDriver: episode increments on every successful Reset(),
    //    never increments on failed Reset() or failed SyncScene().
    {
        SimulationServer sim(PhysicsBackendType::Null, false);
        auto* root = Object::New<Node>();
        auto driver = MakeRef<TestExternalSimulationDriver>();
        ASSERT_NE(sim.BeginExternalSession(driver, root, static_cast<RealType>(0.002), 1), 0u);
        EXPECT_EQ(sim.GetEpisodeId(0), 0u);

        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
        EXPECT_EQ(sim.GetEpisodeId(0), 0u);

        ASSERT_TRUE(sim.Reset()) << sim.GetLastError();
        EXPECT_EQ(driver->reset_count, 1);
        EXPECT_EQ(sim.GetEpisodeId(0), 1u);

        ASSERT_TRUE(sim.Reset()) << sim.GetLastError();
        EXPECT_EQ(driver->reset_count, 2);
        EXPECT_EQ(sim.GetEpisodeId(0), 2u);

        // Failed driver->Reset() must NOT increment episode_id.
        driver->reset_result = false;
        driver->last_error = "injected sync reset failure";
        EXPECT_FALSE(sim.Reset());
        EXPECT_EQ(driver->reset_count, 3);
        EXPECT_EQ(sim.GetEpisodeId(0), 2u);

        // Failed driver->SyncScene() during Reset() must NOT increment episode_id.
        driver->reset_result = true;
        driver->sync_result = false;
        driver->last_error = "injected sync scene failure";
        EXPECT_FALSE(sim.Reset());
        EXPECT_EQ(driver->reset_count, 4);
        EXPECT_EQ(sim.GetEpisodeId(0), 2u);

        // Subsequent successful Reset() increments 2 -> 3 and propagates episode_id == 3 on stepped frame.
        driver->sync_result = true;
        driver->last_error.clear();
        ASSERT_TRUE(sim.Reset()) << sim.GetLastError();
        EXPECT_EQ(sim.GetEpisodeId(0), 3u);

        std::uint64_t observed_episode = 0;
        bool callback_fired = false;
        const auto cb_id = sim.SetFixedStepCompletedCallback(
                [&](const std::shared_ptr<const SimulationStateFrame>& frame) {
                    callback_fired = true;
                    observed_episode = frame ? frame->episode_id : 999u;
                });
        ASSERT_NE(cb_id, 0u);
        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
        EXPECT_TRUE(callback_fired);
        EXPECT_EQ(observed_episode, 3u);

        sim.ClearWorld();
        Object::Delete(root);
    }

    // 2. Asynchronous ExternalSimulationDriver: initial build completion keeps episode == 0,
    //    successful async Reset() + completion increments episode, and failed Reset() / failed
    //    completion / failed SyncScene() NEVER increment episode.
    {
        SimulationServer sim(PhysicsBackendType::Null, false);
        auto* root = Object::New<Node>();
        auto driver = MakeRef<TestExternalSimulationDriver>();
        driver->asynchronous = true;
        ASSERT_NE(sim.BeginExternalSession(driver, root, static_cast<RealType>(0.002), 1), 0u);
        EXPECT_EQ(sim.GetEpisodeId(0), 0u);

        // Initial install completion is NOT a reset -> episode remains 0.
        driver->completion = ExternalSimulationCompletion{.step = {.completed = true}};
        EXPECT_EQ(sim.AdvanceRealtime(0), 0);
        EXPECT_EQ(sim.GetEpisodeId(0), 0u);

        // Normal async step keeps episode == 0.
        ASSERT_TRUE(sim.RequestStep()) << sim.GetLastError();
        driver->completion = ExternalSimulationCompletion{
                .step = {.completed = true, .advanced_time = static_cast<RealType>(0.002)},
                .tick = 1,
                .simulation_time = static_cast<RealType>(0.002),
                .physics_step = true};
        EXPECT_EQ(sim.AdvanceRealtime(0), 1);
        EXPECT_EQ(sim.GetEpisodeId(0), 0u);

        // Async Reset #1: pending before completion, increments 0 -> 1 upon successful completion.
        ASSERT_TRUE(sim.Reset()) << sim.GetLastError();
        EXPECT_EQ(sim.GetEpisodeId(0), 0u);
        driver->completion = ExternalSimulationCompletion{.step = {.completed = true}};
        EXPECT_EQ(sim.AdvanceRealtime(0), 0);
        EXPECT_EQ(sim.GetEpisodeId(0), 1u);

        // Async Reset #2: increments 1 -> 2 upon completion.
        ASSERT_TRUE(sim.Reset()) << sim.GetLastError();
        driver->completion = ExternalSimulationCompletion{.step = {.completed = true}};
        EXPECT_EQ(sim.AdvanceRealtime(0), 0);
        EXPECT_EQ(sim.GetEpisodeId(0), 2u);

        // Immediate driver->Reset() failure must NOT increment episode_id.
        driver->reset_result = false;
        driver->last_error = "injected async reset reject";
        EXPECT_FALSE(sim.Reset());
        EXPECT_EQ(sim.GetEpisodeId(0), 2u);

        // Worker-side async reset completion failure must NOT increment episode_id.
        driver->reset_result = true;
        driver->last_error.clear();
        ASSERT_TRUE(sim.Reset()) << sim.GetLastError();
        driver->completion = ExternalSimulationCompletion{
                .step = {.completed = false, .state_valid = false, .error = "injected async reset crash"}};
        EXPECT_EQ(sim.AdvanceRealtime(0), 0);
        EXPECT_TRUE(sim.IsFaulted());
        EXPECT_EQ(sim.GetEpisodeId(0), 2u);

        // Async reset completion whose SyncScene() fails must NOT increment episode_id.
        ASSERT_TRUE(sim.Reset()) << sim.GetLastError();
        driver->sync_result = false;
        driver->last_error = "injected async sync failure";
        driver->completion = ExternalSimulationCompletion{.step = {.completed = true}};
        EXPECT_EQ(sim.AdvanceRealtime(0), 0);
        EXPECT_TRUE(sim.IsFaulted());
        EXPECT_EQ(sim.GetEpisodeId(0), 2u);

        // Recovery async Reset() succeeds -> episode increments 2 -> 3 and propagates on next step.
        driver->sync_result = true;
        driver->last_error.clear();
        ASSERT_TRUE(sim.Reset()) << sim.GetLastError();
        driver->completion = ExternalSimulationCompletion{.step = {.completed = true}};
        EXPECT_EQ(sim.AdvanceRealtime(0), 0);
        EXPECT_FALSE(sim.IsFaulted());
        EXPECT_EQ(sim.GetEpisodeId(0), 3u);

        std::uint64_t observed_episode = 0;
        bool callback_fired = false;
        ASSERT_NE(sim.SetFixedStepCompletedCallback(
                          [&](const std::shared_ptr<const SimulationStateFrame>& frame) {
                              callback_fired = true;
                              observed_episode = frame ? frame->episode_id : 999u;
                          }),
                  0u);
        ASSERT_TRUE(sim.RequestStep()) << sim.GetLastError();
        driver->completion = ExternalSimulationCompletion{
                .step = {.completed = true, .advanced_time = static_cast<RealType>(0.002)},
                .tick = 1,
                .simulation_time = static_cast<RealType>(0.002),
                .physics_step = true};
        EXPECT_EQ(sim.AdvanceRealtime(0), 1);
        EXPECT_TRUE(callback_fired);
        EXPECT_EQ(observed_episode, 3u);

        sim.ClearWorld();
        Object::Delete(root);
    }
}

TEST(TestSimulationServer, external_contact_and_state_frame_propagates_non_unit_microstep_clocks) {
    using namespace gobot;

    // 1. Direct CaptureContactStateFrame clock propagation: non-1:1 microstep & legacy fallback.
    {
        SimulationSnapshot snap;
        snap.epoch = 7u;
        snap.clocks.push_back({.episode = 2u, .tick = 3u, .microstep = 12u, .time = 0.006});
        auto frame = CaptureContactStateFrame(snap);
        ASSERT_TRUE(frame);
        EXPECT_EQ(frame->epoch, 7u);
        EXPECT_EQ(frame->episode_id, 2u);
        EXPECT_EQ(frame->tick, 3u);
        EXPECT_EQ(frame->control_tick, 3u);
        EXPECT_EQ(frame->physics_tick, 12u);
        EXPECT_EQ(frame->state.physics_tick, 12u);
        EXPECT_DOUBLE_EQ(frame->simulation_time, 0.006);
        EXPECT_DOUBLE_EQ(frame->state.simulation_time_s, 0.006);
        EXPECT_FALSE(frame->has_full_physics_state);
        EXPECT_TRUE(frame->has_contact_state);

        SimulationSnapshot legacy_snap;
        legacy_snap.epoch = 7u;
        legacy_snap.clocks.push_back({.episode = 0u, .tick = 3u, .microstep = 0u, .time = 0.006});
        auto legacy_frame = CaptureContactStateFrame(legacy_snap);
        ASSERT_TRUE(legacy_frame);
        EXPECT_EQ(legacy_frame->tick, 3u);
        EXPECT_EQ(legacy_frame->control_tick, 3u);
        EXPECT_EQ(legacy_frame->physics_tick, 3u);
        EXPECT_EQ(legacy_frame->state.physics_tick, 3u);
    }

    // 2. Synchronous ExternalSimulationDriver with tick:microstep = 1:4 before and after Reset():
    //    both FixedStepCompleted callback and direct CaptureStateFrame() agree on all clocks.
    {
        SimulationServer sim(PhysicsBackendType::Null, false);
        auto* root = Object::New<Node>();
        auto driver = MakeRef<TestExternalSimulationDriver>();
        ASSERT_NE(sim.BeginExternalSession(driver, root, static_cast<RealType>(0.002), 1), 0u);

        for (std::uint64_t ep = 0; ep < 2; ++ep) {
            if (ep > 0) {
                ASSERT_TRUE(sim.Reset()) << sim.GetLastError();
            }
            ASSERT_EQ(sim.GetEpisodeId(0), ep);
            for (std::uint64_t step = 1; step <= 2; ++step) {
                SimulationSnapshot snap;
                snap.epoch = sim.GetSessionClockEpoch();
                snap.clocks.push_back({.episode = ep,
                                       .tick = step,
                                       .microstep = step * 4u,
                                       .time = static_cast<double>(step) * 0.002});
                SimulationContact contact;
                contact.body.robot_name = "bot";
                contact.body.link_name = "foot";
                contact.normal = {0.0, 0.0, 1.0};
                contact.force = {0.0, 0.0, 20.0};
                snap.contacts.push_back(contact);
                driver->frame = CaptureContactStateFrame(snap);

                std::shared_ptr<const SimulationStateFrame> seen;
                ASSERT_NE(sim.SetFixedStepCompletedCallback(
                                  [&](const std::shared_ptr<const SimulationStateFrame>& f) { seen = f; },
                                  true),
                          0u);
                ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
                ASSERT_TRUE(seen);
                EXPECT_FALSE(seen->has_full_physics_state);
                EXPECT_TRUE(seen->has_contact_state);
                EXPECT_EQ(seen->state.contacts.size(), 1u);
                EXPECT_EQ(seen->episode_id, ep);
                EXPECT_EQ(seen->tick, step);
                EXPECT_EQ(seen->control_tick, step);
                EXPECT_EQ(seen->physics_tick, step * 4u);
                EXPECT_EQ(seen->state.physics_tick, step * 4u);
                EXPECT_NEAR(seen->simulation_time, static_cast<RealType>(step) * 0.002, 1.0e-12);

                const auto direct = sim.CaptureStateFrame();
                ASSERT_TRUE(direct);
                EXPECT_EQ(direct->epoch, seen->epoch);
                EXPECT_EQ(direct->episode_id, seen->episode_id);
                EXPECT_EQ(direct->tick, seen->tick);
                EXPECT_EQ(direct->control_tick, seen->control_tick);
                EXPECT_EQ(direct->physics_tick, seen->physics_tick);
                EXPECT_EQ(direct->state.physics_tick, seen->state.physics_tick);
                EXPECT_NEAR(direct->simulation_time, seen->simulation_time, 1.0e-12);
            }
        }

        sim.ClearWorld();
        Object::Delete(root);
    }

    // 3. Asynchronous ExternalSimulationDriver with tick=1, microstep=4 before and after Reset().
    {
        SimulationServer sim(PhysicsBackendType::Null, false);
        auto* root = Object::New<Node>();
        auto driver = MakeRef<TestExternalSimulationDriver>();
        driver->asynchronous = true;
        ASSERT_NE(sim.BeginExternalSession(driver, root, static_cast<RealType>(0.002), 1), 0u);

        driver->completion = ExternalSimulationCompletion{.step = {.completed = true}};
        EXPECT_EQ(sim.AdvanceRealtime(0), 0);
        ASSERT_EQ(sim.GetEpisodeId(0), 0u);

        for (std::uint64_t ep = 0; ep < 2; ++ep) {
            if (ep > 0) {
                ASSERT_TRUE(sim.Reset()) << sim.GetLastError();
                driver->completion = ExternalSimulationCompletion{.step = {.completed = true}};
                EXPECT_EQ(sim.AdvanceRealtime(0), 0);
                ASSERT_EQ(sim.GetEpisodeId(0), ep);
            }

            std::shared_ptr<const SimulationStateFrame> seen;
            ASSERT_NE(sim.SetFixedStepCompletedCallback(
                              [&](const std::shared_ptr<const SimulationStateFrame>& f) { seen = f; },
                              true),
                      0u);
            ASSERT_TRUE(sim.RequestStep()) << sim.GetLastError();

            SimulationSnapshot snap;
            snap.epoch = sim.GetSessionClockEpoch();
            snap.clocks.push_back({.episode = ep, .tick = 1u, .microstep = 4u, .time = 0.002});
            SimulationContact contact;
            contact.body.robot_name = "bot";
            contact.body.link_name = "foot";
            contact.normal = {0.0, 0.0, 1.0};
            contact.force = {0.0, 0.0, 15.0};
            snap.contacts.push_back(contact);
            driver->frame = CaptureContactStateFrame(snap);
            driver->completion = ExternalSimulationCompletion{
                    .step = {.completed = true, .advanced_time = static_cast<RealType>(0.002)},
                    .tick = 1u,
                    .simulation_time = static_cast<RealType>(0.002),
                    .physics_step = true};

            EXPECT_EQ(sim.AdvanceRealtime(0), 1);
            ASSERT_TRUE(seen);
            EXPECT_TRUE(seen->has_contact_state);
            EXPECT_EQ(seen->episode_id, ep);
            EXPECT_EQ(seen->tick, 1u);
            EXPECT_EQ(seen->control_tick, 1u);
            EXPECT_EQ(seen->physics_tick, 4u);
            EXPECT_EQ(seen->state.physics_tick, 4u);

            const auto direct = sim.CaptureStateFrame();
            ASSERT_TRUE(direct);
            EXPECT_EQ(direct->episode_id, seen->episode_id);
            EXPECT_EQ(direct->tick, seen->tick);
            EXPECT_EQ(direct->control_tick, seen->control_tick);
            EXPECT_EQ(direct->physics_tick, seen->physics_tick);
            EXPECT_EQ(direct->state.physics_tick, seen->state.physics_tick);
        }

        sim.ClearWorld();
        Object::Delete(root);
    }

    // 4. Legacy external drivers omitting physics_tick / control_tick / episode_id retain safe
    //    fallback (both fast-path on ep=0 and normalized path on ep=1), and drivers populating
    //    only state.physics_tick preserve that count consistently across callback & CaptureStateFrame().
    {
        SimulationServer sim(PhysicsBackendType::Null, false);
        auto* root = Object::New<Node>();
        auto driver = MakeRef<TestExternalSimulationDriver>();
        ASSERT_NE(sim.BeginExternalSession(driver, root, static_cast<RealType>(0.002), 1), 0u);

        auto make_legacy_frame = [&](std::uint64_t epoch, std::uint64_t tick, std::uint64_t state_ptick) {
            auto f = std::make_shared<SimulationStateFrame>();
            f->epoch = epoch;
            f->tick = tick;
            f->simulation_time = static_cast<RealType>(tick) * 0.002;
            f->step = {.completed = true, .advanced_time = static_cast<RealType>(0.002)};
            f->has_full_physics_state = true;
            f->has_contact_state = false;
            f->state.physics_tick = state_ptick;
            // Deliberately leave episode_id = 0, physics_tick = 0, control_tick = 0.
            return f;
        };

        // ep=0, legacy frame with all new clock fields 0 -> must NOT slip past fast path with 0s.
        driver->frame = make_legacy_frame(sim.GetSessionClockEpoch(), 1u, 0u);
        std::shared_ptr<const SimulationStateFrame> seen;
        ASSERT_NE(sim.SetFixedStepCompletedCallback(
                          [&](const std::shared_ptr<const SimulationStateFrame>& f) { seen = f; },
                          false),
                  0u);
        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
        ASSERT_TRUE(seen);
        EXPECT_EQ(seen->episode_id, 0u);
        EXPECT_EQ(seen->tick, 1u);
        EXPECT_EQ(seen->control_tick, 1u);
        EXPECT_EQ(seen->physics_tick, 1u);
        EXPECT_EQ(seen->state.physics_tick, 1u);
        {
            const auto direct = sim.CaptureStateFrame();
            ASSERT_TRUE(direct);
            EXPECT_EQ(direct->episode_id, 0u);
            EXPECT_EQ(direct->control_tick, 1u);
            EXPECT_EQ(direct->physics_tick, 1u);
            EXPECT_EQ(direct->state.physics_tick, 1u);
        }

        // After Reset (ep=1): legacy frame omitting episode_id and populating only state.physics_tick=6.
        ASSERT_TRUE(sim.Reset()) << sim.GetLastError();
        ASSERT_EQ(sim.GetEpisodeId(0), 1u);
        driver->frame = make_legacy_frame(sim.GetSessionClockEpoch(), 1u, 6u);
        seen.reset();
        ASSERT_TRUE(sim.StepOnce()) << sim.GetLastError();
        ASSERT_TRUE(seen);
        EXPECT_EQ(seen->episode_id, 1u);
        EXPECT_EQ(seen->tick, 1u);
        EXPECT_EQ(seen->control_tick, 1u);
        EXPECT_EQ(seen->physics_tick, 6u);
        EXPECT_EQ(seen->state.physics_tick, 6u);
        {
            const auto direct = sim.CaptureStateFrame();
            ASSERT_TRUE(direct);
            EXPECT_EQ(direct->episode_id, 1u);
            EXPECT_EQ(direct->tick, 1u);
            EXPECT_EQ(direct->control_tick, 1u);
            EXPECT_EQ(direct->physics_tick, 6u);
            EXPECT_EQ(direct->state.physics_tick, 6u);
        }

        sim.ClearWorld();
        Object::Delete(root);
    }
}
