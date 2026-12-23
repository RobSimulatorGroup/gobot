// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>
#include <limits>
#include "mujoco_batch.hpp"

using gobot::mujoco_detail::MuJoCoBatch;

namespace {
using Model = std::unique_ptr<mjModel, MuJoCoBatch::ModelDelete>;
using Data = std::unique_ptr<mjData, MuJoCoBatch::DataDelete>;

Model MakeModel() {
    const char* xml = R"(
<mujoco><option timestep="0.002" integrator="implicitfast"/>
  <worldbody><geom type="plane" size="2 2 .1"/>
    <body pos="0 0 .25"><freejoint/><geom type="sphere" size=".1" mass="2"/>
      <site name="imu"/>
      <body pos=".2 0 0"><joint name="hinge" type="hinge" damping=".1"/>
        <geom type="capsule" size=".05 .1" mass=".5"/>
      </body>
    </body>
  </worldbody><actuator><motor joint="hinge"/></actuator>
  <sensor><gyro site="imu"/><accelerometer site="imu"/></sensor>
</mujoco>)";
    char error[1024]{};
    mjSpec* spec = mj_parseXMLString(xml, nullptr, error, sizeof(error));
    if (!spec) throw std::runtime_error(error);
    Model model(mj_compile(spec, nullptr));
    const std::string message = model ? "" : mjs_getError(spec);
    mj_deleteSpec(spec);
    if (!model) throw std::runtime_error(message);
    return model;
}

TEST(MuJoCoBatchTest, ReusedWorkersMatchIndependentMuJoCoWithPerSimulationModels) {
    auto source = MakeModel();
    constexpr int count = 9;
    MuJoCoBatch batch(source.get(), count);
    std::vector<Model> models;
    std::vector<Data> data;
    std::vector<int> ids;
    for (int i = 0; i < count; ++i) {
        models.emplace_back(mj_copyModel(nullptr, source.get()));
        data.emplace_back(mj_makeData(models.back().get()));
        auto lease = batch.Access(i);
        auto* m = batch.Model(i);
        auto* d = batch.Data(i);
        m->body_mass[1] = models[i]->body_mass[1] = 1.0 + i;
        m->body_ipos[3] = models[i]->body_ipos[3] = .002 * i;
        m->geom_friction[3] = models[i]->geom_friction[3] = .1 + .05 * i;
        mj_setConst(models[i].get(), data[i].get());
        mj_resetData(models[i].get(), data[i].get());
        d->qpos[2] = data[i]->qpos[2] = .15 + .01 * i;
        d->qvel[0] = data[i]->qvel[0] = .02 * i;
        d->ctrl[0] = data[i]->ctrl[0] = .2 * i;
        ids.push_back(i);
    }
    batch.SetConst(ids);
    for (int i = 0; i < count; ++i) { auto lease = batch.Access(i); MuJoCoBatch::Forward(batch.Model(i), batch.Data(i)); }
    for (int i = 0; i < count; ++i) mj_forward(models[i].get(), data[i].get());
    for (int iteration = 0; iteration < 60; ++iteration) {
        const int threads = iteration < 20 ? 2 : iteration < 40 ? 4 : 1;
        batch.Advance(count, threads, 1);
        EXPECT_EQ(batch.num_threads(), threads);
        for (int i = 0; i < count; ++i) {
            mj_step(models[i].get(), data[i].get());
            auto lease = batch.Access(i);
            auto* d = batch.Data(i);
            for (int j = 0; j < source->nq; ++j) EXPECT_NEAR(d->qpos[j], data[i]->qpos[j], 1e-12);
            for (int j = 0; j < source->nv; ++j) EXPECT_NEAR(d->qvel[j], data[i]->qvel[j], 1e-12);
            for (int j = 0; j < source->nsensordata; ++j) EXPECT_NEAR(d->sensordata[j], data[i]->sensordata[j], 1e-12);
            for (int j = 0; j < source->nbody * 9; ++j) EXPECT_NEAR(d->xmat[j], data[i]->xmat[j], 1e-12);
            EXPECT_EQ(batch.Contacts(i).size(), data[i]->ncon);
            for (int c = 0; c < data[i]->ncon; ++c) {
                mjtNum force[6]{};
                mj_contactForce(models[i].get(), data[i].get(), c, force);
                for (int j = 0; j < 6; ++j) EXPECT_NEAR(batch.Contacts(i)[c].force[j], force[j], 1e-10);
            }
        }
    }
}

TEST(MuJoCoBatchTest, CheckpointRestoresParametersAndExactReplayAfterWorkerChange) {
    auto model = MakeModel();
    MuJoCoBatch batch(model.get(), 5);
    batch.Advance(5, 2, 20, [&](int i) { batch.Data(i)->ctrl[0] = .3 * i; });
    const auto snapshot = batch.Capture(3);
    batch.Advance(5, 2, 10);
    std::vector<mjtNum> expected;
    {
        auto lease = batch.Access(3);
        expected.assign(batch.Data(3)->qpos, batch.Data(3)->qpos + model->nq);
        batch.Model(3)->body_mass[1] = 20;
    }
    batch.SetConst({3});
    const auto other = batch.Capture(2);
    batch.RestoreSnapshot(3, snapshot);
    EXPECT_EQ(batch.Capture(2), other);
    batch.Advance(5, 1, 10);
    auto lease = batch.Access(3);
    EXPECT_DOUBLE_EQ(batch.Model(3)->body_mass[1], model->body_mass[1]);
    for (int j = 0; j < model->nq; ++j) EXPECT_DOUBLE_EQ(batch.Data(3)->qpos[j], expected[j]);
}

TEST(MuJoCoBatchTest, KinematicReadbackPreservesIntegrationContactsAndFutureTrajectory) {
    auto model = MakeModel();
    MuJoCoBatch batch(model.get(), 2);
    MuJoCoBatch control(model.get(), 2);
    batch.Advance(2, 2, 200);
    control.Advance(2, 2, 200);
    const auto untouched = batch.Capture(1);
    {
        auto lease = batch.Access(0);
        auto* m = batch.Model(0);
        auto* d = batch.Data(0);
        std::vector<mjtNum> before(mj_stateSize(m, mjSTATE_INTEGRATION));
        std::vector<mjtNum> after(before.size());
        mj_getState(m, d, before.data(), mjSTATE_INTEGRATION);
        const std::vector<mjtNum> acceleration(d->qacc, d->qacc + m->nv);
        const auto contacts = batch.Contacts(0);
        MuJoCoBatch::RefreshKinematics(m, d);
        mj_getState(m, d, after.data(), mjSTATE_INTEGRATION);
        EXPECT_EQ(before, after);
        EXPECT_EQ(acceleration, std::vector<mjtNum>(d->qacc, d->qacc + m->nv));
        ASSERT_EQ(contacts.size(), batch.Contacts(0).size());
        for (std::size_t i = 0; i < contacts.size(); ++i) {
            EXPECT_EQ(contacts[i].force, batch.Contacts(0)[i].force);
            EXPECT_EQ(contacts[i].value.dist, batch.Contacts(0)[i].value.dist);
        }
        EXPECT_NEAR(d->xpos[5], d->qpos[2], 1.e-12);
    }
    EXPECT_EQ(untouched, batch.Capture(1));
    batch.Advance(2, 2, 10);
    control.Advance(2, 2, 10);
    for (int i = 0; i < 2; ++i) {
        std::vector<mjtNum> actual;
        {
            auto left = batch.Access(i);
            actual.assign(batch.Data(i)->qpos, batch.Data(i)->qpos + model->nq);
        }
        auto right = control.Access(i);
        for (int j = 0; j < model->nq; ++j)
            EXPECT_DOUBLE_EQ(actual[j], control.Data(i)->qpos[j]);
    }
}

TEST(MuJoCoBatchTest, WorkerErrorsDoNotDeadlockAndOtherWorldsRemainIndependent) {
    auto model = MakeModel();
    MuJoCoBatch batch(model.get(), 7);
    MuJoCoBatch other(model.get(), 2);
    EXPECT_THROW(batch.Advance(7, 3, 1, [&](int i) {
        if (i == 2) throw std::runtime_error("callback failure");
    }), std::runtime_error);
    batch.Run(7, 3, [&](int i) {
        if (i == 4) batch.Data(i)->qvel[0] = std::numeric_limits<double>::quiet_NaN();
    });
    EXPECT_THROW(batch.Advance(7, 3, 1), std::runtime_error);
    for (int i = 0; i < 7; ++i) {
        auto lease = batch.Access(i);
        MuJoCoBatch::Reset(batch.Model(i), batch.Data(i));
    }
    EXPECT_NO_THROW(batch.Advance(7, 2, 1));
    auto access = other.Access(0);
    EXPECT_DOUBLE_EQ(other.Data(0)->time, 0);
    EXPECT_THROW(other.Model(1), std::logic_error);
}

TEST(MuJoCoBatchTest, SleepAndInvalidDimensionsAreRejected) {
    auto model = MakeModel();
    EXPECT_THROW(MuJoCoBatch(model.get(), 0), std::invalid_argument);
    model->opt.enableflags |= mjENBL_SLEEP;
    EXPECT_THROW(MuJoCoBatch(model.get(), 2), std::invalid_argument);
}

TEST(MuJoCoBatchTest, PartialResetPreservesOtherEnvironmentsAndModelOverrides) {
    auto model = MakeModel();
    MuJoCoBatch batch(model.get(), 7);
    batch.Run(7, 2, [&](int i) {
        batch.Model(i)->geom_friction[3] = .2 + .1 * i;
        batch.Data(i)->ctrl[0] = .1 * i;
    });
    batch.Advance(7, 2, 10);
    const auto before = batch.Capture(4);
    {
        auto lease = batch.Access(3);
        MuJoCoBatch::Reset(batch.Model(3), batch.Data(3));
        MuJoCoBatch::Forward(batch.Model(3), batch.Data(3));
        EXPECT_DOUBLE_EQ(batch.Data(3)->time, 0);
        EXPECT_DOUBLE_EQ(batch.Data(3)->ctrl[0], 0);
        EXPECT_DOUBLE_EQ(batch.Model(3)->geom_friction[3], .5);
    }
    EXPECT_EQ(batch.Capture(4), before);
}
TEST(MuJoCoBatchTest, MalformedCheckpointDoesNotChangeState) {
    auto model = MakeModel();
    MuJoCoBatch batch(model.get(), 3);
    batch.Advance(3, 2, 8);
    const auto before = batch.Capture(1);
    auto truncated = before;
    truncated.pop_back();
    EXPECT_THROW(batch.RestoreSnapshot(1, truncated), std::invalid_argument);
    EXPECT_EQ(batch.Capture(1), before);
}

TEST(MuJoCoBatchTest, NativeFailureIsReportedWithoutUnwindingEngineCallbacks) {
    auto model = MakeModel();
    MuJoCoBatch batch(model.get(), 3);
    batch.Run(3, 2, [&](int i) {
        batch.Data(i)->qpos[2] = .05;
        if (i == 1) batch.Model(i)->opt.solver = 999;
    });
    EXPECT_THROW(batch.Advance(3, 2, 1), std::runtime_error);
    // The valid environments complete even when one native worker fails.
    auto lease = batch.Access(0);
    EXPECT_GT(batch.Data(0)->time, 0);
}

TEST(MuJoCoBatchTest, DynamicWeldAndConnectMultiEnvIsolationAndJacobianWrenchCrossCheck) {
    const char* xml = R"(
<mujoco>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <body name="tool" pos="0.3 -0.2 1.2" quat="0.8 0.2 -0.4 0.4">
      <geom type="box" size="0.05 0.05 0.05" mass="1.0"/>
    </body>
    <body name="box_a" pos="0.45 -0.1 1.0" quat="0.5 -0.5 0.5 0.5">
      <freejoint name="box_a_free"/>
      <geom type="box" size="0.1 0.1 0.1" mass="2.0" pos="0.03 -0.02 0.04"/>
    </body>
    <body name="box_b" pos="-0.3 0.2 1.0" quat="0.70710678 0 0.70710678 0">
      <freejoint name="box_b_free"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1.5"/>
    </body>
  </worldbody>
  <equality>
    <weld name="dyn_weld_0" body1="tool" body2="world" active="false"/>
    <connect name="dyn_conn_0" body1="tool" body2="world" anchor="0 0 0" active="false"/>
  </equality>
</mujoco>)";
    char error[1024]{};
    mjSpec* spec = mj_parseXMLString(xml, nullptr, error, sizeof(error));
    ASSERT_NE(spec, nullptr) << error;
    Model source(mj_compile(spec, nullptr));
    mj_deleteSpec(spec);
    ASSERT_NE(source, nullptr);

    const int id_tool = mj_name2id(source.get(), mjOBJ_BODY, "tool");
    const int id_a = mj_name2id(source.get(), mjOBJ_BODY, "box_a");
    const int id_b = mj_name2id(source.get(), mjOBJ_BODY, "box_b");
    const int eq_weld = mj_name2id(source.get(), mjOBJ_EQUALITY, "dyn_weld_0");
    const int eq_conn = mj_name2id(source.get(), mjOBJ_EQUALITY, "dyn_conn_0");
    ASSERT_GE(id_tool, 0);
    ASSERT_GE(id_a, 0);
    ASSERT_GE(id_b, 0);
    ASSERT_GE(eq_weld, 0);
    ASSERT_GE(eq_conn, 0);

    // 1. Direct Jacobian transpose -(efc_J^T * efc_force) cross-check with large orientation
    //    error, non-unit torquescale=2.75, pure external torque, AND explicit quaternion sign flip!
    {
        MuJoCoBatch single(source.get(), 1, {eq_weld, eq_conn});
        Model ref_model(mj_copyModel(nullptr, source.get()));
        Data ref_data(mj_makeData(ref_model.get()));

        const double q_rel_raw[4] = {0.85, 0.30, -0.25, 0.35};
        const double q_norm = std::sqrt(q_rel_raw[0]*q_rel_raw[0] + q_rel_raw[1]*q_rel_raw[1] +
                                        q_rel_raw[2]*q_rel_raw[2] + q_rel_raw[3]*q_rel_raw[3]);
        const double q_rel[4] = {q_rel_raw[0]/q_norm, q_rel_raw[1]/q_norm,
                                 q_rel_raw[2]/q_norm, q_rel_raw[3]/q_norm};
        const auto bind_weld = [&](mjModel* m, mjData* d) {
            m->eq_obj1id[eq_weld] = id_tool;
            m->eq_obj2id[eq_weld] = id_a;
            mjtNum* eqd = m->eq_data + mjNEQDATA * eq_weld;
            eqd[0] = 0.07; eqd[1] = -0.05; eqd[2] = 0.06;  // anchor_b_local
            eqd[3] = 0.04; eqd[4] = -0.03; eqd[5] = 0.05;  // anchor_a_local
            eqd[6] = q_rel[0]; eqd[7] = q_rel[1]; eqd[8] = q_rel[2]; eqd[9] = q_rel[3];
            eqd[10] = 2.75; // non-unit torquescale; eqd[11] preserved untouched
            m->eq_solref[2 * eq_weld + 0] = 0.04;
            m->eq_solref[2 * eq_weld + 1] = 1.0;
            d->eq_active[eq_weld] = 1;
            d->xfrc_applied[6 * id_a + 3] = 1.6;
            d->xfrc_applied[6 * id_a + 4] = -0.9;
            d->xfrc_applied[6 * id_a + 5] = 2.1;
        };
        {
            auto lease = single.Access(0);
            bind_weld(single.Model(0), single.Data(0));
            MuJoCoBatch::Step(single.Model(0), single.Data(0));
        }
        bind_weld(ref_model.get(), ref_data.get());
        mj_step(ref_model.get(), ref_data.get());

        auto verify_against_jacobian = [&](bool flip_quat,
                                           std::array<double, 3>* out_f,
                                           std::array<double, 3>* out_t) {
            {
                auto lease = single.Access(0);
                if (flip_quat) {
                    for (int k = 0; k < 4; ++k) single.Data(0)->qpos[3 + k] *= -1.0;
                }
                MuJoCoBatch::Forward(single.Model(0), single.Data(0));
            }
            if (flip_quat) {
                for (int k = 0; k < 4; ++k) ref_data->qpos[3 + k] *= -1.0;
            }
            mj_forward(ref_model.get(), ref_data.get());

            const auto& w = single.DynamicEqualityWrenches(0)[0];
            ASSERT_TRUE(w.active);
            ASSERT_TRUE(w.valid);
            ASSERT_EQ(w.row_count, 6);

            // Compute generalized constraint force qfrc_eq = efc_J_eq^T * efc_force_eq on box_a freejoint (dofs 0..5)
            std::array<double, 6> qfrc_eq{};
            const bool sparse = mj_isSparse(ref_model.get());
            for (int r = 0; r < ref_data->nefc; ++r) {
                if (ref_data->efc_type[r] != mjCNSTR_EQUALITY || ref_data->efc_id[r] != eq_weld) continue;
                const double f = static_cast<double>(ref_data->efc_force[r]);
                if (sparse) {
                    const int adr = ref_data->efc_J_rowadr[r];
                    const int nnz = ref_data->efc_J_rownnz[r];
                    for (int k = 0; k < nnz; ++k) {
                        const int col = ref_data->efc_J_colind[adr + k];
                        if (col >= 0 && col < 6) {
                            qfrc_eq[static_cast<std::size_t>(col)] +=
                                    static_cast<double>(ref_data->efc_J[adr + k]) * f;
                        }
                    }
                } else {
                    for (int col = 0; col < 6; ++col) {
                        qfrc_eq[static_cast<std::size_t>(col)] +=
                                static_cast<double>(ref_data->efc_J[r * ref_model->nv + col]) * f;
                    }
                }
            }
            const mjtNum* Rb = ref_data->xmat + 9 * id_a;
            const mjtNum* xb = ref_data->xpos + 3 * id_a;
            const double pb[3] = {w.anchor_b_world[0], w.anchor_b_world[1], w.anchor_b_world[2]};
            const double F_on_b[3] = {qfrc_eq[0], qfrc_eq[1], qfrc_eq[2]};
            const double tau_on_b_xb[3] = {
                Rb[0]*qfrc_eq[3] + Rb[1]*qfrc_eq[4] + Rb[2]*qfrc_eq[5],
                Rb[3]*qfrc_eq[3] + Rb[4]*qfrc_eq[4] + Rb[5]*qfrc_eq[5],
                Rb[6]*qfrc_eq[3] + Rb[7]*qfrc_eq[4] + Rb[8]*qfrc_eq[5],
            };
            const double r_b[3] = {pb[0] - xb[0], pb[1] - xb[1], pb[2] - xb[2]};
            const double r_cross_F[3] = {
                r_b[1]*F_on_b[2] - r_b[2]*F_on_b[1],
                r_b[2]*F_on_b[0] - r_b[0]*F_on_b[2],
                r_b[0]*F_on_b[1] - r_b[1]*F_on_b[0],
            };
            const double tau_on_b_pb[3] = {
                tau_on_b_xb[0] - r_cross_F[0],
                tau_on_b_xb[1] - r_cross_F[1],
                tau_on_b_xb[2] - r_cross_F[2],
            };
            for (int axis = 0; axis < 3; ++axis) {
                EXPECT_NEAR(w.force_world[static_cast<std::size_t>(axis)], -F_on_b[axis], 1e-11);
                EXPECT_NEAR(w.torque_world[static_cast<std::size_t>(axis)], -tau_on_b_pb[axis], 1e-11);
            }
            *out_f = w.force_world;
            *out_t = w.torque_world;
        };

        std::array<double, 3> f1{}, t1{}, f2{}, t2{};
        verify_against_jacobian(false, &f1, &t1);
        verify_against_jacobian(true, &f2, &t2);
        for (int axis = 0; axis < 3; ++axis) {
            EXPECT_NEAR(f1[static_cast<std::size_t>(axis)], f2[static_cast<std::size_t>(axis)], 1e-12);
            EXPECT_NEAR(t1[static_cast<std::size_t>(axis)], t2[static_cast<std::size_t>(axis)], 1e-12);
        }
        // Template model must never be mutated.
        EXPECT_EQ(source->eq_obj1id[eq_weld], id_tool);
        EXPECT_EQ(source->eq_obj2id[eq_weld], 0);
    }

    // 2. Multi-env batch isolation (env 0 welds box_a, env 1 welds box_b, env 2 free, env 3 connects box_a)
    //    verified against 4 independent single-env models across worker-count changes & checkpoint restore.
    {
        constexpr int nsim = 4;
        MuJoCoBatch batch(source.get(), nsim, {eq_weld, eq_conn});
        std::vector<Model> refs;
        std::vector<Data> ref_datas;
        for (int i = 0; i < nsim; ++i) {
            refs.emplace_back(mj_copyModel(nullptr, source.get()));
            ref_datas.emplace_back(mj_makeData(refs.back().get()));
        }
        const auto configure_env = [&](int env, mjModel* m, mjData* d) {
            if (env == 0) {
                m->eq_obj1id[eq_weld] = id_tool;
                m->eq_obj2id[eq_weld] = id_a;
                mjtNum* eqd = m->eq_data + mjNEQDATA * eq_weld;
                eqd[0] = 0.0; eqd[1] = 0.0; eqd[2] = 0.0;
                eqd[3] = 0.02; eqd[4] = -0.01; eqd[5] = -0.15;
                eqd[6] = 1.0; eqd[7] = 0.0; eqd[8] = 0.0; eqd[9] = 0.0;
                eqd[10] = 1.5;
                if constexpr (mjNEQDATA > 11) eqd[11] = 0.0;
                d->eq_active[eq_weld] = 1;
            } else if (env == 1) {
                m->eq_obj1id[eq_weld] = id_tool;
                m->eq_obj2id[eq_weld] = id_b;
                mjtNum* eqd = m->eq_data + mjNEQDATA * eq_weld;
                eqd[0] = 0.0; eqd[1] = 0.0; eqd[2] = 0.0;
                eqd[3] = -0.10; eqd[4] = 0.05; eqd[5] = -0.12;
                eqd[6] = 1.0; eqd[7] = 0.0; eqd[8] = 0.0; eqd[9] = 0.0;
                eqd[10] = 0.8;
                if constexpr (mjNEQDATA > 11) eqd[11] = 0.0;
                d->eq_active[eq_weld] = 1;
            } else if (env == 3) {
                m->eq_obj1id[eq_conn] = id_tool;
                m->eq_obj2id[eq_conn] = id_a;
                m->eq_data[mjNEQDATA * eq_conn + 0] = 0.02;
                m->eq_data[mjNEQDATA * eq_conn + 3] = -0.02;
                d->eq_active[eq_conn] = 1;
            }
        };
        for (int i = 0; i < nsim; ++i) {
            auto lease = batch.Access(i);
            configure_env(i, batch.Model(i), batch.Data(i));
            configure_env(i, refs[i].get(), ref_datas[i].get());
        }
        batch.Advance(nsim, 4, 25);
        for (int i = 0; i < nsim; ++i) {
            for (int t = 0; t < 25; ++t) mj_step(refs[i].get(), ref_datas[i].get());
        }
        const auto ckpt_env1 = batch.Capture(1);
        batch.Advance(nsim, 2, 15);
        for (int i = 0; i < nsim; ++i) {
            for (int t = 0; t < 15; ++t) mj_step(refs[i].get(), ref_datas[i].get());
        }
        for (int i = 0; i < nsim; ++i) {
            auto lease = batch.Access(i);
            for (int j = 0; j < source->nq; ++j) {
                EXPECT_NEAR(batch.Data(i)->qpos[j], ref_datas[i]->qpos[j], 1e-12) << "env=" << i;
            }
        }
        EXPECT_TRUE(batch.DynamicEqualityWrenches(0)[0].valid);
        EXPECT_FALSE(batch.DynamicEqualityWrenches(0)[1].active);
        EXPECT_TRUE(batch.DynamicEqualityWrenches(1)[0].valid);
        EXPECT_FALSE(batch.DynamicEqualityWrenches(2)[0].active);
        EXPECT_FALSE(batch.DynamicEqualityWrenches(2)[1].active);
        EXPECT_FALSE(batch.DynamicEqualityWrenches(3)[0].active);
        EXPECT_TRUE(batch.DynamicEqualityWrenches(3)[1].valid);

        // Restore env 1 checkpoint and re-advance 15 ticks on 1 thread -> exact match.
        batch.RestoreSnapshot(1, ckpt_env1);
        batch.Advance(nsim, 1, 15);
        {
            auto lease = batch.Access(1);
            for (int j = 0; j < source->nq; ++j) {
                EXPECT_NEAR(batch.Data(1)->qpos[j], ref_datas[1]->qpos[j], 1e-12);
            }
        }
    }
}
} // namespace
