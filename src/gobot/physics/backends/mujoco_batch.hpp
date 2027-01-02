// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <mujoco/mjbatch.h>
#include <mujoco/mujoco.h>
#include <mujoco/mjxmacro.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace gobot::mujoco_detail {

// Engine-private adapter. MuJoCo owns the pool, workspaces, integration rows and
// expanded parameters. Only the derived fields Gobot reads and variable-length
// contact wrenches are retained between visits to a reused workspace.
class MuJoCoBatch {
public:
    struct ModelDelete { void operator()(mjModel* p) const { mj_deleteModel(p); } };
    struct DataDelete { void operator()(mjData* p) const { mj_deleteData(p); } };
    struct BatchDelete { void operator()(mjBatch* p) const { mjb_deleteBatch(p); } };
    struct Contact { mjContact value{}; std::array<mjtNum, 6> force{}; };
    struct DynamicEqualityWrench {
        bool active{false};
        bool valid{false};
        std::uint8_t invalid_reason{0};
        int row_count{0};
        double measured_time_s{0.0};
        std::array<double, 3> anchor_a_world{0.0, 0.0, 0.0};
        std::array<double, 3> anchor_b_world{0.0, 0.0, 0.0};
        std::array<double, 3> force_world{0.0, 0.0, 0.0};
        std::array<double, 3> torque_world{0.0, 0.0, 0.0};
    };
    struct DynamicsTiming {
        std::uint64_t physics_tick{0};
        double interval_start_time_s{0.0};
        double interval_end_time_s{0.0};
        bool from_step{false};
    };
    using Task = std::function<void(int)>;
    using Predicate = std::function<bool(int)>;

private:
    struct Context {
        MuJoCoBatch* owner;
        int sim;
        mjModel* model;
        mjData* data;
        bool callback;
    };
    inline static thread_local Context* current_ = nullptr;
    struct Output {
        mjtNum* mjData::* member;
        mjtNum* rows;
        std::size_t size;
    };
    struct Parameter {
        mjtNum* mjModel::* member;
        mjtNum* rows;
        std::size_t size;
    };
    struct IntParameter {
        int* mjModel::* member;
        int* rows;
        std::size_t size;
    };
    struct Option {
        std::size_t offset;
        std::size_t bytes;
        std::uint8_t* rows;
    };

public:
    // Individual engine queries use one scratch model/data, with nested visits
    // reusing the current view. Native operations catch errors before returning
    // through this C++ scope; no lease is alive inside the raw C trampoline.
    class Lease {
    public:
        Lease(MuJoCoBatch* batch, int sim) : batch_(batch), previous_(current_) {
            if (!batch_) return;
            batch_->CheckIndex(sim);
            if (current_ && current_->owner == batch_) {
                if (current_->sim != sim) throw std::logic_error("nested MuJoCo visit changed environment");
                return;
            }
            lock_ = std::unique_lock<std::mutex>(batch_->mutex_);
            batch_->LoadScratch(sim);
            context_ = {batch_, sim, batch_->model_.get(), batch_->data_.get(), false};
            current_ = &context_;
            owns_ = true;
        }
        ~Lease() {
            if (owns_) {
                batch_->SaveScratch(context_.sim);
                current_ = previous_;
            }
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
    private:
        MuJoCoBatch* batch_;
        Context* previous_;
        Context context_{};
        bool owns_{false};
        std::unique_lock<std::mutex> lock_;
    };

    explicit MuJoCoBatch(const mjModel* model, int count, std::vector<int> dynamic_equality_ids = {}) {
        if (!model || count <= 0) throw std::invalid_argument("MuJoCo batch size must be positive");
        if (model->opt.enableflags & (mjENBL_SLEEP | mjENBL_IPC))
            throw std::invalid_argument("MuJoCo CPU batches do not support sleep or native IPC");
        if (mj_version() != mjVERSION_HEADER) throw std::runtime_error("MuJoCo header/runtime version mismatch");
        eq_id_to_slot_.assign(static_cast<std::size_t>(std::max<mjtSize>(0, model->neq)), -1);
        dynamic_equality_ids_ = std::move(dynamic_equality_ids);
        for (std::size_t slot = 0; slot < dynamic_equality_ids_.size(); ++slot) {
            const int eq_id = dynamic_equality_ids_[slot];
            if (eq_id < 0 || eq_id >= model->neq)
                throw std::invalid_argument("MuJoCo dynamic equality id out of range");
            if (eq_id_to_slot_[static_cast<std::size_t>(eq_id)] >= 0)
                throw std::invalid_argument("Duplicate MuJoCo dynamic equality id");
            if (model->eq_objtype[eq_id] != mjOBJ_BODY ||
                (model->eq_type[eq_id] != mjEQ_WELD && model->eq_type[eq_id] != mjEQ_CONNECT))
                throw std::invalid_argument("MuJoCo dynamic equality slot must be body-scoped Weld or Connect");
            eq_id_to_slot_[static_cast<std::size_t>(eq_id)] = static_cast<int>(slot);
        }
        model_.reset(mj_copyModel(nullptr, model));
        data_.reset(mj_makeData(model));
        if (!model_ || !data_) throw std::bad_alloc();
        batch_ = MakeBatch(model, count, 1);
        dispatch_ids_.resize(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) dispatch_ids_[static_cast<std::size_t>(i)] = i;
        contacts_.resize(count);
        equality_wrenches_.assign(static_cast<std::size_t>(count),
                                  std::vector<DynamicEqualityWrench>(dynamic_equality_ids_.size()));
        raw_eq_forces_.assign(static_cast<std::size_t>(count),
                              std::vector<std::array<double, 6>>(dynamic_equality_ids_.size()));
        dynamics_timing_.assign(static_cast<std::size_t>(count), DynamicsTiming{});
        errors_.resize(count);
        BindFields();
    }
    MuJoCoBatch(const MuJoCoBatch&) = delete;
    MuJoCoBatch& operator=(const MuJoCoBatch&) = delete;

    int num_sims() const { return mjb_nsim(batch_.get()); }
    int num_threads() const { return mjb_nthread(batch_.get()); }
    Lease Access(int sim) { return Lease(this, sim); }
    mjModel* Model(int sim) const { return Active(sim).model; }
    mjData* Data(int sim) const { return Active(sim).data; }
    const std::vector<Contact>& Contacts(int sim) const { return contacts_.at(sim); }
    const std::vector<DynamicEqualityWrench>& DynamicEqualityWrenches(int sim) const {
        return equality_wrenches_.at(static_cast<std::size_t>(sim));
    }
    const DynamicsTiming& GetDynamicsTiming(int sim) const {
        return dynamics_timing_.at(static_cast<std::size_t>(sim));
    }
    void ClearDynamicEqualityWrench(int sim, std::size_t slot) {
        CheckIndex(sim);
        auto& slots = equality_wrenches_[static_cast<std::size_t>(sim)];
        if (slot < slots.size()) {
            slots[slot] = {};
        }
    }
    void ClearAllDynamicEqualityWrenches(int sim) {
        CheckIndex(sim);
        auto& slots = equality_wrenches_[static_cast<std::size_t>(sim)];
        std::fill(slots.begin(), slots.end(), DynamicEqualityWrench{});
    }

    static void Step(mjModel* m, mjData* d) { CurrentOperation(m, d, Operation::Step); }
    static void Forward(mjModel* m, mjData* d) { CurrentOperation(m, d, Operation::Forward); }
    static void RefreshKinematics(mjModel* m, mjData* d) { CurrentOperation(m, d, Operation::Kinematics); }
    static void Reset(mjModel* m, mjData* d) { CurrentOperation(m, d, Operation::Reset); }

    // These callbacks do engine work only. Physics calls belong in Advance so
    // a MuJoCo longjmp never crosses a std::function or C++ automatic object.
    void Run(int count, int threads, const Task& task) {
        Dispatch(count, threads, 0, task, {}, {}, {}, {});
    }
    void Advance(int count, int threads, std::uint64_t ticks,
                 const Task& before = {}, const Task& after = {}, const Task& finish = {},
                 const Predicate& needs_intermediate_kinematics = {},
                 const Task& after_intermediate_kinematics = {}) {
        Dispatch(count, threads, ticks, before, after, finish,
                 needs_intermediate_kinematics, after_intermediate_kinematics);
    }
    void SetConst(const std::vector<int>& ids) {
        if (ids.empty()) return;
        std::lock_guard lock(mutex_);
        CheckIds(ids);
        // MuJoCo mj_setConst() recomputes eq_data[3..5] (Connect) and auto-relpose eq_data[3..9] (Weld)
        // from qpos0. Preserve runtime-bound dynamic equality parameters across mjb_setConst().
        std::vector<std::vector<mjtNum>> saved_eq_data;
        const Parameter* eq_data_param = nullptr;
        if (!dynamic_equality_ids_.empty()) {
            for (const auto& p : parameters_) {
                if (p.member == &mjModel::eq_data && p.size > 0) {
                    eq_data_param = &p;
                    break;
                }
            }
            if (eq_data_param != nullptr) {
                saved_eq_data.resize(ids.size());
                for (std::size_t idx = 0; idx < ids.size(); ++idx) {
                    const int sim = ids[idx];
                    const mjtNum* row = eq_data_param->rows + sim * eq_data_param->size;
                    saved_eq_data[idx].assign(row, row + eq_data_param->size);
                }
            }
        }
        const int failed = mjb_setConst(batch_.get(), ids.data(), static_cast<int>(ids.size()));
        if (eq_data_param != nullptr) {
            for (std::size_t idx = 0; idx < ids.size(); ++idx) {
                const int sim = ids[idx];
                mjtNum* row = eq_data_param->rows + sim * eq_data_param->size;
                for (const int eq_id : dynamic_equality_ids_) {
                    const std::size_t base = static_cast<std::size_t>(eq_id) * mjNEQDATA;
                    if (base + mjNEQDATA <= eq_data_param->size) {
                        std::memcpy(row + base, saved_eq_data[idx].data() + base, mjNEQDATA * sizeof(mjtNum));
                    }
                }
            }
        }
        CheckNativeErrors(failed, ids);
    }

    std::vector<std::uint8_t> Capture(int sim) {
        CheckIndex(sim);
        if (current_ && current_->owner == this && !current_->callback) SaveScratch(current_->sim);
        std::vector<std::uint8_t> bytes;
        const auto put = [&](const void* p, std::size_t size) {
            const auto* begin = static_cast<const std::uint8_t*>(p);
            if (size) bytes.insert(bytes.end(), begin, begin + size);
        };
        const std::uint32_t header[] = {
            4, mjVERSION_HEADER, static_cast<std::uint32_t>(mjb_nstate(batch_.get())),
            static_cast<std::uint32_t>(dynamic_equality_ids_.size())
        };
        put(header, sizeof(header));
        put(State(sim), StateBytes());
        put(mjb_warning(batch_.get()) + sim * mjNWARNING, sizeof(mjWarningStat) * mjNWARNING);
        for (const auto& p : parameters_) put(p.rows + sim * p.size, p.size * sizeof(mjtNum));
        for (const auto& p : int_parameters_) put(p.rows + sim * p.size, p.size * sizeof(int));
        for (const auto& o : options_) put(o.rows + sim * o.bytes, o.bytes);
        for (const auto& o : outputs_) put(o.rows + sim * o.size, o.size * sizeof(mjtNum));
        const auto& wrenches = equality_wrenches_[static_cast<std::size_t>(sim)];
        put(wrenches.data(), wrenches.size() * sizeof(DynamicEqualityWrench));
        const auto& timing = dynamics_timing_[static_cast<std::size_t>(sim)];
        put(&timing, sizeof(DynamicsTiming));
        const std::uint64_t count = contacts_[sim].size();
        put(&count, sizeof(count));
        put(contacts_[sim].data(), count * sizeof(Contact));
        return bytes;
    }

    void RestoreSnapshot(int sim, std::span<const std::uint8_t> bytes) {
        std::lock_guard lock(mutex_);
        Restore(sim, bytes);
    }

private:
    enum class Operation { Step, Forward, Reset, Kinematics };
    struct Call {
        MuJoCoBatch* owner;
        std::uint64_t ticks;
        const Task* before;
        const Task* after;
        const Task* finish;
        const Predicate* needs_intermediate_kinematics;
        const Task* after_intermediate_kinematics;
        Operation operation;
        bool raw;
    };

    static std::unique_ptr<mjBatch, BatchDelete> MakeBatch(const mjModel* model, int count, int threads) {
        mjBatchConfig config;
        mjb_defaultConfig(&config);
        config.nthread = threads;
        config.persistent = false;
        char error[1024]{};
        std::unique_ptr<mjBatch, BatchDelete> b(mjb_makeBatch(model, count, &config, error, sizeof(error)));
        if (!b) throw std::runtime_error(error);
        return b;
    }
    void BindFields() {
        parameters_.clear(); int_parameters_.clear(); options_.clear(); outputs_.clear();
        const auto parameter = [&](const char* name, mjtNum* mjModel::* member) {
            int size = 0, element = 0;
            auto* rows = static_cast<mjtNum*>(mjb_expand(batch_.get(), name, &size, &element));
            if ((!rows && size) || element != sizeof(mjtNum)) throw std::runtime_error(std::string("invalid MuJoCo parameter: ") + name);
            parameters_.push_back({member, rows, static_cast<std::size_t>(size)});
        };
        const auto int_parameter = [&](const char* name, int* mjModel::* member) {
            int size = 0, element = 0;
            auto* rows = static_cast<int*>(mjb_expand(batch_.get(), name, &size, &element));
            if ((!rows && size) || element != sizeof(int)) throw std::runtime_error(std::string("invalid MuJoCo int parameter: ") + name);
            int_parameters_.push_back({member, rows, static_cast<std::size_t>(size)});
        };
        parameter("body_mass", &mjModel::body_mass);
        parameter("body_ipos", &mjModel::body_ipos);
        parameter("geom_friction", &mjModel::geom_friction);
        parameter("actuator_gainprm", &mjModel::actuator_gainprm);
        parameter("actuator_biasprm", &mjModel::actuator_biasprm);
        if (!dynamic_equality_ids_.empty()) {
            parameter("eq_data", &mjModel::eq_data);
            parameter("eq_solref", &mjModel::eq_solref);
            parameter("eq_solimp", &mjModel::eq_solimp);
            int_parameter("eq_obj1id", &mjModel::eq_obj1id);
            int_parameter("eq_obj2id", &mjModel::eq_obj2id);
        }
#define X(type, name, count) \
        options_.push_back({offsetof(mjOption, name), sizeof(type) * count, \
            static_cast<std::uint8_t*>(mjb_expand(batch_.get(), "opt." #name, nullptr, nullptr))});
#define XVEC X
        MJOPTION_FIELDS
#undef XVEC
#undef X
        for (const auto& o : options_) if (!o.rows) throw std::runtime_error("invalid MuJoCo option field");
        const auto output = [&](const char* name, mjtNum* mjData::* member) {
            int size = 0, element = 0;
            auto* rows = static_cast<mjtNum*>(mjb_output(batch_.get(), name, &size, &element));
            if ((!rows && size) || element != sizeof(mjtNum)) throw std::runtime_error(std::string("invalid MuJoCo output: ") + name);
            outputs_.push_back({member, rows, static_cast<std::size_t>(size)});
        };
        output("xpos", &mjData::xpos); output("xmat", &mjData::xmat); output("xquat", &mjData::xquat);
        output("xipos", &mjData::xipos); output("cvel", &mjData::cvel);
        output("subtree_com", &mjData::subtree_com); output("qacc", &mjData::qacc);
        output("qfrc_actuator", &mjData::qfrc_actuator); output("sensordata", &mjData::sensordata);
        output("geom_xpos", &mjData::geom_xpos); output("geom_xmat", &mjData::geom_xmat);
    }
    void CheckIndex(int sim) const {
        if (sim < 0 || sim >= num_sims()) throw std::out_of_range("MuJoCo environment index");
    }
    void CheckIds(const std::vector<int>& ids) const {
        int last = -1;
        for (int sim : ids) {
            CheckIndex(sim);
            if (sim <= last) throw std::invalid_argument("MuJoCo selection must be sorted and unique");
            last = sim;
        }
    }
    Context& Active(int sim) const {
        if (!current_ || current_->owner != this || current_->sim != sim)
            throw std::logic_error("MuJoCo workspace accessed outside a visit");
        return *current_;
    }
    mjtNum* State(int sim) { return mjb_state(batch_.get()) + sim * static_cast<std::size_t>(mjb_nstate(batch_.get())); }
    std::size_t StateBytes() const { return sizeof(mjtNum) * mjb_nstate(batch_.get()); }
    void LoadOutputs(mjData* d, int sim) const {
        for (const auto& o : outputs_) if (o.size) std::memcpy(d->*o.member, o.rows + sim * o.size, o.size * sizeof(mjtNum));
    }
    void SaveOutputs(const mjData* d, int sim) {
        for (const auto& o : outputs_) if (o.size) std::memcpy(o.rows + sim * o.size, d->*o.member, o.size * sizeof(mjtNum));
    }
    void StoreOptions(const mjModel* m, int sim) {
        for (const auto& o : options_)
            std::memcpy(o.rows + sim * o.bytes, reinterpret_cast<const std::uint8_t*>(&m->opt) + o.offset, o.bytes);
    }
    void LoadScratch(int sim) {
        // Queries need structural metadata plus the explicitly mutable fields,
        // not another copy of all meshes/heightfields for every environment.
        for (const auto& p : parameters_) if (p.size)
            std::memcpy(model_.get()->*p.member, p.rows + sim * p.size, p.size * sizeof(mjtNum));
        for (const auto& p : int_parameters_) if (p.size)
            std::memcpy(model_.get()->*p.member, p.rows + sim * p.size, p.size * sizeof(int));
        for (const auto& o : options_)
            std::memcpy(reinterpret_cast<std::uint8_t*>(&model_->opt) + o.offset, o.rows + sim * o.bytes, o.bytes);
        mjb_getData(batch_.get(), sim, data_.get());
        LoadOutputs(data_.get(), sim);
    }
    void SaveScratch(int sim) {
        mj_getState(model_.get(), data_.get(), State(sim), mjSTATE_INTEGRATION);
        std::memcpy(mjb_warning(batch_.get()) + sim * mjNWARNING, data_->warning, sizeof(data_->warning));
        for (const auto& p : parameters_) if (p.size)
            std::memcpy(p.rows + sim * p.size, model_.get()->*p.member, p.size * sizeof(mjtNum));
        for (const auto& p : int_parameters_) if (p.size)
            std::memcpy(p.rows + sim * p.size, model_.get()->*p.member, p.size * sizeof(int));
        StoreOptions(model_.get(), sim);
        SaveOutputs(data_.get(), sim);
    }
    void ModelView(mjModel* m, int sim) {
        // Shallow header: the native model is never modified. Mutable fields
        // point directly to this environment's officially expanded parameter row.
        for (const auto& p : parameters_) if (p.size) m->*p.member = p.rows + sim * p.size;
        for (const auto& p : int_parameters_) if (p.size) m->*p.member = p.rows + sim * p.size;
    }
    bool Invoke(const Task* task, Context* context) noexcept {
        if (!task || !*task) return true;
        Context* previous = current_;
        current_ = context;
        try { (*task)(context->sim); }
        catch (const std::exception& e) { errors_[context->sim] = e.what(); }
        catch (...) { errors_[context->sim] = "unknown engine callback failure"; }
        current_ = previous;
        return errors_[context->sim].empty();
    }
    bool InvokePredicate(const Predicate* predicate, Context* context, bool* out_result) noexcept {
        *out_result = true;
        if (!predicate || !*predicate) return true;
        Context* previous = current_;
        current_ = context;
        try { *out_result = (*predicate)(context->sim); }
        catch (const std::exception& e) { errors_[context->sim] = e.what(); }
        catch (...) { errors_[context->sim] = "unknown engine callback failure"; }
        current_ = previous;
        return errors_[context->sim].empty();
    }
    void CacheDynamicEqualities(const mjModel* m, const mjData* d, int sim, double measured_time_s) noexcept {
        if (dynamic_equality_ids_.empty()) return;
        auto& wrenches = equality_wrenches_[static_cast<std::size_t>(sim)];
        auto& raw_forces = raw_eq_forces_[static_cast<std::size_t>(sim)];
        const std::size_t slot_count = dynamic_equality_ids_.size();
        for (std::size_t slot = 0; slot < slot_count; ++slot) {
            wrenches[slot] = {};
            wrenches[slot].measured_time_s = measured_time_s;
            raw_forces[slot].fill(0.0);
        }
        const int nefc = d->nefc;
        for (int row = 0; row < nefc; ++row) {
            if (d->efc_type[row] != mjCNSTR_EQUALITY) continue;
            const int eq_id = d->efc_id[row];
            if (eq_id < 0 || eq_id >= static_cast<int>(eq_id_to_slot_.size())) continue;
            const int slot = eq_id_to_slot_[static_cast<std::size_t>(eq_id)];
            if (slot < 0) continue;
            auto& w = wrenches[static_cast<std::size_t>(slot)];
            if (w.row_count < 6) {
                raw_forces[static_cast<std::size_t>(slot)][static_cast<std::size_t>(w.row_count)] =
                        static_cast<double>(d->efc_force[row]);
            }
            ++w.row_count;
        }
        const auto all_finite = [](const mjtNum* ptr, int count) noexcept {
            for (int i = 0; i < count; ++i) {
                if (!std::isfinite(static_cast<double>(ptr[i]))) return false;
            }
            return true;
        };
        const auto mul_mat3_vec3 = [](const mjtNum* mat, const double v[3], double out[3]) noexcept {
            out[0] = static_cast<double>(mat[0]) * v[0] + static_cast<double>(mat[1]) * v[1] + static_cast<double>(mat[2]) * v[2];
            out[1] = static_cast<double>(mat[3]) * v[0] + static_cast<double>(mat[4]) * v[1] + static_cast<double>(mat[5]) * v[2];
            out[2] = static_cast<double>(mat[6]) * v[0] + static_cast<double>(mat[7]) * v[1] + static_cast<double>(mat[8]) * v[2];
        };
        const auto mul_quat = [](const double q1[4], const double q2[4], double out[4]) noexcept {
            out[0] = q1[0] * q2[0] - q1[1] * q2[1] - q1[2] * q2[2] - q1[3] * q2[3];
            out[1] = q1[0] * q2[1] + q1[1] * q2[0] + q1[2] * q2[3] - q1[3] * q2[2];
            out[2] = q1[0] * q2[2] - q1[1] * q2[3] + q1[2] * q2[0] + q1[3] * q2[1];
            out[3] = q1[0] * q2[3] + q1[1] * q2[2] - q1[2] * q2[1] + q1[3] * q2[0];
        };

        for (std::size_t slot = 0; slot < slot_count; ++slot) {
            const int eq_id = dynamic_equality_ids_[slot];
            auto& w = wrenches[slot];
            if (!d->eq_active[eq_id]) {
                w.active = false;
                w.valid = false;
                w.invalid_reason = 0;
                continue;
            }
            w.active = true;
            const int eq_type = m->eq_type[eq_id];
            const int expected_rows = (eq_type == mjEQ_WELD) ? 6 : 3;
            if (w.row_count == 0) {
                w.valid = false;
                w.invalid_reason = 1; // MissingEqualityRows
                continue;
            }
            if (w.row_count != expected_rows) {
                w.valid = false;
                w.invalid_reason = 2; // UnexpectedRowCount
                continue;
            }
            const auto& f = raw_forces[slot];
            bool force_finite = true;
            for (int r = 0; r < expected_rows; ++r) {
                if (!std::isfinite(f[static_cast<std::size_t>(r)])) {
                    force_finite = false;
                    break;
                }
            }
            if (!force_finite) {
                w.valid = false;
                w.invalid_reason = 3; // NonFiniteForce
                continue;
            }
            const int obj1 = m->eq_obj1id[eq_id];
            const int obj2 = m->eq_obj2id[eq_id];
            if (obj1 < 0 || obj1 >= m->nbody || obj2 < 0 || obj2 >= m->nbody || obj1 == obj2) {
                w.valid = false;
                w.invalid_reason = 5; // InvalidBodyId
                continue;
            }
            const mjtNum* xpos1 = d->xpos + 3 * obj1;
            const mjtNum* xmat1 = d->xmat + 9 * obj1;
            const mjtNum* xquat1 = d->xquat + 4 * obj1;
            const mjtNum* xpos2 = d->xpos + 3 * obj2;
            const mjtNum* xmat2 = d->xmat + 9 * obj2;
            const mjtNum* xquat2 = d->xquat + 4 * obj2;
            const mjtNum* eq_data = m->eq_data + mjNEQDATA * eq_id;
            if (!all_finite(xpos1, 3) || !all_finite(xmat1, 9) || !all_finite(xquat1, 4) ||
                !all_finite(xpos2, 3) || !all_finite(xmat2, 9) || !all_finite(xquat2, 4) ||
                !all_finite(eq_data, 11)) {
                w.valid = false;
                w.invalid_reason = 4; // InvalidBodyFrame
                continue;
            }

            // MuJoCo mj_equalityAnchors convention:
            //   mjEQ_WELD:    body1 anchor = eq_data[3..5], body2 anchor = eq_data[0..2]
            //   mjEQ_CONNECT: body1 anchor = eq_data[0..2], body2 anchor = eq_data[3..5]
            const double anchor_a_local[3] = {
                static_cast<double>(eq_type == mjEQ_WELD ? eq_data[3] : eq_data[0]),
                static_cast<double>(eq_type == mjEQ_WELD ? eq_data[4] : eq_data[1]),
                static_cast<double>(eq_type == mjEQ_WELD ? eq_data[5] : eq_data[2]),
            };
            const double anchor_b_local[3] = {
                static_cast<double>(eq_type == mjEQ_WELD ? eq_data[0] : eq_data[3]),
                static_cast<double>(eq_type == mjEQ_WELD ? eq_data[1] : eq_data[4]),
                static_cast<double>(eq_type == mjEQ_WELD ? eq_data[2] : eq_data[5]),
            };
            double ra_anchor[3]{};
            double rb_anchor[3]{};
            mul_mat3_vec3(xmat1, anchor_a_local, ra_anchor);
            mul_mat3_vec3(xmat2, anchor_b_local, rb_anchor);
            for (int axis = 0; axis < 3; ++axis) {
                w.anchor_a_world[static_cast<std::size_t>(axis)] =
                        static_cast<double>(xpos1[axis]) + ra_anchor[axis];
                w.anchor_b_world[static_cast<std::size_t>(axis)] =
                        static_cast<double>(xpos2[axis]) + rb_anchor[axis];
                // Translational Jacobian is J_pos = J_pa - J_pb, so virtual work gives
                // F_on_a (BY body_b ON body_a) = +f_trans at anchor_a_world.
                w.force_world[static_cast<std::size_t>(axis)] = f[static_cast<std::size_t>(axis)];
            }

            if (eq_type == mjEQ_WELD) {
                const double torquescale = static_cast<double>(eq_data[10]);
                if (!std::isfinite(torquescale) || torquescale <= 0.0) {
                    w.valid = false;
                    w.invalid_reason = 4; // InvalidBodyFrame
                    continue;
                }
                const auto normalize_keep_sign = [](const mjtNum* q_in, double q_out[4]) noexcept {
                    const double n2 = static_cast<double>(q_in[0]) * static_cast<double>(q_in[0]) +
                                      static_cast<double>(q_in[1]) * static_cast<double>(q_in[1]) +
                                      static_cast<double>(q_in[2]) * static_cast<double>(q_in[2]) +
                                      static_cast<double>(q_in[3]) * static_cast<double>(q_in[3]);
                    if (!std::isfinite(n2) || n2 <= 1.0e-24) return false;
                    const double inv_n = 1.0 / std::sqrt(n2);
                    for (int k = 0; k < 4; ++k) q_out[k] = static_cast<double>(q_in[k]) * inv_n;
                    return true;
                };
                double qa[4]{}, qb[4]{}, qrel[4]{};
                if (!normalize_keep_sign(xquat1, qa) ||
                    !normalize_keep_sign(xquat2, qb) ||
                    !normalize_keep_sign(eq_data + 6, qrel)) {
                    w.valid = false;
                    w.invalid_reason = 4; // InvalidBodyFrame
                    continue;
                }
                // q_err = conj(q_b) * (q_a * q_rel) = (w_e, v_e)
                // Preserves exact SO(3) double-cover sign invariance with f_rot:
                // tau_b_local = 0.5 * torquescale * (w_e * f_rot + v_e x f_rot)
                // tau_on_a_world = R_b * tau_b_local
                double q_target[4]{};
                mul_quat(qa, qrel, q_target);
                const double qb_conj[4] = {qb[0], -qb[1], -qb[2], -qb[3]};
                double q_err[4]{};
                mul_quat(qb_conj, q_target, q_err);
                const double we = q_err[0];
                const double vx = q_err[1], vy = q_err[2], vz = q_err[3];
                const double frx = f[3], fry = f[4], frz = f[5];
                const double half_s = 0.5 * torquescale;
                const double tau_b_local[3] = {
                    half_s * (we * frx + (vy * frz - vz * fry)),
                    half_s * (we * fry + (vz * frx - vx * frz)),
                    half_s * (we * frz + (vx * fry - vy * frx)),
                };
                double tau_world[3]{};
                mul_mat3_vec3(xmat2, tau_b_local, tau_world);
                for (int axis = 0; axis < 3; ++axis) {
                    w.torque_world[static_cast<std::size_t>(axis)] = tau_world[axis];
                }
            } else {
                w.torque_world = {0.0, 0.0, 0.0};
            }

            bool result_finite = true;
            for (int axis = 0; axis < 3; ++axis) {
                const auto idx = static_cast<std::size_t>(axis);
                if (!std::isfinite(w.anchor_a_world[idx]) ||
                    !std::isfinite(w.anchor_b_world[idx]) ||
                    !std::isfinite(w.force_world[idx]) ||
                    !std::isfinite(w.torque_world[idx])) {
                    result_finite = false;
                    break;
                }
            }
            if (!result_finite) {
                w.valid = false;
                w.invalid_reason = 3; // NonFiniteForce
                continue;
            }
            w.valid = true;
            w.invalid_reason = 0;
        }
    }

    bool Cache(const mjModel* m, mjData* d, int sim, double measured_time_s) noexcept {
        try {
            auto& contacts = contacts_[sim];
            contacts.resize(d->ncon);
            for (int i = 0; i < d->ncon; ++i) {
                contacts[i].value = d->contact[i];
                mj_contactForce(m, d, i, contacts[i].force.data());
            }
            CacheDynamicEqualities(m, d, sim, measured_time_s);
            SaveOutputs(d, sim);
            return true;
        } catch (...) { errors_[sim] = "failed to capture MuJoCo results"; return false; }
    }
    static bool ValidStep(const mjModel* m, const mjData* d, double time, const int* warning) {
        if (!std::isfinite(d->time) || std::abs(d->time - time - m->opt.timestep) > std::max(1e-9, m->opt.timestep * 1e-5)) return false;
        const int kinds[] = {mjWARN_BADQPOS, mjWARN_BADQVEL, mjWARN_BADQACC};
        for (int i = 0; i < 3; ++i) if (d->warning[kinds[i]].number != warning[i]) return false;
        for (int i = 0; i < m->nq; ++i) if (!std::isfinite(d->qpos[i])) return false;
        for (int i = 0; i < m->nv; ++i) if (!std::isfinite(d->qvel[i]) || !std::isfinite(d->qacc[i])) return false;
        return true;
    }
    static void Apply(const mjModel* native, mjData* data, int sim, void* arg) {
        auto* call = static_cast<Call*>(arg);
        auto* self = call->owner;
        mjModel model = *native;
        Context context{self, sim, &model, data, true};
        static_assert(std::is_trivially_destructible_v<decltype(model)>);
        static_assert(std::is_trivially_destructible_v<decltype(context)>);
        self->ModelView(&model, sim);
        self->LoadOutputs(data, sim);
        if (call->raw) {
            if (call->operation == Operation::Kinematics) {
                mj_kinematics(&model, data);
                mj_comPos(&model, data);
                mj_comVel(&model, data);
                data->flg_subtreevel = 0;
                mj_sensorPos(&model, data);
                mj_sensorVel(&model, data);
                // Keep the completed-substep contacts and force workspace.
                self->SaveOutputs(data, sim);
                return;
            }
            double measured_time = data->time;
            if (call->operation == Operation::Step) {
                mj_step(&model, data);
                auto& timing = self->dynamics_timing_[static_cast<std::size_t>(sim)];
                ++timing.physics_tick;
                timing.interval_start_time_s = measured_time;
                timing.interval_end_time_s = static_cast<double>(data->time);
                timing.from_step = true;
            } else {
                mj_forward(&model, data);
                measured_time = data->time;
                auto& timing = self->dynamics_timing_[static_cast<std::size_t>(sim)];
                timing.interval_start_time_s = static_cast<double>(data->time);
                timing.interval_end_time_s = static_cast<double>(data->time);
                timing.from_step = false;
            }
            self->Cache(&model, data, sim, measured_time);
            return;
        }
        const DynamicsTiming saved_timing = self->dynamics_timing_[static_cast<std::size_t>(sim)];
        for (std::uint64_t tick = 0; tick < std::max<std::uint64_t>(1, call->ticks); ++tick) {
            if (!self->Invoke(call->before, &context)) break;
            self->StoreOptions(&model, sim);
            if (model.opt.enableflags & (mjENBL_SLEEP | mjENBL_IPC)) {
                self->errors_[sim] = "MuJoCo CPU batches do not support sleep or native IPC";
                break;
            }
            if (call->ticks) {
                const double time = data->time;
                const int warning[] = {data->warning[mjWARN_BADQPOS].number,
                    data->warning[mjWARN_BADQVEL].number, data->warning[mjWARN_BADQACC].number};
                // No C++ object requiring destruction is live between this call
                // and mjb_apply's own error trap. Engine callbacks have returned.
                mj_step(&model, data);
                if (!ValidStep(&model, data, time, warning)) {
                    self->errors_[sim] = "MuJoCo step reset or produced invalid state; reset is required.";
                    break;
                }
                auto& timing = self->dynamics_timing_[static_cast<std::size_t>(sim)];
                ++timing.physics_tick;
                timing.interval_start_time_s = time;
                timing.interval_end_time_s = static_cast<double>(data->time);
                timing.from_step = true;
                if (!self->Cache(&model, data, sim, time)) break;
            }
            if (!self->Invoke(call->after, &context)) break;
            if (call->ticks > 1 && tick + 1 < call->ticks &&
                call->after_intermediate_kinematics && *call->after_intermediate_kinematics) {
                bool need_kinematics = true;
                if (!self->InvokePredicate(call->needs_intermediate_kinematics, &context, &need_kinematics)) {
                    break;
                }
                if (need_kinematics) {
                    // Refresh position/velocity kinematics and stage-pos/vel sensors outside
                    // C++ callbacks so any MuJoCo longjmp stays safely inside mjb_apply.
                    mj_kinematics(&model, data);
                    mj_comPos(&model, data);
                    mj_comVel(&model, data);
                    data->flg_subtreevel = 0;
                    mj_sensorPos(&model, data);
                    mj_sensorVel(&model, data);
                    if (!self->Invoke(call->after_intermediate_kinematics, &context)) break;
                }
            }
        }
        if (self->errors_[sim].empty()) self->Invoke(call->finish, &context);
        if (!self->errors_[sim].empty()) {
            mj_setState(&model, data, self->State(sim), mjSTATE_INTEGRATION);
            self->dynamics_timing_[static_cast<std::size_t>(sim)] = saved_timing;
        } else {
            self->SaveOutputs(data, sim);
        }
    }
    void CheckNativeErrors(int failed, std::span<const int> ids) const {
        if (!failed) return;
        for (int sim : ids) if (mjb_status(batch_.get())[sim])
            throw std::runtime_error("environment " + std::to_string(sim) + ": " + mjb_error(batch_.get(), sim));
    }
    void CheckCallbackErrors() const {
        for (int sim = 0; sim < num_sims(); ++sim) if (!errors_[sim].empty())
            throw std::runtime_error("environment " + std::to_string(sim) + ": " + errors_[sim]);
    }
    static void CurrentOperation(mjModel* model, mjData* data, Operation operation) {
        if (!current_ || current_->model != model || current_->data != data || current_->callback)
            throw std::logic_error("MuJoCo physics must run outside engine callbacks");
        auto* self = current_->owner;
        const int sim = current_->sim;
        self->SaveScratch(sim);
        self->errors_[sim].clear();
        int failed;
        if (operation == Operation::Reset) {
            failed = mjb_reset(self->batch_.get(), &sim, 1, nullptr, mjSTAGE_NONE);
            self->contacts_[sim].clear();
            self->ClearAllDynamicEqualityWrenches(sim);
            self->dynamics_timing_[static_cast<std::size_t>(sim)] = DynamicsTiming{};
        } else {
            Call call{self, 0, nullptr, nullptr, nullptr, nullptr, nullptr, operation, true};
            failed = mjb_apply(self->batch_.get(), &sim, 1, Apply, &call, 1);
        }
        self->LoadScratch(sim);
        self->CheckNativeErrors(failed, {&sim, 1});
        if (!self->errors_[sim].empty())
            throw std::runtime_error("environment " + std::to_string(sim) + ": " + self->errors_[sim]);
    }
    void Dispatch(int count, int threads, std::uint64_t ticks, const Task& before,
                  const Task& after, const Task& finish,
                  const Predicate& needs_intermediate_kinematics,
                  const Task& after_intermediate_kinematics) {
        std::lock_guard lock(mutex_);
        if (count < 0 || count > num_sims()) throw std::out_of_range("MuJoCo batch count");
        if (!count) return;
        ConfigureWorkers(std::clamp(threads, 1, count));
        for (auto& error : errors_) error.clear();
        Call call{this, ticks, &before, &after, &finish,
                  &needs_intermediate_kinematics, &after_intermediate_kinematics,
                  Operation::Step, false};
        const int failed = mjb_apply(batch_.get(), dispatch_ids_.data(), count, Apply, &call, 1);
        CheckNativeErrors(failed, std::span<const int>(dispatch_ids_.data(), static_cast<std::size_t>(count)));
        CheckCallbackErrors();
    }
    void ConfigureWorkers(int threads) {
        if (threads == num_threads()) return;
        std::vector<std::vector<std::uint8_t>> saved;
        for (int i = 0; i < num_sims(); ++i) saved.push_back(Capture(i));
        // Allocate first; allocation failure leaves the active batch intact.
        auto next = MakeBatch(mjb_model(batch_.get()), num_sims(), threads);
        batch_ = std::move(next);
        BindFields();
        for (int i = 0; i < num_sims(); ++i) Restore(i, saved[i]);
    }
    void Restore(int sim, std::span<const std::uint8_t> bytes) {
        CheckIndex(sim);
        const auto require = [&](std::size_t size) {
            if (bytes.size() < size) throw std::invalid_argument("truncated MuJoCo checkpoint");
        };
        const std::uint32_t header[] = {
            4, mjVERSION_HEADER, static_cast<std::uint32_t>(mjb_nstate(batch_.get())),
            static_cast<std::uint32_t>(dynamic_equality_ids_.size())
        };
        require(sizeof(header));
        if (std::memcmp(bytes.data(), header, sizeof(header))) throw std::invalid_argument("incompatible MuJoCo checkpoint");
        std::size_t fixed = sizeof(header) + StateBytes() + sizeof(mjWarningStat) * mjNWARNING;
        for (const auto& p : parameters_) fixed += p.size * sizeof(mjtNum);
        for (const auto& p : int_parameters_) fixed += p.size * sizeof(int);
        for (const auto& o : options_) fixed += o.bytes;
        for (const auto& o : outputs_) fixed += o.size * sizeof(mjtNum);
        const std::size_t wrench_bytes = dynamic_equality_ids_.size() * sizeof(DynamicEqualityWrench);
        fixed += wrench_bytes + sizeof(DynamicsTiming);
        require(fixed + sizeof(std::uint64_t));
        std::uint64_t count;
        std::memcpy(&count, bytes.data() + fixed, sizeof(count));
        if (count != (bytes.size() - fixed - sizeof(count)) / sizeof(Contact) ||
            (bytes.size() - fixed - sizeof(count)) % sizeof(Contact))
            throw std::invalid_argument("invalid MuJoCo checkpoint contacts");
        std::vector<Contact> contacts(count);
        std::size_t offset = sizeof(header) + StateBytes() + sizeof(mjWarningStat) * mjNWARNING;
        const auto get = [&](void* p, std::size_t size) {
            if (size) std::memcpy(p, bytes.data() + offset, size);
            offset += size;
        };
        const std::size_t params_offset = offset;
        for (const auto& p : parameters_) get(p.rows + sim * p.size, p.size * sizeof(mjtNum));
        for (const auto& p : int_parameters_) get(p.rows + sim * p.size, p.size * sizeof(int));
        for (const auto& o : options_) get(o.rows + sim * o.bytes, o.bytes);
        CheckNativeErrors(mjb_setConst(batch_.get(), &sim, 1), {&sim, 1});
        // Re-apply saved eq_data for dynamic equality slots because MuJoCo mj_setConst()
        // recomputes Connect anchors and auto-relpose Weld fields from qpos0.
        if (!dynamic_equality_ids_.empty()) {
            std::size_t replay = params_offset;
            for (const auto& p : parameters_) {
                if (p.member == &mjModel::eq_data && p.size > 0) {
                    const auto* saved = reinterpret_cast<const mjtNum*>(bytes.data() + replay);
                    mjtNum* row = p.rows + sim * p.size;
                    for (const int eq_id : dynamic_equality_ids_) {
                        const std::size_t base = static_cast<std::size_t>(eq_id) * mjNEQDATA;
                        if (base + mjNEQDATA <= p.size) {
                            std::memcpy(row + base, saved + base, mjNEQDATA * sizeof(mjtNum));
                        }
                    }
                    break;
                }
                replay += p.size * sizeof(mjtNum);
            }
        }
        for (const auto& o : outputs_) get(o.rows + sim * o.size, o.size * sizeof(mjtNum));
        get(equality_wrenches_[static_cast<std::size_t>(sim)].data(), wrench_bytes);
        get(&dynamics_timing_[static_cast<std::size_t>(sim)], sizeof(DynamicsTiming));
        offset += sizeof(count);
        get(contacts.data(), count * sizeof(Contact));
        contacts_[sim] = std::move(contacts);
        std::memcpy(State(sim), bytes.data() + sizeof(header), StateBytes());
        std::memcpy(mjb_warning(batch_.get()) + sim * mjNWARNING,
                    bytes.data() + sizeof(header) + StateBytes(), sizeof(mjWarningStat) * mjNWARNING);
        errors_[sim].clear();
    }

    std::unique_ptr<mjBatch, BatchDelete> batch_;
    std::unique_ptr<mjModel, ModelDelete> model_;
    std::unique_ptr<mjData, DataDelete> data_;
    std::vector<int> dynamic_equality_ids_;
    std::vector<int> eq_id_to_slot_;
    std::vector<int> dispatch_ids_;
    std::vector<Parameter> parameters_;
    std::vector<IntParameter> int_parameters_;
    std::vector<Option> options_;
    std::vector<Output> outputs_;
    std::vector<std::vector<Contact>> contacts_;
    std::vector<std::vector<DynamicEqualityWrench>> equality_wrenches_;
    std::vector<std::vector<std::array<double, 6>>> raw_eq_forces_;
    std::vector<DynamicsTiming> dynamics_timing_;
    std::vector<std::string> errors_;
    std::mutex mutex_;
};
} // namespace gobot::mujoco_detail
