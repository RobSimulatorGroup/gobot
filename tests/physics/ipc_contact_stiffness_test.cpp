// Direct CUDA SDK contract test for contact/adaptive/clamp_explicit_kappa.
// Verifies effective contact stiffness directly through ContactSystemFeature
// contact_energy and contact_gradient across:
//   1. Schema registration and validation (default=1, enum=[0, 1])
//   2. clamp_explicit_kappa=0 explicit default model (proportionality + fixture invariance)
//   3. clamp_explicit_kappa=1 upstream default clamping into the scene corridor
//   4. Unset default_model falling back to corridor lower bound under both flags
//   5. Explicit per-pair override below min_kappa under clamp_explicit_kappa=0 vs 1
//   6. Disabled (enable=false, kappa=0) and explicit enabled zero-kappa pairs
//   7. Adaptive negative kappa (< 0) as default and mixed with explicit pairs
#include <uipc/uipc.h>
#include <uipc/builtin/attribute_name.h>
#include <uipc/constitution/affine_body_constitution.h>
#include <uipc/constitution/stable_neo_hookean.h>
#include <uipc/core/contact_system_feature.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace uipc;
using namespace uipc::core;
using namespace uipc::geometry;
using namespace uipc::constitution;

void Require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void RequireRelNear(Float actual, Float expected, Float rel_tol,
                    const std::string& label) {
    const Float scale = std::max(std::abs(expected), Float{1e-30});
    const Float rel = std::abs(actual - expected) / scale;
    if (!std::isfinite(actual) || !std::isfinite(expected) || rel > rel_tol) {
        throw std::runtime_error(
                label + ": actual=" + std::to_string(actual) +
                " expected=" + std::to_string(expected) +
                " rel_err=" + std::to_string(rel));
    }
}

SimplicialComplex MakeRegularTet(const Vector3& origin, Float edge) {
    std::vector<Vector3> verts = {
            origin,
            origin + Vector3{edge, 0.0, 0.0},
            origin + Vector3{0.0, 0.0, -edge},
            origin + Vector3{0.0, edge, 0.0},
    };
    std::vector<Vector4i> tets = {Vector4i{0, 1, 2, 3}};
    auto sc = tetmesh(verts, tets);
    label_surface(sc);
    label_triangle_orient(sc);
    return sc;
}

SimplicialComplex MakeBoxTetMesh(const Vector3& min_corner,
                                 const Vector3& max_corner) {
    const Float x0 = min_corner.x();
    const Float y0 = min_corner.y();
    const Float z0 = min_corner.z();
    const Float x1 = max_corner.x();
    const Float y1 = max_corner.y();
    const Float z1 = max_corner.z();
    std::vector<Vector3> verts = {
            {x0, y0, z0}, {x1, y0, z0}, {x0, y1, z0}, {x1, y1, z0},
            {x0, y0, z1}, {x1, y0, z1}, {x0, y1, z1}, {x1, y1, z1},
    };
    std::vector<Vector4i> tets = {
            {0, 1, 3, 7}, {0, 3, 2, 7}, {0, 2, 6, 7},
            {0, 6, 4, 7}, {0, 4, 5, 7}, {0, 5, 1, 7},
    };
    auto sc = tetmesh(verts, tets);
    label_surface(sc);
    label_triangle_orient(sc);
    return sc;
}

struct ProbeMeasurement {
    std::size_t active_pairs = 0;
    std::size_t gradient_entries = 0;
    Float total_energy = 0.0;
    Float total_gradient_y = 0.0;
    std::vector<Float> per_pair_energies;
};

struct ProbeSpec {
    int clamp_explicit_kappa = 1;
    bool include_heavy_fixture = true;
    bool set_default_model = true;
    Float default_kappa = 1.0_GPa;
    bool use_pair_override = false;
    Float pair_kappa = 1.0_GPa;
    bool pair_enabled = true;
    bool add_second_explicit_probe = false;
    Float second_pair_kappa = 2.0e8;
};

ProbeMeasurement MeasurePHContact(const std::filesystem::path& root_workspace,
                                  const std::string& case_name,
                                  const ProbeSpec& spec) {
    const auto workspace = root_workspace / case_name;
    std::filesystem::create_directories(workspace);

    Engine engine{"cuda", workspace.string()};
    World world{engine};

    auto config = Scene::default_config();
    config["dt"] = Float{0.002};
    config["gravity"] = Vector3{0.0, 0.0, 0.0};
    config["contact"]["enable"] = 1;
    config["contact"]["d_hat"] = Float{0.01};
    config["contact"]["friction"]["enable"] = 0;
    config["contact"]["adaptive"]["clamp_explicit_kappa"] =
            spec.clamp_explicit_kappa;
    config["newton"]["min_iter"] = 1;
    config["newton"]["max_iter"] = 4;
    config["newton"]["semi_implicit"]["enable"] = 0;
    config["sanity_check"]["enable"] = 0;

    Scene scene{config};
    auto& table = scene.contact_tabular();
    const auto default_elem = table.default_element();
    if (spec.set_default_model) {
        table.default_model(0.0, spec.default_kappa, true);
    }

    StableNeoHookean snh;
    AffineBodyConstitution abd;

    // Keep one small free, non-contacting FEM tetrahedron so the global
    // linear system always has positive DOF count even when probes are fixed.
    {
        auto free_tet = MakeRegularTet(Vector3{0.0, 5.0, 0.0}, 0.05);
        snh.apply_to(free_tet, ElasticModuli::youngs_poisson(50.0_kPa, 0.4),
                     1000.0);
        default_elem.apply_to(free_tet);
        auto obj = scene.objects().create("free_dof_anchor");
        obj->geometries().create(free_tet);
    }

    if (spec.include_heavy_fixture) {
        // Distant 300 kg, 6 m x 0.1 m x 4 m static ABD slab out of contact.
        // Inflates scene diagonal (> 20 m) and mean_mass so the Stiff-GIPC
        // corridor lower bound jumps well above 1e10 Pa.
        auto slab = MakeBoxTetMesh(Vector3{-3.0, 20.0, -2.0},
                                   Vector3{3.0, 20.1, 2.0});
        abd.apply_to(slab, 1.0_MPa, 125.0);
        auto is_fixed = slab.instances().find<IndexT>(builtin::is_fixed);
        Require(is_fixed != nullptr, "ABD slab missing is_fixed attribute");
        view(*is_fixed)[0] = 1;
        default_elem.apply_to(slab);
        auto obj = scene.objects().create("heavy_static_fixture");
        obj->geometries().create(slab);
    }

    // Ground plane at y = 0 with +Y normal.
    auto ground_elem = default_elem;
    auto probe_elem = default_elem;
    if (spec.use_pair_override) {
        probe_elem = table.create("probe_elem");
        table.insert(probe_elem, ground_elem, 0.0, spec.pair_kappa,
                     spec.pair_enabled);
    }
    {
        auto plane = ground(0.0, Vector3{0.0, 1.0, 0.0});
        ground_elem.apply_to(plane);
        auto obj = scene.objects().create("ground");
        obj->geometries().create(plane);
    }

    // Primary fixed probe tet: 3 bottom vertices at exact y = 0.005 (0.5 * d_hat).
    {
        auto probe = MakeRegularTet(Vector3{0.0, 0.005, 0.0}, 0.05);
        snh.apply_to(probe, ElasticModuli::youngs_poisson(50.0_kPa, 0.4),
                     1000.0);
        auto is_fixed = probe.vertices().find<IndexT>(builtin::is_fixed);
        Require(is_fixed != nullptr, "FEM probe missing is_fixed attribute");
        std::ranges::fill(view(*is_fixed), 1);
        probe_elem.apply_to(probe);
        auto obj = scene.objects().create("probe_primary");
        obj->geometries().create(probe);
    }

    if (spec.add_second_explicit_probe) {
        auto explicit_elem = table.create("explicit_elem");
        table.insert(explicit_elem, ground_elem, 0.0, spec.second_pair_kappa,
                     true);
        auto probe2 = MakeRegularTet(Vector3{1.0, 0.005, 0.0}, 0.05);
        snh.apply_to(probe2, ElasticModuli::youngs_poisson(50.0_kPa, 0.4),
                     1000.0);
        auto is_fixed = probe2.vertices().find<IndexT>(builtin::is_fixed);
        Require(is_fixed != nullptr, "FEM probe2 missing is_fixed attribute");
        std::ranges::fill(view(*is_fixed), 1);
        explicit_elem.apply_to(probe2);
        auto obj = scene.objects().create("probe_explicit");
        obj->geometries().create(probe2);
    }

    world.init(scene);
    Require(world.is_valid(), case_name + ": world.init failed");
    world.advance();
    Require(world.is_valid(), case_name + ": world.advance failed");
    world.retrieve();

    auto contact = world.features().find<ContactSystemFeature>();
    Require(contact != nullptr, case_name + ": missing ContactSystemFeature");

    Geometry energy_geo;
    contact->contact_energy("PH+N", energy_geo);
    Geometry grad_geo;
    contact->contact_gradient("PH+N", grad_geo);

    ProbeMeasurement out;
    out.active_pairs = energy_geo.instances().size();
    if (out.active_pairs > 0) {
        auto energy_attr = energy_geo.instances().find<Float>("energy");
        Require(energy_attr != nullptr,
                case_name + ": PH+N energy attribute missing");
        for (Float value : energy_attr->view()) {
            out.per_pair_energies.push_back(value);
            out.total_energy += value;
        }
        std::sort(out.per_pair_energies.begin(), out.per_pair_energies.end());
    }

    out.gradient_entries = grad_geo.instances().size();
    if (out.gradient_entries > 0) {
        auto grad_attr = grad_geo.instances().find<Vector3>("grad");
        Require(grad_attr != nullptr,
                case_name + ": PH+N grad attribute missing");
        for (const Vector3& g : grad_attr->view()) {
            out.total_gradient_y += std::abs(g.y());
        }
    }
    return out;
}

void TestSchemaContract() {
    const auto schema = Scene::config_schema();
    const auto& entries = schema.at("entries");
    Require(entries.contains("contact/adaptive/clamp_explicit_kappa"),
            "schema missing contact/adaptive/clamp_explicit_kappa");
    const auto& entry = entries.at("contact/adaptive/clamp_explicit_kappa");
    Require(entry.at("default").get<IndexT>() == 1,
            "clamp_explicit_kappa default must be 1");
    Require(entry.at("enum") == Json::array({0, 1}),
            "clamp_explicit_kappa enum must be [0, 1]");

    for (IndexT valid : {0, 1}) {
        auto cfg = Scene::default_config();
        cfg["contact"]["adaptive"]["clamp_explicit_kappa"] = valid;
        Scene scene{cfg};
        Require(scene.config()
                        .find<IndexT>("contact/adaptive/clamp_explicit_kappa")
                        ->view()[0] == valid,
                "clamp_explicit_kappa value did not round-trip");
    }
    for (IndexT invalid : {-1, 2}) {
        auto cfg = Scene::default_config();
        cfg["contact"]["adaptive"]["clamp_explicit_kappa"] = invalid;
        bool threw = false;
        try {
            Scene scene{cfg};
        } catch (const std::exception&) {
            threw = true;
        }
        Require(threw, "invalid clamp_explicit_kappa must throw");
    }
}

}  // namespace

int main() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto workspace =
            std::filesystem::temp_directory_path() /
            ("gobot_ipc_contact_stiffness_test_" + std::to_string(stamp));
    try {
        uipc::init(Json{{"module_dir", GOBOT_LIBUIPC_BACKEND_BUILD_DIR}});
        uipc::logger::set_level(spdlog::level::warn);

        TestSchemaContract();

        // 1. clamp_explicit_kappa=0 honors explicit default kappa verbatim,
        //    scales linearly across [2e8, 1e9, 5e9] Pa, and is invariant to a
        //    distant 300 kg / 6 m x 4 m static fixture.
        const auto explicit_1e9_no_fixture = MeasurePHContact(
                workspace, "explicit_1e9_no_fixture",
                ProbeSpec{.clamp_explicit_kappa = 0,
                          .include_heavy_fixture = false,
                          .set_default_model = true,
                          .default_kappa = 1.0e9});
        Require(explicit_1e9_no_fixture.active_pairs == 3,
                "expected 3 active PH+N bottom vertices");
        Require(explicit_1e9_no_fixture.total_energy > 0.0,
                "expected positive PH+N barrier energy");
        Require(explicit_1e9_no_fixture.total_gradient_y > 0.0,
                "expected positive PH+N barrier gradient");

        const auto explicit_1e9_with_fixture = MeasurePHContact(
                workspace, "explicit_1e9_with_fixture",
                ProbeSpec{.clamp_explicit_kappa = 0,
                          .include_heavy_fixture = true,
                          .set_default_model = true,
                          .default_kappa = 1.0e9});
        RequireRelNear(explicit_1e9_with_fixture.total_energy,
                       explicit_1e9_no_fixture.total_energy, 1e-10,
                       "fixture invariance (energy)");
        RequireRelNear(explicit_1e9_with_fixture.total_gradient_y,
                       explicit_1e9_no_fixture.total_gradient_y, 1e-10,
                       "fixture invariance (gradient)");

        const Float energy_per_pa = explicit_1e9_with_fixture.total_energy / 1.0e9;
        const Float grad_per_pa = explicit_1e9_with_fixture.total_gradient_y / 1.0e9;

        const auto explicit_2e8 = MeasurePHContact(
                workspace, "explicit_2e8_with_fixture",
                ProbeSpec{.clamp_explicit_kappa = 0,
                          .include_heavy_fixture = true,
                          .set_default_model = true,
                          .default_kappa = 2.0e8});
        RequireRelNear(explicit_2e8.total_energy / energy_per_pa, 2.0e8, 1e-10,
                       "explicit 2e8 effective kappa (energy)");
        RequireRelNear(explicit_2e8.total_gradient_y / grad_per_pa, 2.0e8, 1e-10,
                       "explicit 2e8 effective kappa (gradient)");

        const auto explicit_5e9 = MeasurePHContact(
                workspace, "explicit_5e9_with_fixture",
                ProbeSpec{.clamp_explicit_kappa = 0,
                          .include_heavy_fixture = true,
                          .set_default_model = true,
                          .default_kappa = 5.0e9});
        RequireRelNear(explicit_5e9.total_energy / energy_per_pa, 5.0e9, 1e-10,
                       "explicit 5e9 effective kappa (energy)");
        RequireRelNear(explicit_5e9.total_gradient_y / grad_per_pa, 5.0e9, 1e-10,
                       "explicit 5e9 effective kappa (gradient)");

        // 2 & 3. Unset default_model uses corridor lower bound under BOTH flags,
        //        and clamp_explicit_kappa=1 (upstream default) clamps 1e9 up to
        //        that exact corridor lower bound (> 1e10 Pa).
        const auto unset_clamp1 = MeasurePHContact(
                workspace, "unset_clamp1",
                ProbeSpec{.clamp_explicit_kappa = 1,
                          .include_heavy_fixture = true,
                          .set_default_model = false});
        const auto unset_clamp0 = MeasurePHContact(
                workspace, "unset_clamp0",
                ProbeSpec{.clamp_explicit_kappa = 0,
                          .include_heavy_fixture = true,
                          .set_default_model = false});
        const Float corridor_kappa = unset_clamp1.total_energy / energy_per_pa;
        Require(corridor_kappa > 1.0e10,
                "expected heavy fixture corridor kappa > 1e10 Pa, got " +
                        std::to_string(corridor_kappa));
        RequireRelNear(unset_clamp0.total_energy / energy_per_pa, corridor_kappa,
                       1e-9, "unset default under clamp_explicit_kappa=0");

        const auto explicit_1e9_clamp1 = MeasurePHContact(
                workspace, "explicit_1e9_clamp1",
                ProbeSpec{.clamp_explicit_kappa = 1,
                          .include_heavy_fixture = true,
                          .set_default_model = true,
                          .default_kappa = 1.0e9});
        RequireRelNear(explicit_1e9_clamp1.total_energy / energy_per_pa,
                       corridor_kappa, 1e-9,
                       "upstream default clamp_explicit_kappa=1 clamps 1e9");

        // 4. Explicit per-pair override below min_kappa (3e7 < 100 MPa << corridor).
        const auto pair_3e7_clamp0 = MeasurePHContact(
                workspace, "pair_3e7_clamp0",
                ProbeSpec{.clamp_explicit_kappa = 0,
                          .include_heavy_fixture = true,
                          .set_default_model = true,
                          .default_kappa = 1.0e9,
                          .use_pair_override = true,
                          .pair_kappa = 3.0e7,
                          .pair_enabled = true});
        RequireRelNear(pair_3e7_clamp0.total_energy / energy_per_pa, 3.0e7,
                       1e-9, "per-pair 3e7 under clamp_explicit_kappa=0");

        const auto pair_3e7_clamp1 = MeasurePHContact(
                workspace, "pair_3e7_clamp1",
                ProbeSpec{.clamp_explicit_kappa = 1,
                          .include_heavy_fixture = true,
                          .set_default_model = true,
                          .default_kappa = 1.0e9,
                          .use_pair_override = true,
                          .pair_kappa = 3.0e7,
                          .pair_enabled = true});
        RequireRelNear(pair_3e7_clamp1.total_energy / energy_per_pa,
                       corridor_kappa, 1e-9,
                       "per-pair 3e7 clamped under clamp_explicit_kappa=1");

        // 5. Disabled pair (enable=false, kappa=0) and explicit zero-kappa pair.
        const auto pair_disabled = MeasurePHContact(
                workspace, "pair_disabled",
                ProbeSpec{.clamp_explicit_kappa = 0,
                          .include_heavy_fixture = true,
                          .set_default_model = true,
                          .default_kappa = 1.0e9,
                          .use_pair_override = true,
                          .pair_kappa = 0.0,
                          .pair_enabled = false});
        Require(pair_disabled.active_pairs == 0,
                "disabled pair must have zero active PH+N contacts");
        Require(pair_disabled.total_energy == 0.0,
                "disabled pair must have zero contact energy");
        Require(pair_disabled.gradient_entries == 0,
                "disabled pair must have zero contact gradients");

        const auto pair_zero_enabled = MeasurePHContact(
                workspace, "pair_zero_enabled",
                ProbeSpec{.clamp_explicit_kappa = 0,
                          .include_heavy_fixture = true,
                          .set_default_model = true,
                          .default_kappa = 1.0e9,
                          .use_pair_override = true,
                          .pair_kappa = 0.0,
                          .pair_enabled = true});
        Require(pair_zero_enabled.active_pairs == 3,
                "enabled zero-kappa pair should still be geometrically active");
        Require(pair_zero_enabled.total_energy == 0.0,
                "enabled zero-kappa pair under clamp_explicit_kappa=0 must not be clamped");

        // 6. Adaptive negative kappa (< 0) preserves corridor clamping for
        //    adaptive pairs while leaving explicit pairs untouched in mixed scenes.
        const auto adaptive_default = MeasurePHContact(
                workspace, "adaptive_default",
                ProbeSpec{.clamp_explicit_kappa = 0,
                          .include_heavy_fixture = true,
                          .set_default_model = true,
                          .default_kappa = -1.0});
        const Float adaptive_default_kappa =
                adaptive_default.total_energy / energy_per_pa;
        Require(adaptive_default_kappa >= corridor_kappa * (1.0 - 1e-6) &&
                        adaptive_default_kappa <=
                                100.0 * corridor_kappa * (1.0 + 1e-6),
                "adaptive default kappa must remain in scene corridor, got " +
                        std::to_string(adaptive_default_kappa));

        // Measure the exact corridor of the 2-probe geometry (more vertices
        // changes mean_mass and scene_diagonal relative to the 1-probe scene).
        const auto mixed_unset = MeasurePHContact(
                workspace, "mixed_unset",
                ProbeSpec{.clamp_explicit_kappa = 0,
                          .include_heavy_fixture = true,
                          .set_default_model = false,
                          .add_second_explicit_probe = true,
                          .second_pair_kappa = 2.0e8});
        Require(mixed_unset.per_pair_energies.size() == 6,
                "mixed_unset must have 6 active PH+N vertices");
        const Float mixed_unset_explicit_sum =
                mixed_unset.per_pair_energies[0] +
                mixed_unset.per_pair_energies[1] +
                mixed_unset.per_pair_energies[2];
        const Float mixed_unset_corridor_sum =
                mixed_unset.per_pair_energies[3] +
                mixed_unset.per_pair_energies[4] +
                mixed_unset.per_pair_energies[5];
        RequireRelNear(mixed_unset_explicit_sum / energy_per_pa, 2.0e8, 1e-9,
                       "mixed_unset explicit pair keeps exact 2e8 Pa");
        const Float mixed_corridor_kappa =
                mixed_unset_corridor_sum / energy_per_pa;
        Require(mixed_corridor_kappa > 1.0e10,
                "expected 2-probe heavy fixture corridor > 1e10 Pa");

        const auto mixed_adaptive_and_explicit = MeasurePHContact(
                workspace, "mixed_adaptive_and_explicit",
                ProbeSpec{.clamp_explicit_kappa = 0,
                          .include_heavy_fixture = true,
                          .set_default_model = true,
                          .default_kappa = 1.0e9,
                          .use_pair_override = true,
                          .pair_kappa = -1.0,
                          .pair_enabled = true,
                          .add_second_explicit_probe = true,
                          .second_pair_kappa = 2.0e8});
        Require(mixed_adaptive_and_explicit.per_pair_energies.size() == 6,
                "mixed scene must have 6 active PH+N vertices (3 explicit + 3 adaptive)");
        const Float explicit_sum =
                mixed_adaptive_and_explicit.per_pair_energies[0] +
                mixed_adaptive_and_explicit.per_pair_energies[1] +
                mixed_adaptive_and_explicit.per_pair_energies[2];
        const Float adaptive_sum =
                mixed_adaptive_and_explicit.per_pair_energies[3] +
                mixed_adaptive_and_explicit.per_pair_energies[4] +
                mixed_adaptive_and_explicit.per_pair_energies[5];
        RequireRelNear(explicit_sum / energy_per_pa, 2.0e8, 1e-9,
                       "mixed scene explicit pair keeps exact 2e8 Pa");
        const Float mixed_adaptive_kappa = adaptive_sum / energy_per_pa;
        Require(mixed_adaptive_kappa >= mixed_corridor_kappa * (1.0 - 1e-6) &&
                        mixed_adaptive_kappa <=
                                100.0 * mixed_corridor_kappa * (1.0 + 1e-6),
                "mixed scene adaptive pair must stay inside corridor, got " +
                        std::to_string(mixed_adaptive_kappa));

        std::cout << "IPC explicit contact stiffness contract test passed "
                  << "(corridor_kappa=" << corridor_kappa
                  << " Pa, adaptive_kappa=" << mixed_adaptive_kappa << " Pa)\n";
        std::error_code ec;
        std::filesystem::remove_all(workspace, ec);
        return 0;
    } catch (const std::exception& error) {
        std::error_code ec;
        std::filesystem::remove_all(workspace, ec);
        std::cerr << "IPC contact stiffness contract test failed: "
                  << error.what() << '\n';
        return 1;
    }
}
