/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "editor_test_helpers.hpp"

#include <gobot/editor/property_inspector/editor_property_primitives.hpp>
#include "imgui_internal.h"

namespace gobot {

class S47d2cMathPrecisionProbeNode : public Node3D {
    GOBCLASS(S47d2cMathPrecisionProbeNode, Node3D)
public:
    S47d2cMathPrecisionProbeNode() {
        vecxd_.resize(3);
        vecxd_ << 1.123456789012, 2.234567890123, 3.345678901234;

        matxd_.resize(2, 3);
        matxd_ << 1.0, 2.0, 3.0,
                  4.0, 5.0, 6.123456789012;
    }

    void SetMat2i(const Matrix2i& m) { mat2i_ = m; }
    [[nodiscard]] const Matrix2i& GetMat2i() const { return mat2i_; }

    void SetMat2d(const Matrix2d& m) { mat2d_ = m; }
    [[nodiscard]] const Matrix2d& GetMat2d() const { return mat2d_; }

    void SetMat3d(const Matrix3d& m) { mat3d_ = m; }
    [[nodiscard]] const Matrix3d& GetMat3d() const {
        ++mat3d_get_count_;
        return mat3d_;
    }

    void SetVecXd(const VectorXd& v) { vecxd_ = v; }
    [[nodiscard]] const VectorXd& GetVecXd() const {
        ++vecxd_get_count_;
        return vecxd_;
    }

    void SetEmptyVecXd(const VectorXd& v) { empty_vecxd_ = v; }
    [[nodiscard]] const VectorXd& GetEmptyVecXd() const { return empty_vecxd_; }

    void SetMatXd(const MatrixXd& m) { matxd_ = m; }
    [[nodiscard]] const MatrixXd& GetMatXd() const {
        ++matxd_get_count_;
        return matxd_;
    }

    void SetEmptyMatXd(const MatrixXd& m) { empty_matxd_ = m; }
    [[nodiscard]] const MatrixXd& GetEmptyMatXd() const { return empty_matxd_; }

    void SetIso2d(const Isometry2d& t) { iso2d_ = t; }
    [[nodiscard]] const Isometry2d& GetIso2d() const { return iso2d_; }

    void SetAff2d(const Affine2d& t) { aff2d_ = t; }
    [[nodiscard]] const Affine2d& GetAff2d() const { return aff2d_; }

    void SetProj2d(const Projective2d& t) { proj2d_ = t; }
    [[nodiscard]] const Projective2d& GetProj2d() const { return proj2d_; }

    void SetAff2f(const Affine2f& t) { aff2f_ = t; }
    [[nodiscard]] const Affine2f& GetAff2f() const { return aff2f_; }

    void SetProj2f(const Projective2f& t) { proj2f_ = t; }
    [[nodiscard]] const Projective2f& GetProj2f() const { return proj2f_; }

    void SetIso3d(const Isometry3d& t) { iso3d_ = t; }
    [[nodiscard]] const Isometry3d& GetIso3d() const { return iso3d_; }

    void SetAff3d(const Affine3d& t) { aff3d_ = t; }
    [[nodiscard]] const Affine3d& GetAff3d() const {
        ++aff3d_get_count_;
        return aff3d_;
    }

    void SetProj3d(const Projective3d& t) { proj3d_ = t; }
    [[nodiscard]] const Projective3d& GetProj3d() const { return proj3d_; }

    void SetAff3f(const Affine3f& t) { aff3f_ = t; }
    [[nodiscard]] const Affine3f& GetAff3f() const { return aff3f_; }

    void SetProj3f(const Projective3f& t) { proj3f_ = t; }
    [[nodiscard]] const Projective3f& GetProj3f() const { return proj3f_; }

    void SetQuatD(const Quaterniond& q) { quatd_ = q; }
    [[nodiscard]] const Quaterniond& GetQuatD() const { return quatd_; }

    void SetVec3d(const Vector3d& v) { vec3d_ = v; }
    [[nodiscard]] const Vector3d& GetVec3d() const {
        ++vec3d_get_count_;
        return vec3d_;
    }

    void SetScalarD(double v) { scalar_d_ = v; }
    [[nodiscard]] double GetScalarD() const { return scalar_d_; }

    void SetSteppedD(double v) { stepped_d_ = v; }
    [[nodiscard]] double GetSteppedD() const { return stepped_d_; }

    void SetVecDoubles(const std::vector<double>& v) { vec_doubles_ = v; }
    [[nodiscard]] const std::vector<double>& GetVecDoubles() const { return vec_doubles_; }

    void SetVecVec3d(const std::vector<Vector3d>& v) { vec_vec3d_ = v; }
    [[nodiscard]] const std::vector<Vector3d>& GetVecVec3d() const { return vec_vec3d_; }

    void SetMapDoubles(const std::map<std::string, double>& m) { map_doubles_ = m; }
    [[nodiscard]] const std::map<std::string, double>& GetMapDoubles() const { return map_doubles_; }

    void ResetGetterCounts() const {
        mat3d_get_count_ = 0;
        vecxd_get_count_ = 0;
        matxd_get_count_ = 0;
        aff3d_get_count_ = 0;
        vec3d_get_count_ = 0;
    }

    [[nodiscard]] std::size_t GetMat3dGetCount() const { return mat3d_get_count_; }
    [[nodiscard]] std::size_t GetVecXdGetCount() const { return vecxd_get_count_; }
    [[nodiscard]] std::size_t GetMatXdGetCount() const { return matxd_get_count_; }
    [[nodiscard]] std::size_t GetAff3dGetCount() const { return aff3d_get_count_; }
    [[nodiscard]] std::size_t GetVec3dGetCount() const { return vec3d_get_count_; }

    void SetLocked(bool locked) { locked_ = locked; }
    [[nodiscard]] bool GetLocked() const { return locked_; }

    bool CanEditProperty(const std::string& property_name,
                         std::string* out_reason = nullptr) const override {
        if (locked_) {
            if (out_reason != nullptr) {
                *out_reason = "Locked by S47d2cMathPrecisionProbeNode.";
            }
            return false;
        }
        return Node3D::CanEditProperty(property_name, out_reason);
    }

private:
    Matrix2i mat2i_{Matrix2i::Identity()};
    Matrix2d mat2d_{Matrix2d::Identity()};
    Matrix3d mat3d_{Matrix3d::Identity()};
    VectorXd vecxd_;
    VectorXd empty_vecxd_;
    MatrixXd matxd_;
    MatrixXd empty_matxd_;
    Isometry2d iso2d_{Isometry2d::Identity()};
    Affine2d aff2d_{Affine2d::Identity()};
    Projective2d proj2d_{Projective2d::Identity()};
    Affine2f aff2f_{Affine2f::Identity()};
    Projective2f proj2f_{Projective2f::Identity()};
    Isometry3d iso3d_{Isometry3d::Identity()};
    Affine3d aff3d_{Affine3d::Identity()};
    Projective3d proj3d_{Projective3d::Identity()};
    Affine3f aff3f_{Affine3f::Identity()};
    Projective3f proj3f_{Projective3f::Identity()};
    Quaterniond quatd_{Quaterniond::Identity()};
    Vector3d vec3d_{0.123456789, 2.0, 3.0};
    double scalar_d_{1.23456789012};
    double stepped_d_{0.123456789};
    std::vector<double> vec_doubles_{1.0, 2.0};
    std::vector<Vector3d> vec_vec3d_{Vector3d(0.123456789, 2.0, 3.0)};
    std::map<std::string, double> map_doubles_{{"k", 1.0}};
    bool locked_{false};
    mutable std::size_t mat3d_get_count_{0};
    mutable std::size_t vecxd_get_count_{0};
    mutable std::size_t matxd_get_count_{0};
    mutable std::size_t aff3d_get_count_{0};
    mutable std::size_t vec3d_get_count_{0};
};

} // namespace gobot

GOBOT_REGISTRATION {
    gobot::Class_<gobot::S47d2cMathPrecisionProbeNode>("S47d2cMathPrecisionProbeNode")
            .constructor()(gobot::CtorAsRawPtr)
            .property("mat2i", &gobot::S47d2cMathPrecisionProbeNode::GetMat2i,
                      &gobot::S47d2cMathPrecisionProbeNode::SetMat2i)
            .property("mat2d", &gobot::S47d2cMathPrecisionProbeNode::GetMat2d,
                      &gobot::S47d2cMathPrecisionProbeNode::SetMat2d)
            .property("mat3d", &gobot::S47d2cMathPrecisionProbeNode::GetMat3d,
                      &gobot::S47d2cMathPrecisionProbeNode::SetMat3d)
            .property("vecxd", &gobot::S47d2cMathPrecisionProbeNode::GetVecXd,
                      &gobot::S47d2cMathPrecisionProbeNode::SetVecXd)
            .property("empty_vecxd", &gobot::S47d2cMathPrecisionProbeNode::GetEmptyVecXd,
                      &gobot::S47d2cMathPrecisionProbeNode::SetEmptyVecXd)
            .property("matxd", &gobot::S47d2cMathPrecisionProbeNode::GetMatXd,
                      &gobot::S47d2cMathPrecisionProbeNode::SetMatXd)
            .property("empty_matxd", &gobot::S47d2cMathPrecisionProbeNode::GetEmptyMatXd,
                      &gobot::S47d2cMathPrecisionProbeNode::SetEmptyMatXd)
            .property("iso2d", &gobot::S47d2cMathPrecisionProbeNode::GetIso2d,
                      &gobot::S47d2cMathPrecisionProbeNode::SetIso2d)
            .property("aff2d", &gobot::S47d2cMathPrecisionProbeNode::GetAff2d,
                      &gobot::S47d2cMathPrecisionProbeNode::SetAff2d)
            .property("proj2d", &gobot::S47d2cMathPrecisionProbeNode::GetProj2d,
                      &gobot::S47d2cMathPrecisionProbeNode::SetProj2d)
            .property("aff2f", &gobot::S47d2cMathPrecisionProbeNode::GetAff2f,
                      &gobot::S47d2cMathPrecisionProbeNode::SetAff2f)
            .property("proj2f", &gobot::S47d2cMathPrecisionProbeNode::GetProj2f,
                      &gobot::S47d2cMathPrecisionProbeNode::SetProj2f)
            .property("iso3d", &gobot::S47d2cMathPrecisionProbeNode::GetIso3d,
                      &gobot::S47d2cMathPrecisionProbeNode::SetIso3d)
            .property("aff3d", &gobot::S47d2cMathPrecisionProbeNode::GetAff3d,
                      &gobot::S47d2cMathPrecisionProbeNode::SetAff3d)
            .property("proj3d", &gobot::S47d2cMathPrecisionProbeNode::GetProj3d,
                      &gobot::S47d2cMathPrecisionProbeNode::SetProj3d)
            .property("aff3f", &gobot::S47d2cMathPrecisionProbeNode::GetAff3f,
                      &gobot::S47d2cMathPrecisionProbeNode::SetAff3f)
            .property("proj3f", &gobot::S47d2cMathPrecisionProbeNode::GetProj3f,
                      &gobot::S47d2cMathPrecisionProbeNode::SetProj3f)
            .property("quatd", &gobot::S47d2cMathPrecisionProbeNode::GetQuatD,
                      &gobot::S47d2cMathPrecisionProbeNode::SetQuatD)
            .property("vec3d", &gobot::S47d2cMathPrecisionProbeNode::GetVec3d,
                      &gobot::S47d2cMathPrecisionProbeNode::SetVec3d)
            .property("scalar_d", &gobot::S47d2cMathPrecisionProbeNode::GetScalarD,
                      &gobot::S47d2cMathPrecisionProbeNode::SetScalarD)
            .property("stepped_d", &gobot::S47d2cMathPrecisionProbeNode::GetSteppedD,
                      &gobot::S47d2cMathPrecisionProbeNode::SetSteppedD)(
                    gobot::AddMetaPropertyInfo(
                            gobot::PropertyInfo().SetRange(-10.0, 10.0, 0.001, false, false)))
            .property("vec_doubles", &gobot::S47d2cMathPrecisionProbeNode::GetVecDoubles,
                      &gobot::S47d2cMathPrecisionProbeNode::SetVecDoubles)
            .property("vec_vec3d", &gobot::S47d2cMathPrecisionProbeNode::GetVecVec3d,
                      &gobot::S47d2cMathPrecisionProbeNode::SetVecVec3d)
            .property("map_doubles", &gobot::S47d2cMathPrecisionProbeNode::GetMapDoubles,
                      &gobot::S47d2cMathPrecisionProbeNode::SetMapDoubles);
}

namespace {

void InitHeadlessImGuiOnCurrentContext() {
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(900.0f, 600.0f);
    unsigned char* pixels = nullptr;
    int w = 0;
    int h = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
}

struct HeadlessImGuiScope {
    ImGuiContext* ctx{nullptr};

    HeadlessImGuiScope() {
        ctx = ImGui::CreateContext();
        InitHeadlessImGuiOnCurrentContext();
    }

    ~HeadlessImGuiScope() {
        if (ctx != nullptr) {
            ImGui::DestroyContext(ctx);
        }
    }
};

struct GridGeometry {
    ImVec2 content_start{0.0f, 0.0f};
    float avail_x{0.0f};
    float frame_h{0.0f};
    ImVec2 inner_spacing{0.0f, 0.0f};
};

template <typename DrawFn>
GridGeometry RenderWindowFrame(const char* win_name, float win_w, DrawFn&& draw_fn) {
    ImGuiIO& io = ImGui::GetIO();
    io.DeltaTime = 1.0f / 60.0f;
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(win_w, 320.0f), ImGuiCond_Always);
    GridGeometry geom;
    if (ImGui::Begin(win_name)) {
        geom.content_start = ImGui::GetCursorScreenPos();
        geom.avail_x = ImGui::GetContentRegionAvail().x;
        geom.frame_h = ImGui::GetFrameHeight();
        geom.inner_spacing = ImGui::GetStyle().ItemInnerSpacing;
        draw_fn();
    }
    ImGui::End();
    ImGui::EndFrame();
    return geom;
}

ImVec2 ComputeMatrixCellCenter(const GridGeometry& geom, int dim, int row, int col) {
    const float col_gap = geom.inner_spacing.x;
    const float cell_width = (geom.avail_x - col_gap * static_cast<float>(dim - 1)) / static_cast<float>(dim);
    const float btn_w = geom.frame_h + 3.0f;
    const float input_w = std::max(1.0f, cell_width - btn_w);
    const float x = geom.content_start.x + static_cast<float>(col) * (cell_width + col_gap) + btn_w + input_w * 0.5f;
    const float y = geom.content_start.y + static_cast<float>(row) * (geom.frame_h + geom.inner_spacing.y) +
                    geom.frame_h * 0.5f;
    return ImVec2(x, y);
}

template <typename RenderFrameFn>
void CtrlClickAndTypeValue(ImVec2 pos, const char* text, RenderFrameFn&& render_frame) {
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(pos.x, pos.y);
    render_frame();
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    render_frame();
    if (text != nullptr && text[0] != '\0') {
        io.AddInputCharactersUTF8(text);
        render_frame();
    }
    io.AddKeyEvent(ImGuiKey_Enter, true);
    render_frame();
    io.AddKeyEvent(ImGuiKey_Enter, false);
    render_frame();
}

template <typename RenderFrameFn>
void CtrlClickTypeAndBlur(ImVec2 pos, const char* text, ImVec2 blur_pos, RenderFrameFn&& render_frame) {
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(pos.x, pos.y);
    render_frame();
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    render_frame();
    if (text != nullptr && text[0] != '\0') {
        io.AddInputCharactersUTF8(text);
        render_frame();
    }
    io.AddMousePosEvent(blur_pos.x, blur_pos.y);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_frame();
}

template <typename RenderFrameFn>
void CtrlClickTypeAndEscape(ImVec2 pos, const char* text, RenderFrameFn&& render_frame) {
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(pos.x, pos.y);
    render_frame();
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    render_frame();
    if (text != nullptr && text[0] != '\0') {
        io.AddInputCharactersUTF8(text);
        render_frame();
    }
    io.AddKeyEvent(ImGuiKey_Escape, true);
    render_frame();
    io.AddKeyEvent(ImGuiKey_Escape, false);
    render_frame();
}

template <typename RenderFrameFn>
void AdvancePastDoubleClickWindow(RenderFrameFn&& render_frame) {
    for (int i = 0; i < 25; ++i) {
        render_frame();
    }
}

template <typename RenderFrameFn>
void ClickWithoutDrag(ImVec2 pos, RenderFrameFn&& render_frame) {
    AdvancePastDoubleClickWindow(render_frame);
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(pos.x, pos.y);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_frame();
}

template <typename RenderFrameFn>
void DoubleClickAndTypeValue(ImVec2 pos, const char* text, RenderFrameFn&& render_frame) {
    AdvancePastDoubleClickWindow(render_frame);
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(pos.x, pos.y);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_frame();
    if (text != nullptr && text[0] != '\0') {
        io.AddInputCharactersUTF8(text);
        render_frame();
    }
    io.AddKeyEvent(ImGuiKey_Enter, true);
    render_frame();
    io.AddKeyEvent(ImGuiKey_Enter, false);
    render_frame();
}

template <typename RenderFrameFn>
void ClickAndTypeInputScalar(ImVec2 pos, const char* text, RenderFrameFn&& render_frame) {
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(pos.x, pos.y);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_frame();
    io.AddInputCharactersUTF8(text);
    render_frame();
    io.AddKeyEvent(ImGuiKey_Enter, true);
    render_frame();
    io.AddKeyEvent(ImGuiKey_Enter, false);
    render_frame();
}

template <typename RenderFrameFn>
void DragHorizontally(ImVec2 start, float dx_step1, float dx_step2, RenderFrameFn&& render_frame) {
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(start.x, start.y);
    render_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    render_frame();
    io.AddMousePosEvent(start.x + dx_step1, start.y);
    render_frame();
    if (dx_step2 != dx_step1) {
        io.AddMousePosEvent(start.x + dx_step2, start.y);
        render_frame();
    }
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    render_frame();
}

} // namespace

TEST(TestEditorInteractions, S47d2cMatrixAndTransformCellIndexIdAndDoublePrecision) {
    using namespace gobot;

    HeadlessImGuiScope imgui_scope;
    auto* probe = Object::New<S47d2cMathPrecisionProbeNode>();
    probe->SetName("MathProbe");

    // Seed distinct entries so any wrong-index read/write or ID collision is immediately exposed.
    Matrix2d m2;
    m2 << 1.1, 2.2,
          3.3, 4.4;
    probe->SetMat2d(m2);

    Matrix3d m3;
    m3 << 1.0, 2.0, 3.0,
          4.0, 5.0, 6.0,
          7.0, 8.0, 9.0;
    probe->SetMat3d(m3);

    Affine2d a2 = Affine2d::Identity();
    a2.linear() << 1.5, 0.25,
                   -0.35, 2.25;
    a2.translation() << 10.5, -20.25;
    probe->SetAff2d(a2);

    Affine2f a2f = Affine2f::Identity();
    a2f.linear() << 1.5f, 0.25f,
                    -0.35f, 2.25f;
    probe->SetAff2f(a2f);

    Projective2d p2 = Projective2d::Identity();
    p2.matrix()(0, 1) = 0.2;
    p2.matrix()(1, 0) = -0.3;
    probe->SetProj2d(p2);

    Projective2f p2f = Projective2f::Identity();
    p2f.matrix()(0, 1) = 0.2f;
    p2f.matrix()(1, 0) = -0.3f;
    probe->SetProj2f(p2f);

    Isometry3d i3 = Isometry3d::Identity();
    i3.matrix()(1, 0) = -0.25;
    i3.matrix()(1, 1) = 0.75;
    probe->SetIso3d(i3);

    Affine3d a3 = Affine3d::Identity();
    a3.linear() << 1.5, 0.1, 0.2,
                   -0.4, 2.0, 0.3,
                   0.5, 0.6, 1.25;
    a3.translation() << 11.125, -22.25, 33.5;
    probe->SetAff3d(a3);

    Affine3f a3f = Affine3f::Identity();
    a3f.linear()(1, 0) = -0.4f;
    a3f.linear()(1, 1) = 0.9f;
    probe->SetAff3f(a3f);

    Projective3d p3 = Projective3d::Identity();
    p3.matrix()(0, 1) = 0.15;
    p3.matrix()(0, 2) = 0.85;
    p3.matrix()(1, 0) = -0.45;
    p3.matrix()(1, 1) = 0.95;
    probe->SetProj3d(p3);

    Projective3f p3f = Projective3f::Identity();
    p3f.matrix()(1, 0) = -0.45f;
    p3f.matrix()(1, 1) = 0.95f;
    probe->SetProj3f(p3f);

    Variant probe_var(probe);
    VariantCache cache(probe_var);

    auto make_model = [&](const char* prop_name) {
        const Property prop = cache.type.get_property(prop_name);
        EXPECT_TRUE(prop.is_valid()) << prop_name;
        return std::make_unique<PropertyDataModel>(cache, prop);
    };

    // 1. Matrix2d: YX (1,0) previously collided with XY (0,1) via "##XY" and truncated to float.
    {
        auto* ed = Object::New<EditorPropertyMatrix2>(TypeCategory::Matrix2d, make_model("mat2d"));
        GridGeometry geom;
        auto render = [&]() { geom = RenderWindowFrame("Mat2dWin", 420.0f, [&]() { ed->OnImGuiContent(); }); };
        render();
        render();

        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 2, 0, 1), "0.123456789012", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 2, 1, 0), "-0.987654321098", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 2, 1, 0), "nan", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 2, 1, 0), "inf", render);

        const Matrix2d got = probe->GetMat2d();
        EXPECT_NEAR(got(0, 0), 1.1, 1e-12);
        EXPECT_NEAR(got(0, 1), 0.123456789012, 1e-11);
        EXPECT_NEAR(got(1, 0), -0.987654321098, 1e-11);
        EXPECT_NEAR(got(1, 1), 4.4, 1e-12);
        Object::Delete(ed);
    }

    // 2. Matrix3d: XZ (0,2) previously overwrote (0,1); ZX (2,0) previously collided with ZY (2,1) via "##ZY".
    {
        auto* ed = Object::New<EditorPropertyMatrix3>(TypeCategory::Matrix3d, make_model("mat3d"));
        GridGeometry geom;
        auto render = [&]() { geom = RenderWindowFrame("Mat3dWin", 540.0f, [&]() { ed->OnImGuiContent(); }); };
        render();
        render();

        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 0, 2), "0.123456789012", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 2, 0), "-0.234567890123", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 2, 1), "0.345678901234", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 0, 2), "nan", render);

        const Matrix3d got = probe->GetMat3d();
        EXPECT_NEAR(got(0, 1), 2.0, 1e-12) << "Editing Matrix3d(0,2) must not corrupt (0,1).";
        EXPECT_NEAR(got(0, 2), 0.123456789012, 1e-11);
        EXPECT_NEAR(got(2, 0), -0.234567890123, 1e-11);
        EXPECT_NEAR(got(2, 1), 0.345678901234, 1e-11);
        Object::Delete(ed);
    }

    // 3. Transform2: Affine2f/d & Projective2f/d previously had "##XY" collision on YX (1,0) and clamped scale to [-1,1].
    {
        auto* ed = Object::New<EditorPropertyTransform2>(TypeCategory::Affine2d, make_model("aff2d"));
        GridGeometry geom;
        auto render = [&]() { geom = RenderWindowFrame("Aff2dWin", 420.0f, [&]() { ed->OnImGuiContent(); }); };
        render();
        render();

        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 2, 0, 0), "2.345678901234", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 2, 0, 1), "0.111111111111", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 2, 1, 0), "-0.222222222222", render);

        const Affine2d got = probe->GetAff2d();
        EXPECT_NEAR(got(0, 0), 2.345678901234, 1e-11) << "Affine2d must not clamp scale > 1.";
        EXPECT_NEAR(got(0, 1), 0.111111111111, 1e-11);
        EXPECT_NEAR(got(1, 0), -0.222222222222, 1e-11);
        EXPECT_NEAR(got.translation().x(), 10.5, 1e-12);
        EXPECT_NEAR(got.translation().y(), -20.25, 1e-12);
        Object::Delete(ed);
    }
    {
        auto* ed = Object::New<EditorPropertyTransform2>(TypeCategory::Affine2f, make_model("aff2f"));
        GridGeometry geom;
        auto render = [&]() { geom = RenderWindowFrame("Aff2fWin", 420.0f, [&]() { ed->OnImGuiContent(); }); };
        render();
        render();
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 2, 0, 1), "0.42", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 2, 1, 0), "-0.84", render);
        EXPECT_NEAR(probe->GetAff2f()(0, 1), 0.42f, 1e-5f);
        EXPECT_NEAR(probe->GetAff2f()(1, 0), -0.84f, 1e-5f);
        Object::Delete(ed);
    }
    {
        auto* ed = Object::New<EditorPropertyTransform2>(TypeCategory::Projective2d, make_model("proj2d"));
        GridGeometry geom;
        auto render = [&]() { geom = RenderWindowFrame("Proj2dWin", 420.0f, [&]() { ed->OnImGuiContent(); }); };
        render();
        render();
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 2, 0, 1), "0.135791357913", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 2, 1, 0), "-0.246802468024", render);
        EXPECT_NEAR(probe->GetProj2d()(0, 1), 0.135791357913, 1e-11);
        EXPECT_NEAR(probe->GetProj2d()(1, 0), -0.246802468024, 1e-11);
        Object::Delete(ed);
    }
    {
        auto* ed = Object::New<EditorPropertyTransform2>(TypeCategory::Projective2f, make_model("proj2f"));
        GridGeometry geom;
        auto render = [&]() { geom = RenderWindowFrame("Proj2fWin", 420.0f, [&]() { ed->OnImGuiContent(); }); };
        render();
        render();
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 2, 0, 1), "0.61", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 2, 1, 0), "-0.73", render);
        EXPECT_NEAR(probe->GetProj2f()(0, 1), 0.61f, 1e-5f);
        EXPECT_NEAR(probe->GetProj2f()(1, 0), -0.73f, 1e-5f);
        Object::Delete(ed);
    }

    // 4. Transform3:
    //    - Isometry3d YY (1,1) previously overwrote (1,0), and Isometry3d still clamps to [-1, 1].
    //    - Projective3d XZ (0,2) previously read/wrote (0,1), and YY (1,1) collided with "##YX".
    //    - Affine3f/d & Projective3f YY (1,1) previously collided with "##YX".
    {
        auto* ed = Object::New<EditorPropertyTransform3>(TypeCategory::Isometry3d, make_model("iso3d"));
        GridGeometry geom;
        auto render = [&]() { geom = RenderWindowFrame("Iso3dWin", 540.0f, [&]() { ed->OnImGuiContent(); }); };
        render();
        render();

        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 1, 1), "0.567890123456", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 0, 0), "2.5", render);

        const Isometry3d got = probe->GetIso3d();
        EXPECT_NEAR(got(1, 0), -0.25, 1e-12) << "Editing Isometry3d(1,1) must not corrupt (1,0).";
        EXPECT_NEAR(got(1, 1), 0.567890123456, 1e-11);
        EXPECT_NEAR(got(0, 0), 1.0, 1e-12) << "Isometry3d linear entries must stay clamped to [-1, 1].";
        Object::Delete(ed);
    }
    {
        auto* ed = Object::New<EditorPropertyTransform3>(TypeCategory::Projective3d, make_model("proj3d"));
        GridGeometry geom;
        auto render = [&]() { geom = RenderWindowFrame("Proj3dWin", 540.0f, [&]() { ed->OnImGuiContent(); }); };
        render();
        render();

        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 0, 2), "0.456789012345", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 1, 0), "-0.333333333333", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 1, 1), "0.666666666666", render);

        const Projective3d got = probe->GetProj3d();
        EXPECT_NEAR(got(0, 1), 0.15, 1e-12) << "Editing Projective3d(0,2) must not touch (0,1).";
        EXPECT_NEAR(got(0, 2), 0.456789012345, 1e-11);
        EXPECT_NEAR(got(1, 0), -0.333333333333, 1e-11);
        EXPECT_NEAR(got(1, 1), 0.666666666666, 1e-11);
        Object::Delete(ed);
    }
    {
        auto* ed = Object::New<EditorPropertyTransform3>(TypeCategory::Affine3d, make_model("aff3d"));
        GridGeometry geom;
        auto render = [&]() { geom = RenderWindowFrame("Aff3dWin", 540.0f, [&]() { ed->OnImGuiContent(); }); };
        render();
        render();

        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 0, 0), "2.718281828459", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 1, 0), "-0.123456789012", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 1, 1), "3.141592653589", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 1, 1), "nan", render);

        const Affine3d got = probe->GetAff3d();
        EXPECT_NEAR(got(0, 0), 2.718281828459, 1e-11);
        EXPECT_NEAR(got(1, 0), -0.123456789012, 1e-11);
        EXPECT_NEAR(got(1, 1), 3.141592653589, 1e-11);
        EXPECT_NEAR(got.translation().x(), 11.125, 1e-12);
        EXPECT_NEAR(got.translation().y(), -22.25, 1e-12);
        EXPECT_NEAR(got.translation().z(), 33.5, 1e-12);
        Object::Delete(ed);
    }
    {
        auto* ed = Object::New<EditorPropertyTransform3>(TypeCategory::Affine3f, make_model("aff3f"));
        GridGeometry geom;
        auto render = [&]() { geom = RenderWindowFrame("Aff3fWin", 540.0f, [&]() { ed->OnImGuiContent(); }); };
        render();
        render();
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 1, 0), "-0.55", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 1, 1), "1.75", render);
        EXPECT_NEAR(probe->GetAff3f()(1, 0), -0.55f, 1e-5f);
        EXPECT_NEAR(probe->GetAff3f()(1, 1), 1.75f, 1e-5f);
        Object::Delete(ed);
    }
    {
        auto* ed = Object::New<EditorPropertyTransform3>(TypeCategory::Projective3f, make_model("proj3f"));
        GridGeometry geom;
        auto render = [&]() { geom = RenderWindowFrame("Proj3fWin", 540.0f, [&]() { ed->OnImGuiContent(); }); };
        render();
        render();
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 1, 0), "-0.22", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 1, 1), "1.33", render);
        EXPECT_NEAR(probe->GetProj3f()(1, 0), -0.22f, 1e-5f);
        EXPECT_NEAR(probe->GetProj3f()(1, 1), 1.33f, 1e-5f);
        Object::Delete(ed);
    }

    // 5. VectorXd: double precision on drag (NoRoundToFormat) + Ctrl+Click + empty vector safety.
    {
        auto* ed = Object::New<EditorPropertyVectorX>(TypeCategory::VectorXd, make_model("vecxd"));
        auto* empty_ed = Object::New<EditorPropertyVectorX>(TypeCategory::VectorXd, make_model("empty_vecxd"));
        GridGeometry geom;
        auto render = [&]() {
            geom = RenderWindowFrame("VecXdWin", 420.0f, [&]() {
                ed->OnImGuiContent();
                empty_ed->OnImGuiContent();
            });
        };
        render();
        render();

        const float btn_w = geom.frame_h + 3.0f;
        const ImVec2 row0_center(
                geom.content_start.x + btn_w + (geom.avail_x - btn_w) * 0.5f,
                geom.content_start.y + geom.frame_h * 0.5f);
        const ImVec2 row1_center(
                row0_center.x,
                geom.content_start.y + (geom.frame_h + geom.inner_spacing.y) + geom.frame_h * 0.5f);

        const double initial_v0 = probe->GetVecXd()[0];
        DragHorizontally(row0_center, 5.0f, 5.0f, render);
        const double after_drag_v0 = probe->GetVecXd()[0];
        EXPECT_GT(after_drag_v0, initial_v0 + 0.01);
        EXPECT_GT(std::abs(after_drag_v0 - std::round(after_drag_v0 * 1000.0) / 1000.0), 1e-4)
                << "VectorXd drag must not round to %.3f.";

        CtrlClickAndTypeValue(row1_center, "0.654321098765", render);
        EXPECT_NEAR(probe->GetVecXd()[1], 0.654321098765, 1e-11);
        Object::Delete(empty_ed);
        Object::Delete(ed);
    }

    // 6. MatrixXd: exact double precision + empty 0x0 guard (no divide-by-zero).
    {
        auto* ed = Object::New<EditorPropertyMatrixX>(TypeCategory::MatrixXd, make_model("matxd"));
        auto* empty_ed = Object::New<EditorPropertyMatrixX>(TypeCategory::MatrixXd, make_model("empty_matxd"));
        ImVec2 cell_1_2_center{0.0f, 0.0f};
        auto render = [&]() {
            RenderWindowFrame("MatXdWin", 540.0f, [&]() {
                empty_ed->OnImGuiContent();
                const ImVec2 table_start = ImGui::GetCursorScreenPos();
                const float avail_x = ImGui::GetContentRegionAvail().x;
                ed->OnImGuiContent();
                const ImVec2 table_end = ImGui::GetCursorScreenPos();
                // 1 header row + 2 data rows; 4 columns (col0 weight 40, cols 1..3 equal remaining width).
                const float row_h = (table_end.y - table_start.y) / 3.0f;
                const float data_col_w = (avail_x - 40.0f) / 3.0f;
                cell_1_2_center = ImVec2(
                        table_start.x + 40.0f + data_col_w * 2.5f,
                        table_start.y + row_h * 2.5f);
            });
        };
        render();
        render();

        CtrlClickAndTypeValue(cell_1_2_center, "0.765432109876", render);
        CtrlClickAndTypeValue(cell_1_2_center, "nan", render);
        EXPECT_NEAR(probe->GetMatXd()(1, 2), 0.765432109876, 1e-11);
        EXPECT_NEAR(probe->GetMatXd()(0, 0), 1.0, 1e-12);
        Object::Delete(empty_ed);
        Object::Delete(ed);
    }

    Object::Delete(probe);
}

TEST(TestEditorInteractions, S47d2cVectorAndFloatPrecisionNoRoundAndNoOpEnter) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_s47d2c_scalar_vec_precision_test";
    std::error_code ec;
    std::filesystem::remove_all(project_dir, ec);
    std::filesystem::create_directories(project_dir, ec);
    ASSERT_FALSE(ec);
    struct DirCleanup {
        std::filesystem::path dir;
        ~DirCleanup() {
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{project_dir};

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    InitHeadlessImGuiOnCurrentContext();
    auto* context = editor->GetEngineContext();
    Node* world = editor->GetEditedSceneRoot();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(world, nullptr);

    auto* probe = Object::New<S47d2cMathPrecisionProbeNode>();
    probe->SetName("ScalarVecProbe");
    world->AddChild(probe);

    auto* joint = Object::New<Joint3D>();
    joint->SetName("RevoluteAngleProbe");
    joint->SetJointType(JointType::Revolute);
    const RealType exact_angle = static_cast<RealType>(0.123456789012345);
    joint->SetJointPosition(exact_angle);
    world->AddChild(joint);

    context->MarkSceneClean();

    // 1. Vector3d drag must preserve sub-1e-3 fractional digits (NoRoundToFormat) and Ctrl+Click preserves double.
    {
        Variant probe_var(probe);
        VariantCache cache(probe_var);
        auto* ed = Object::New<EditorPropertyVector3>(
                TypeCategory::Vector3d,
                std::make_unique<PropertyDataModel>(cache, cache.type.get_property("vec3d")));
        GridGeometry geom;
        auto render = [&]() { geom = RenderWindowFrame("Vec3dPrecisionWin", 480.0f, [&]() { ed->OnImGuiContent(); }); };
        render();
        render();

        const float axis_btn_w = std::clamp(geom.frame_h * 0.76f, 16.0f, 20.0f);
        const float axis_gap = std::max(2.0f, geom.inner_spacing.x);
        const float slot_w = (geom.avail_x - axis_gap * 2.0f) / 3.0f;
        const float input_w = slot_w - axis_btn_w;
        const ImVec2 x_center(
                geom.content_start.x + axis_btn_w + input_w * 0.5f,
                geom.content_start.y + geom.frame_h * 0.5f);
        const ImVec2 y_center(
                geom.content_start.x + (slot_w + axis_gap) + axis_btn_w + input_w * 0.5f,
                geom.content_start.y + geom.frame_h * 0.5f);

        const double x_before = probe->GetVec3d().x();
        DragHorizontally(x_center, 5.0f, 5.0f, render);
        const double x_after = probe->GetVec3d().x();
        EXPECT_GT(x_after, x_before + 0.1);
        EXPECT_GT(std::abs(x_after - std::round(x_after * 1000.0) / 1000.0), 1e-4)
                << "Vector3d drag must preserve precision beyond %.3f.";

        CtrlClickAndTypeValue(y_center, "0.987654321012", render);
        EXPECT_NEAR(probe->GetVec3d().y(), 0.987654321012, 1e-11);
        Object::Delete(ed);
    }

    // 2. EditorPropertyFloat: pressing Enter without editing on a radians_as_degrees field must be a no-op
    //    (no 1-ULP round-trip drift, no spurious Undo entry, no dirty scene flag).
    context->MarkSceneClean();
    const std::size_t cmd_ver_before_noop = context->GetSceneCommandVersion();
    {
        Variant joint_var(joint);
        VariantCache cache(joint_var);
        auto* ed = Object::New<EditorPropertyFloat>(
                std::is_same_v<RealType, double> ? TypeCategory::Double : TypeCategory::Float,
                std::make_unique<PropertyDataModel>(cache, cache.type.get_property("joint_position")));
        GridGeometry geom;
        auto render = [&]() { geom = RenderWindowFrame("JointAngleNoOpWin", 360.0f, [&]() { ed->OnImGuiContent(); }); };
        render();
        render();

        const ImVec2 field_center(geom.content_start.x + 60.0f, geom.content_start.y + geom.frame_h * 0.5f);
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(field_center.x, field_center.y);
        render();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        render();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        render();
        io.AddKeyEvent(ImGuiKey_Enter, true);
        render();
        io.AddKeyEvent(ImGuiKey_Enter, false);
        render();

        EXPECT_EQ(joint->GetJointPosition(), exact_angle);
        EXPECT_EQ(context->GetSceneCommandVersion(), cmd_ver_before_noop);
        EXPECT_FALSE(editor->IsSceneDirty());
        Object::Delete(ed);
    }

    // 3. EditorPropertyFloat (double): exact InputScalar typing + Undo/Redo + DragScalar NoRoundToFormat.
    {
        Variant probe_var(probe);
        VariantCache cache(probe_var);
        auto* scalar_ed = Object::New<EditorPropertyFloat>(
                TypeCategory::Double,
                std::make_unique<PropertyDataModel>(cache, cache.type.get_property("scalar_d")));
        GridGeometry geom;
        auto render = [&]() { geom = RenderWindowFrame("ScalarDoubleWin", 360.0f, [&]() { scalar_ed->OnImGuiContent(); }); };
        render();
        render();

        const ImVec2 field_center(geom.content_start.x + 60.0f, geom.content_start.y + geom.frame_h * 0.5f);
        ClickAndTypeInputScalar(field_center, "1.23456789098", render);
        EXPECT_NEAR(probe->GetScalarD(), 1.23456789098, 1e-11);
        ASSERT_TRUE(context->CanUndoSceneCommand());
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_NEAR(probe->GetScalarD(), 1.23456789012, 1e-11);
        ASSERT_TRUE(context->RedoSceneCommand());
        EXPECT_NEAR(probe->GetScalarD(), 1.23456789098, 1e-11);

        // Blur commit (click outside without Enter) must also persist full double precision.
        {
            ImGuiIO& io = ImGui::GetIO();
            io.AddMousePosEvent(field_center.x, field_center.y);
            render();
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
            render();
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
            render();
            io.AddInputCharactersUTF8("2.34567890123");
            render();
            // Click outside the input widget to blur and commit.
            io.AddMousePosEvent(field_center.x, geom.content_start.y + geom.frame_h * 4.0f);
            render();
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
            render();
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
            render();
            EXPECT_NEAR(probe->GetScalarD(), 2.34567890123, 1e-11);
        }
        Object::Delete(scalar_ed);

        auto* stepped_ed = Object::New<EditorPropertyFloat>(
                TypeCategory::Double,
                std::make_unique<PropertyDataModel>(cache, cache.type.get_property("stepped_d")));
        auto render_step = [&]() {
            geom = RenderWindowFrame("SteppedDoubleWin", 360.0f, [&]() { stepped_ed->OnImGuiContent(); });
        };
        render_step();
        render_step();
        const double before_step_drag = probe->GetSteppedD();
        DragHorizontally(
                ImVec2(geom.content_start.x + 60.0f, geom.content_start.y + geom.frame_h * 0.5f),
                5.0f, 5.0f, render_step);
        const double after_step_drag = probe->GetSteppedD();
        EXPECT_GT(after_step_drag, before_step_drag + 0.001);
        // Must retain digits past 6 significant digits (i.e. not rounded to %.6g).
        EXPECT_GT(std::abs(after_step_drag - std::round(after_step_drag * 1.0e6) / 1.0e6), 1e-8);
        Object::Delete(stepped_ed);

        // 4. Inline Vector3d drag inside EditorPropertySequenceContainer preserves sub-1e-3 digits (NoRoundToFormat).
        auto* seq_vec3_ed = Object::New<EditorPropertySequenceContainer>(
                TypeCategory::Array,
                std::make_unique<PropertyDataModel>(cache, cache.type.get_property("vec_vec3d")));
        GridGeometry seq_geom;
        auto render_seq = [&]() {
            seq_geom = RenderWindowFrame("SeqVec3dNoRoundWin", 540.0f, [&]() {
                seq_vec3_ed->OnImGuiContent();
            });
        };
        render_seq();
        render_seq();
        // Expand sequence container header first.
        {
            ImGuiIO& io = ImGui::GetIO();
            io.AddMousePosEvent(seq_geom.content_start.x + 12.0f,
                                seq_geom.content_start.y + seq_geom.frame_h * 0.5f);
            render_seq();
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
            render_seq();
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
            render_seq();
        }
        const ImGuiStyle& st = ImGui::GetStyle();
        const float row0_y = seq_geom.content_start.y + seq_geom.frame_h + st.ItemSpacing.y + seq_geom.frame_h * 0.5f;
        const float label_w = ImGui::CalcTextSize("[0]").x;
        const ImVec2 inline_x_center(
                seq_geom.content_start.x + st.IndentSpacing + label_w + st.ItemSpacing.x + 16.0f,
                row0_y);
        const double before_seq_x = probe->GetVecVec3d()[0].x();
        DragHorizontally(inline_x_center, 5.0f, 5.0f, render_seq);
        const double after_seq_x = probe->GetVecVec3d()[0].x();
        EXPECT_GT(after_seq_x, before_seq_x + 0.05);
        EXPECT_GT(std::abs(after_seq_x - std::round(after_seq_x * 1000.0) / 1000.0), 1e-4)
                << "Inline sequence Vector3d drag must preserve precision beyond %.3f.";
        Object::Delete(seq_vec3_ed);
    }

    Object::Delete(editor);
    Object::Delete(tree);
}

TEST(TestEditorInteractions, S47d2cEditPersistenceUndoRedoGestureMergingProvenanceAndSaveReload) {
    using namespace gobot;

    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    ResourceSaver::AddResourceFormatSaver(scene_saver, true);

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_s47d2c_inspector_persistence_test";
    std::error_code ec;
    std::filesystem::remove_all(project_dir, ec);
    std::filesystem::create_directories(project_dir, ec);
    ASSERT_FALSE(ec);

    struct ScopedCleanup {
        std::filesystem::path dir;
        Ref<ResourceFormatSaverScene> saver;
        Ref<ResourceFormatLoaderScene> loader;
        ~ScopedCleanup() {
            if (loader.IsValid()) ResourceLoader::RemoveResourceFormatLoader(loader);
            if (saver.IsValid()) ResourceSaver::RemoveResourceFormatSaver(saver);
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{project_dir, scene_saver, scene_loader};

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    InitHeadlessImGuiOnCurrentContext();
    auto* context = editor->GetEngineContext();
    Node* world = editor->GetEditedSceneRoot();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(world, nullptr);

    auto* node_a = Object::New<S47d2cMathPrecisionProbeNode>();
    node_a->SetName("ProbeA");
    world->AddChild(node_a);

    auto* node_b = Object::New<S47d2cMathPrecisionProbeNode>();
    node_b->SetName("ProbeB");
    world->AddChild(node_b);

    context->MarkSceneClean();

    // 1. Default provenance & multi-select equivalence for Transform / Quaternion / Matrix types
    //    (previously broken because Eigen::Transform & Eigen::Quaternion lack RTTR operator==).
    {
        Variant va(node_a);
        Variant vb(node_b);
        VariantCache ca(va);
        VariantCache cb(vb);

        for (const char* prop_name : {"aff3d", "iso3d", "proj3d", "quatd", "mat3d"}) {
            PropertyDataModel single_model(ca, ca.type.get_property(prop_name));
            EXPECT_EQ(single_model.GetProvenanceInfo().provenance, PropertyProvenance::ClassDefault) << prop_name;

            PropertyDataModel multi_model({&ca, &cb}, ca.type.get_property(prop_name));
            EXPECT_FALSE(multi_model.HasMixedValues()) << prop_name;
        }

        // Exact no-op write on Affine3d / Quaterniond must not dirty scene or push Undo command.
        PropertyDataModel aff_model(ca, ca.type.get_property("aff3d"));
        ASSERT_TRUE(aff_model.SetValue(Variant(Affine3d(Affine3d::Identity())), false, 0));
        PropertyDataModel quat_model(ca, ca.type.get_property("quatd"));
        ASSERT_TRUE(quat_model.SetValue(Variant(Quaterniond(Quaterniond::Identity())), false, 0));
        EXPECT_FALSE(context->CanUndoSceneCommand());
        EXPECT_FALSE(editor->IsSceneDirty());

        // Sub-1e-6 double change on Affine3d marks ModifiedFromDefault and ResetToDefault restores Identity.
        Affine3d perturbed = Affine3d::Identity();
        perturbed(0, 0) = 1.0 + 1.0e-7;
        ASSERT_TRUE(aff_model.SetValue(Variant(perturbed), false, 0));
        EXPECT_EQ(aff_model.GetProvenanceInfo().provenance, PropertyProvenance::ModifiedFromDefault);
        ASSERT_TRUE(aff_model.ResetToDefault());
        EXPECT_TRUE(node_a->GetAff3d().matrix().isApprox(Affine3d::Identity().matrix(), 1e-12));

        // Vector3d component mixed detection respects double precision (1e-7 diff is mixed).
        node_b->SetVec3d(Vector3d(0.123456789 + 1.0e-7, 2.0, 3.0));
        PropertyDataModel vec_multi({&ca, &cb}, ca.type.get_property("vec3d"));
        EXPECT_TRUE(vec_multi.HasMixedVectorComponent(0));
        EXPECT_FALSE(vec_multi.HasMixedVectorComponent(1));
        EXPECT_FALSE(vec_multi.HasMixedVectorComponent(2));
        node_b->SetVec3d(node_a->GetVec3d());
    }

    // 2. Container double sub-1e-6 edit persistence (previously silently dropped by VariantValuesEqual -> 1e-6).
    context->MarkSceneClean();
    {
        Variant va(node_a);
        VariantCache ca(va);

        PropertyDataModel seq_prop(ca, ca.type.get_property("vec_doubles"));
        SequenceContainerDataModel seq_model(&seq_prop);
        ASSERT_TRUE(seq_model.SetElementValue(0, Variant(1.0 + 1.0e-8), false, 0));
        EXPECT_DOUBLE_EQ(node_a->GetVecDoubles()[0], 1.0 + 1.0e-8);
        ASSERT_TRUE(context->CanUndoSceneCommand());
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetVecDoubles()[0], 1.0);
        ASSERT_TRUE(context->RedoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetVecDoubles()[0], 1.0 + 1.0e-8);

        PropertyDataModel map_prop(ca, ca.type.get_property("map_doubles"));
        AssociativeContainerDataModel map_model(&map_prop);
        ASSERT_TRUE(map_model.SetEntryValue(Variant(std::string("k")), Variant(1.0 + 2.0e-8), false, 0));
        EXPECT_DOUBLE_EQ(node_a->GetMapDoubles().at("k"), 1.0 + 2.0e-8);
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetMapDoubles().at("k"), 1.0);
        ASSERT_TRUE(context->RedoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetMapDoubles().at("k"), 1.0 + 2.0e-8);
    }

    // 3. Matrix3d Undo/Redo gesture grouping: multi-frame drag = 1 Undo step; separate cell edit = 2nd Undo step.
    context->MarkSceneClean();
    {
        Variant va(node_a);
        VariantCache ca(va);
        auto* mat3_ed = Object::New<EditorPropertyMatrix3>(
                TypeCategory::Matrix3d,
                std::make_unique<PropertyDataModel>(ca, ca.type.get_property("mat3d")));
        GridGeometry geom;
        auto render = [&]() {
            geom = RenderWindowFrame("Mat3dUndoWin", 540.0f, [&]() { mat3_ed->OnImGuiContent(); });
        };
        render();
        render();

        DragHorizontally(ComputeMatrixCellCenter(geom, 3, 0, 0), 10.0f, 20.0f, render);
        const double after_drag_00 = node_a->GetMat3d()(0, 0);
        EXPECT_GT(after_drag_00, 2.0);
        EXPECT_TRUE(editor->IsSceneDirty());

        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 1, 1), "0.777777777777", render);
        EXPECT_NEAR(node_a->GetMat3d()(1, 1), 0.777777777777, 1e-11);
        EXPECT_TRUE(editor->IsSceneDirty());

        // 1st Undo reverts ONLY cell (1,1); cell (0,0) drag remains intact and scene stays dirty!
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_NEAR(node_a->GetMat3d()(1, 1), 1.0, 1e-12);
        EXPECT_NEAR(node_a->GetMat3d()(0, 0), after_drag_00, 1e-12);
        EXPECT_TRUE(editor->IsSceneDirty());

        // 2nd Undo reverts the entire multi-frame drag on cell (0,0) in one step, restoring clean state!
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_NEAR(node_a->GetMat3d()(0, 0), 1.0, 1e-12);
        EXPECT_FALSE(editor->IsSceneDirty());

        // Redo x2 restores both edits accurately.
        ASSERT_TRUE(context->RedoSceneCommand());
        ASSERT_TRUE(context->RedoSceneCommand());
        EXPECT_NEAR(node_a->GetMat3d()(0, 0), after_drag_00, 1e-12);
        EXPECT_NEAR(node_a->GetMat3d()(1, 1), 0.777777777777, 1e-11);
        Object::Delete(mat3_ed);
    }

    // 4. Multi-target partial read-only baseline on EditorPropertyMatrix2:
    //    locked target 0 stays untouched while writable target 1 is edited from its own baseline.
    {
        node_a->SetLocked(true);
        Matrix2d m2_locked = Matrix2d::Identity();
        node_a->SetMat2d(m2_locked);
        Matrix2d m2_writable = Matrix2d::Identity();
        m2_writable(0, 0) = 3.5;
        node_b->SetMat2d(m2_writable);

        Variant va(node_a);
        Variant vb(node_b);
        VariantCache ca(va);
        VariantCache cb(vb);
        auto* mat2_ed = Object::New<EditorPropertyMatrix2>(
                TypeCategory::Matrix2d,
                std::make_unique<PropertyDataModel>(
                        std::vector<VariantCache*>{&ca, &cb},
                        ca.type.get_property("mat2d")));
        GridGeometry geom;
        auto render = [&]() {
            geom = RenderWindowFrame("Mat2dPartialRoWin", 420.0f, [&]() { mat2_ed->OnImGuiContent(); });
        };
        render();
        render();

        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 2, 1, 0), "-0.444444444444", render);
        EXPECT_TRUE(node_a->GetMat2d().isApprox(m2_locked, 1e-12));
        EXPECT_NEAR(node_b->GetMat2d()(0, 0), 3.5, 1e-12);
        EXPECT_NEAR(node_b->GetMat2d()(1, 0), -0.444444444444, 1e-11);

        node_a->SetLocked(false);
        Object::Delete(mat2_ed);
    }

    // 5. CreateDefaultVariantForType returns finite Identity for fixed Matrix/Transform types.
    for (const Type& t : {
                 Type::get<Matrix2d>(),
                 Type::get<Matrix3d>(),
                 Type::get<Isometry2d>(),
                 Type::get<Isometry3d>(),
                 Type::get<Affine2d>(),
                 Type::get<Affine3d>(),
                 Type::get<Projective2d>(),
                 Type::get<Projective3d>()}) {
        const Variant def = PropertyDataModel::CreateDefaultVariantForType(t);
        ASSERT_TRUE(def.is_valid()) << t.get_name().to_string();
        EXPECT_TRUE(PackedScene::VariantHasOnlyFiniteNumbers(def)) << t.get_name().to_string();
    }

    // 6. Full .jscn Save -> Reload round-trip preserves full double precision across math properties.
    {
        Matrix2d m2;
        m2 << 1.111111111111, 2.222222222222,
              -3.333333333333, 4.444444444444;
        node_a->SetMat2d(m2);

        Affine3d a3 = Affine3d::Identity();
        a3.linear()(0, 0) = 2.718281828459;
        a3.linear()(1, 2) = -0.123456789012;
        a3.translation() << 10.123456789012, -20.234567890123, 30.345678901234;
        node_a->SetAff3d(a3);

        Projective3d p3 = Projective3d::Identity();
        p3.matrix()(0, 2) = 0.456789012345;
        node_a->SetProj3d(p3);

        Ref<PackedScene> packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(world));
        ASSERT_TRUE(ResourceSaver::Save(packed, "res://s47d2c_roundtrip.jscn"));

        Ref<PackedScene> reloaded = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://s47d2c_roundtrip.jscn", "", ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded.IsValid());
        Node* inst_root = reloaded->Instantiate();
        ASSERT_NE(inst_root, nullptr);
        auto* reloaded_a = Object::PointerCastTo<S47d2cMathPrecisionProbeNode>(
                inst_root->GetNodeOrNull(NodePath("ProbeA")));
        ASSERT_NE(reloaded_a, nullptr);

        EXPECT_TRUE(reloaded_a->GetMat2d().isApprox(m2, 1e-12));
        EXPECT_TRUE(reloaded_a->GetMat3d().isApprox(node_a->GetMat3d(), 1e-12));
        EXPECT_TRUE(reloaded_a->GetVecXd().isApprox(node_a->GetVecXd(), 1e-12));
        EXPECT_TRUE(reloaded_a->GetMatXd().isApprox(node_a->GetMatXd(), 1e-12));
        EXPECT_TRUE(reloaded_a->GetAff3d().matrix().isApprox(a3.matrix(), 1e-12));
        EXPECT_TRUE(reloaded_a->GetProj3d().matrix().isApprox(p3.matrix(), 1e-12));
        EXPECT_TRUE(reloaded_a->GetVec3d().isApprox(node_a->GetVec3d(), 1e-12));
        EXPECT_DOUBLE_EQ(reloaded_a->GetScalarD(), node_a->GetScalarD());
        EXPECT_DOUBLE_EQ(reloaded_a->GetVecDoubles()[0], 1.0 + 1.0e-8);
        EXPECT_DOUBLE_EQ(reloaded_a->GetMapDoubles().at("k"), 1.0 + 2.0e-8);

        Object::Delete(inst_root);
    }

    Object::Delete(editor);
    Object::Delete(tree);
}

TEST(TestEditorInteractions, S47d2cMultiTargetPerCellEditDynamicMismatchUndoDragAndSaveReload) {
    using namespace gobot;

    auto scene_loader = MakeRef<ResourceFormatLoaderScene>();
    auto scene_saver = MakeRef<ResourceFormatSaverScene>();
    ResourceLoader::AddResourceFormatLoader(scene_loader, true);
    ResourceSaver::AddResourceFormatSaver(scene_saver, true);

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_s47d2c_multiselect_per_cell_test";
    std::error_code ec;
    std::filesystem::remove_all(project_dir, ec);
    std::filesystem::create_directories(project_dir, ec);
    ASSERT_FALSE(ec);

    struct ScopedCleanup {
        std::filesystem::path dir;
        Ref<ResourceFormatSaverScene> saver;
        Ref<ResourceFormatLoaderScene> loader;
        ~ScopedCleanup() {
            if (loader.IsValid()) ResourceLoader::RemoveResourceFormatLoader(loader);
            if (saver.IsValid()) ResourceSaver::RemoveResourceFormatSaver(saver);
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{project_dir, scene_saver, scene_loader};

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    InitHeadlessImGuiOnCurrentContext();
    auto* context = editor->GetEngineContext();
    Node* world = editor->GetEditedSceneRoot();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(world, nullptr);

    auto* node_a = Object::New<S47d2cMathPrecisionProbeNode>();
    node_a->SetName("MultiA");
    world->AddChild(node_a);

    auto* node_b = Object::New<S47d2cMathPrecisionProbeNode>();
    node_b->SetName("MultiB");
    world->AddChild(node_b);

    auto* node_locked = Object::New<S47d2cMathPrecisionProbeNode>();
    node_locked->SetName("MultiLocked");
    node_locked->SetLocked(true);
    world->AddChild(node_locked);

    Variant va(node_a);
    Variant vb(node_b);
    Variant vc(node_locked);
    VariantCache ca(va);
    VariantCache cb(vb);
    VariantCache cc(vc);

    auto make_multi_model = [&](const std::vector<VariantCache*>& targets, const char* prop_name) {
        const Property prop = ca.type.get_property(prop_name);
        EXPECT_TRUE(prop.is_valid()) << prop_name;
        return std::make_unique<PropertyDataModel>(targets, prop);
    };

    // 1. Matrix2d: two writable targets with distinct initial values (exact R1 P1 counterexample)
    //    + continuous drag merging + separate cell Undo/Redo + partial read-only preservation.
    {
        Matrix2d m2_a;
        m2_a << 1.0, 1.25,
                0.0, 1.5;
        Matrix2d m2_b;
        m2_b << 3.5, 4.25,
                0.0, 5.5;
        Matrix2d m2_locked;
        m2_locked << 9.0, 8.0,
                     7.0, 6.0;
        node_a->SetMat2d(m2_a);
        node_b->SetMat2d(m2_b);
        node_locked->SetMat2d(m2_locked);

        context->MarkSceneClean();
        auto* ed = Object::New<EditorPropertyMatrix2>(
                TypeCategory::Matrix2d,
                make_multi_model({&cc, &ca, &cb}, "mat2d"));
        PropertyDataModel* model = ed->GetPropertyDataModel();
        EXPECT_TRUE(model->HasMixedMatrixCell(0, 0));
        EXPECT_TRUE(model->HasMixedMatrixCell(1, 0));
        auto ab_only_model = make_multi_model({&ca, &cb}, "mat2d");
        EXPECT_TRUE(ab_only_model->HasMixedMatrixCell(0, 0));
        EXPECT_FALSE(ab_only_model->HasMixedMatrixCell(1, 0));

        GridGeometry geom;
        auto render = [&]() {
            geom = RenderWindowFrame("MultiMat2dWin", 420.0f, [&]() { ed->OnImGuiContent(); });
        };
        render();
        render();

        // Ctrl+Click edit on (1,0): both writable targets update (1,0), while every unedited cell stays distinct
        // and the read-only target stays completely untouched.
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 2, 1, 0), "-0.444444444444", render);
        EXPECT_NEAR(node_a->GetMat2d()(0, 0), 1.0, 1e-12);
        EXPECT_NEAR(node_a->GetMat2d()(0, 1), 1.25, 1e-12);
        EXPECT_NEAR(node_a->GetMat2d()(1, 0), -0.444444444444, 1e-11);
        EXPECT_NEAR(node_a->GetMat2d()(1, 1), 1.5, 1e-12);
        EXPECT_NEAR(node_b->GetMat2d()(0, 0), 3.5, 1e-12) << "Unedited B(0,0) must not be overwritten by A(0,0).";
        EXPECT_NEAR(node_b->GetMat2d()(0, 1), 4.25, 1e-12);
        EXPECT_NEAR(node_b->GetMat2d()(1, 0), -0.444444444444, 1e-11);
        EXPECT_NEAR(node_b->GetMat2d()(1, 1), 5.5, 1e-12);
        EXPECT_TRUE(node_locked->GetMat2d().isApprox(m2_locked, 1e-12));

        // Continuous multi-frame drag on (0,0) must merge into ONE Undo step across both writable nodes.
        DragHorizontally(ComputeMatrixCellCenter(geom, 2, 0, 0), 10.0f, 20.0f, render);
        const double dragged_00 = node_a->GetMat2d()(0, 0);
        EXPECT_GT(dragged_00, 2.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(0, 0), dragged_00);
        EXPECT_NEAR(node_b->GetMat2d()(0, 1), 4.25, 1e-12);
        EXPECT_NEAR(node_b->GetMat2d()(1, 1), 5.5, 1e-12);
        EXPECT_TRUE(node_locked->GetMat2d().isApprox(m2_locked, 1e-12));

        // Undo #1 reverts the entire multi-frame drag on (0,0) back to distinct A=1.0 and B=3.5!
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_NEAR(node_a->GetMat2d()(0, 0), 1.0, 1e-12);
        EXPECT_NEAR(node_b->GetMat2d()(0, 0), 3.5, 1e-12);
        EXPECT_NEAR(node_a->GetMat2d()(1, 0), -0.444444444444, 1e-11);
        EXPECT_NEAR(node_b->GetMat2d()(1, 0), -0.444444444444, 1e-11);
        EXPECT_TRUE(editor->IsSceneDirty());

        // Undo #2 reverts the (1,0) edit back to clean state!
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_TRUE(node_a->GetMat2d().isApprox(m2_a, 1e-12));
        EXPECT_TRUE(node_b->GetMat2d().isApprox(m2_b, 1e-12));
        EXPECT_FALSE(editor->IsSceneDirty());

        // Redo x2 restores both edits accurately.
        ASSERT_TRUE(context->RedoSceneCommand());
        ASSERT_TRUE(context->RedoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(0, 0), dragged_00);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(0, 0), dragged_00);
        EXPECT_NEAR(node_a->GetMat2d()(1, 0), -0.444444444444, 1e-11);
        EXPECT_NEAR(node_b->GetMat2d()(1, 0), -0.444444444444, 1e-11);
        EXPECT_NEAR(node_a->GetMat2d()(1, 1), 1.5, 1e-12);
        EXPECT_NEAR(node_b->GetMat2d()(1, 1), 5.5, 1e-12);
        EXPECT_TRUE(node_locked->GetMat2d().isApprox(m2_locked, 1e-12));

        // Integer Matrix2i per-cell update & overflow guard.
        Matrix2i m2i_a;
        m2i_a << 1, 2, 3, 4;
        Matrix2i m2i_b;
        m2i_b << 10, 20, 30, 40;
        node_a->SetMat2i(m2i_a);
        node_b->SetMat2i(m2i_b);
        auto m2i_model = make_multi_model({&ca, &cb}, "mat2i");
        EXPECT_FALSE(m2i_model->SetMatrixCell(0, 1, 1.0e30, false, 0));
        EXPECT_EQ(node_a->GetMat2i(), m2i_a);
        EXPECT_EQ(node_b->GetMat2i(), m2i_b);
        ASSERT_TRUE(m2i_model->SetMatrixCell(0, 1, -7.0, false, 0));
        EXPECT_EQ(node_a->GetMat2i()(0, 0), 1);
        EXPECT_EQ(node_a->GetMat2i()(0, 1), -7);
        EXPECT_EQ(node_b->GetMat2i()(0, 0), 10);
        EXPECT_EQ(node_b->GetMat2i()(0, 1), -7);
        EXPECT_EQ(node_b->GetMat2i()(1, 1), 40);

        Object::Delete(ed);
    }

    // 2. Matrix3d: two writable targets with distinct 3x3 values.
    {
        Matrix3d m3_a;
        m3_a << 1.0, 2.0, 3.0,
                4.0, 5.0, 6.0,
                7.0, 8.0, 9.0;
        Matrix3d m3_b;
        m3_b << 11.0, 12.0, 13.0,
                14.0, 15.0, 16.0,
                17.0, 18.0, 19.0;
        node_a->SetMat3d(m3_a);
        node_b->SetMat3d(m3_b);

        auto* ed = Object::New<EditorPropertyMatrix3>(
                TypeCategory::Matrix3d,
                make_multi_model({&ca, &cb}, "mat3d"));
        PropertyDataModel* model = ed->GetPropertyDataModel();
        EXPECT_TRUE(model->HasMixedMatrixCell(0, 2));

        GridGeometry geom;
        auto render = [&]() {
            geom = RenderWindowFrame("MultiMat3dWin", 540.0f, [&]() { ed->OnImGuiContent(); });
        };
        render();
        render();

        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 0, 2), "0.123456789012", render);
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom, 3, 2, 0), "-0.987654321098", render);
        EXPECT_FALSE(model->HasMixedMatrixCell(0, 2));
        EXPECT_TRUE(model->HasMixedMatrixCell(0, 0));

        Matrix3d expected_a = m3_a;
        expected_a(0, 2) = 0.123456789012;
        expected_a(2, 0) = -0.987654321098;
        Matrix3d expected_b = m3_b;
        expected_b(0, 2) = 0.123456789012;
        expected_b(2, 0) = -0.987654321098;
        EXPECT_TRUE(node_a->GetMat3d().isApprox(expected_a, 1e-11));
        EXPECT_TRUE(node_b->GetMat3d().isApprox(expected_b, 1e-11));

        ASSERT_TRUE(context->UndoSceneCommand());
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_TRUE(node_a->GetMat3d().isApprox(m3_a, 1e-12));
        EXPECT_TRUE(node_b->GetMat3d().isApprox(m3_b, 1e-12));
        ASSERT_TRUE(context->RedoSceneCommand());
        ASSERT_TRUE(context->RedoSceneCommand());
        EXPECT_TRUE(node_a->GetMat3d().isApprox(expected_a, 1e-11));
        EXPECT_TRUE(node_b->GetMat3d().isApprox(expected_b, 1e-11));

        Object::Delete(ed);
    }

    // 3. Transform2 (Affine2d) & Transform3 (Affine3d, Isometry3d, Projective3d, Affine3f):
    //    editing a linear cell MUST preserve each target's independent translation and unedited components!
    {
        Affine2d a2_a = Affine2d::Identity();
        a2_a.linear() << 1.5, 0.25,
                         -0.35, 2.25;
        a2_a.translation() << 10.5, -20.25;
        Affine2d a2_b = Affine2d::Identity();
        a2_b.linear() << 3.25, -0.75,
                         0.45, 4.75;
        a2_b.translation() << -100.125, 250.625;
        node_a->SetAff2d(a2_a);
        node_b->SetAff2d(a2_b);

        auto* ed2 = Object::New<EditorPropertyTransform2>(
                TypeCategory::Affine2d,
                make_multi_model({&ca, &cb}, "aff2d"));
        GridGeometry geom2;
        auto render2 = [&]() {
            geom2 = RenderWindowFrame("MultiAff2dWin", 420.0f, [&]() { ed2->OnImGuiContent(); });
        };
        render2();
        render2();

        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom2, 2, 1, 0), "-0.654321098765", render2);
        EXPECT_NEAR(node_a->GetAff2d()(0, 0), 1.5, 1e-12);
        EXPECT_NEAR(node_a->GetAff2d()(0, 1), 0.25, 1e-12);
        EXPECT_NEAR(node_a->GetAff2d()(1, 0), -0.654321098765, 1e-11);
        EXPECT_NEAR(node_a->GetAff2d()(1, 1), 2.25, 1e-12);
        EXPECT_TRUE(node_a->GetAff2d().translation().isApprox(Vector2d(10.5, -20.25), 1e-12));

        EXPECT_NEAR(node_b->GetAff2d()(0, 0), 3.25, 1e-12);
        EXPECT_NEAR(node_b->GetAff2d()(0, 1), -0.75, 1e-12);
        EXPECT_NEAR(node_b->GetAff2d()(1, 0), -0.654321098765, 1e-11);
        EXPECT_NEAR(node_b->GetAff2d()(1, 1), 4.75, 1e-12);
        EXPECT_TRUE(node_b->GetAff2d().translation().isApprox(Vector2d(-100.125, 250.625), 1e-12))
                << "Transform2 multi-edit must preserve each target's independent translation.";

        // Out-of-linear-block indices must be rejected cleanly.
        EXPECT_FALSE(ed2->GetPropertyDataModel()->SetMatrixCell(0, 2, 999.0, false, 0));
        EXPECT_FALSE(ed2->GetPropertyDataModel()->SetMatrixCell(2, 0, 999.0, false, 0));
        EXPECT_TRUE(node_a->GetAff2d().translation().isApprox(Vector2d(10.5, -20.25), 1e-12));
        EXPECT_TRUE(node_b->GetAff2d().translation().isApprox(Vector2d(-100.125, 250.625), 1e-12));
        Object::Delete(ed2);

        Affine3d a3_a = Affine3d::Identity();
        a3_a.linear() << 1.25, 0.1, 0.2,
                         -0.3, 1.75, 0.4,
                         0.5, -0.6, 2.25;
        a3_a.translation() << 11.125, -22.25, 33.5;

        Affine3d a3_b = Affine3d::Identity();
        a3_b.linear() << 3.5, -0.8, 0.9,
                         0.7, 4.25, -0.5,
                         -0.4, 0.3, 5.75;
        a3_b.translation() << -44.75, 55.875, -66.125;

        Affine3d a3_locked = Affine3d::Identity();
        a3_locked.translation() << 777.0, 888.0, 999.0;
        node_a->SetAff3d(a3_a);
        node_b->SetAff3d(a3_b);
        node_locked->SetAff3d(a3_locked);

        context->MarkSceneClean();
        auto* ed3 = Object::New<EditorPropertyTransform3>(
                TypeCategory::Affine3d,
                make_multi_model({&cc, &ca, &cb}, "aff3d"));
        GridGeometry geom3;
        auto render3 = [&]() {
            geom3 = RenderWindowFrame("MultiAff3dWin", 540.0f, [&]() { ed3->OnImGuiContent(); });
        };
        render3();
        render3();

        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom3, 3, 1, 1), "2.718281828459", render3);
        EXPECT_NEAR(node_a->GetAff3d()(1, 1), 2.718281828459, 1e-11);
        EXPECT_NEAR(node_a->GetAff3d()(0, 0), 1.25, 1e-12);
        EXPECT_NEAR(node_a->GetAff3d()(2, 2), 2.25, 1e-12);
        EXPECT_TRUE(node_a->GetAff3d().translation().isApprox(Vector3d(11.125, -22.25, 33.5), 1e-12));

        EXPECT_NEAR(node_b->GetAff3d()(1, 1), 2.718281828459, 1e-11);
        EXPECT_NEAR(node_b->GetAff3d()(0, 0), 3.5, 1e-12);
        EXPECT_NEAR(node_b->GetAff3d()(2, 2), 5.75, 1e-12);
        EXPECT_TRUE(node_b->GetAff3d().translation().isApprox(Vector3d(-44.75, 55.875, -66.125), 1e-12))
                << "Transform3 multi-edit must preserve each target's independent translation.";
        EXPECT_TRUE(node_locked->GetAff3d().matrix().isApprox(a3_locked.matrix(), 1e-12));

        // Continuous drag on (0,0) merges into 1 Undo step while keeping translations untouched.
        DragHorizontally(ComputeMatrixCellCenter(geom3, 3, 0, 0), 10.0f, 20.0f, render3);
        const double dragged_aff00 = node_a->GetAff3d()(0, 0);
        EXPECT_DOUBLE_EQ(node_b->GetAff3d()(0, 0), dragged_aff00);
        EXPECT_TRUE(node_a->GetAff3d().translation().isApprox(Vector3d(11.125, -22.25, 33.5), 1e-12));
        EXPECT_TRUE(node_b->GetAff3d().translation().isApprox(Vector3d(-44.75, 55.875, -66.125), 1e-12));

        // Undo #1 restores distinct A(0,0)=1.25 and B(0,0)=3.5 in one step.
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_NEAR(node_a->GetAff3d()(0, 0), 1.25, 1e-12);
        EXPECT_NEAR(node_b->GetAff3d()(0, 0), 3.5, 1e-12);
        EXPECT_NEAR(node_a->GetAff3d()(1, 1), 2.718281828459, 1e-11);
        EXPECT_NEAR(node_b->GetAff3d()(1, 1), 2.718281828459, 1e-11);
        ASSERT_TRUE(context->RedoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetAff3d()(0, 0), dragged_aff00);
        EXPECT_DOUBLE_EQ(node_b->GetAff3d()(0, 0), dragged_aff00);

        // Out-of-linear-block indices rejected cleanly.
        EXPECT_FALSE(ed3->GetPropertyDataModel()->SetMatrixCell(0, 3, 999.0, false, 0));
        EXPECT_FALSE(ed3->GetPropertyDataModel()->SetMatrixCell(3, 0, 999.0, false, 0));
        Object::Delete(ed3);

        // Projective3d preserves independent translation AND projective bottom row across targets.
        Projective3d p3_a = Projective3d::Identity();
        p3_a.matrix()(0, 1) = 0.11;
        p3_a.matrix()(0, 3) = 5.25;
        p3_a.matrix()(3, 0) = 0.01;
        Projective3d p3_b = Projective3d::Identity();
        p3_b.matrix()(0, 1) = 0.99;
        p3_b.matrix()(0, 3) = -15.75;
        p3_b.matrix()(3, 0) = -0.02;
        node_a->SetProj3d(p3_a);
        node_b->SetProj3d(p3_b);

        auto* ed_p3 = Object::New<EditorPropertyTransform3>(
                TypeCategory::Projective3d,
                make_multi_model({&ca, &cb}, "proj3d"));
        GridGeometry geom_p3;
        auto render_p3 = [&]() {
            geom_p3 = RenderWindowFrame("MultiProj3dWin", 540.0f, [&]() { ed_p3->OnImGuiContent(); });
        };
        render_p3();
        render_p3();
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom_p3, 3, 0, 2), "0.314159265358", render_p3);
        EXPECT_NEAR(node_a->GetProj3d().matrix()(0, 1), 0.11, 1e-12);
        EXPECT_NEAR(node_a->GetProj3d().matrix()(0, 2), 0.314159265358, 1e-11);
        EXPECT_NEAR(node_a->GetProj3d().matrix()(0, 3), 5.25, 1e-12);
        EXPECT_NEAR(node_a->GetProj3d().matrix()(3, 0), 0.01, 1e-12);
        EXPECT_NEAR(node_b->GetProj3d().matrix()(0, 1), 0.99, 1e-12);
        EXPECT_NEAR(node_b->GetProj3d().matrix()(0, 2), 0.314159265358, 1e-11);
        EXPECT_NEAR(node_b->GetProj3d().matrix()(0, 3), -15.75, 1e-12);
        EXPECT_NEAR(node_b->GetProj3d().matrix()(3, 0), -0.02, 1e-12);
        Object::Delete(ed_p3);

        // Isometry3d clamps linear entry to [-1,1] while keeping each target's independent translation.
        Isometry3d iso_a = Isometry3d::Identity();
        iso_a.translation() << 1.0, 2.0, 3.0;
        Isometry3d iso_b = Isometry3d::Identity();
        iso_b.translation() << -7.0, -8.0, -9.0;
        iso_b(1, 0) = -0.25;
        node_a->SetIso3d(iso_a);
        node_b->SetIso3d(iso_b);
        auto* ed_iso = Object::New<EditorPropertyTransform3>(
                TypeCategory::Isometry3d,
                make_multi_model({&ca, &cb}, "iso3d"));
        GridGeometry geom_iso;
        auto render_iso = [&]() {
            geom_iso = RenderWindowFrame("MultiIso3dWin", 540.0f, [&]() { ed_iso->OnImGuiContent(); });
        };
        render_iso();
        render_iso();
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom_iso, 3, 1, 1), "0.875", render_iso);
        EXPECT_NEAR(node_a->GetIso3d()(1, 0), 0.0, 1e-12);
        EXPECT_NEAR(node_a->GetIso3d()(1, 1), 0.875, 1e-12);
        EXPECT_TRUE(node_a->GetIso3d().translation().isApprox(Vector3d(1.0, 2.0, 3.0), 1e-12));
        EXPECT_NEAR(node_b->GetIso3d()(1, 0), -0.25, 1e-12);
        EXPECT_NEAR(node_b->GetIso3d()(1, 1), 0.875, 1e-12);
        EXPECT_TRUE(node_b->GetIso3d().translation().isApprox(Vector3d(-7.0, -8.0, -9.0), 1e-12));
        Object::Delete(ed_iso);

        // Affine3f (float): preserves independent translations & rejects float overflow cleanly.
        Affine3f a3f_a = Affine3f::Identity();
        a3f_a.linear()(0, 0) = 1.5f;
        a3f_a.translation() << 2.5f, -3.5f, 4.5f;
        Affine3f a3f_b = Affine3f::Identity();
        a3f_b.linear()(0, 0) = 3.5f;
        a3f_b.translation() << -12.5f, 13.5f, -14.5f;
        node_a->SetAff3f(a3f_a);
        node_b->SetAff3f(a3f_b);
        auto aff3f_model = make_multi_model({&ca, &cb}, "aff3f");
        EXPECT_FALSE(aff3f_model->SetMatrixCell(1, 1, 1.0e40, false, 0));
        EXPECT_TRUE(node_a->GetAff3f().matrix().isApprox(a3f_a.matrix(), 1e-6f));
        EXPECT_TRUE(node_b->GetAff3f().matrix().isApprox(a3f_b.matrix(), 1e-6f));
        ASSERT_TRUE(aff3f_model->SetMatrixCell(1, 1, 2.25, false, 0));
        EXPECT_NEAR(node_a->GetAff3f()(0, 0), 1.5f, 1e-6f);
        EXPECT_NEAR(node_a->GetAff3f()(1, 1), 2.25f, 1e-6f);
        EXPECT_TRUE(node_a->GetAff3f().translation().isApprox(Vector3f(2.5f, -3.5f, 4.5f), 1e-6f));
        EXPECT_NEAR(node_b->GetAff3f()(0, 0), 3.5f, 1e-6f);
        EXPECT_NEAR(node_b->GetAff3f()(1, 1), 2.25f, 1e-6f);
        EXPECT_TRUE(node_b->GetAff3f().translation().isApprox(Vector3f(-12.5f, 13.5f, -14.5f), 1e-6f));
    }

    // 4. VectorXd: compatible per-element multi-edit + partial read-only different-size target
    //    + incompatible writable size rejection (zero partial writes).
    {
        VectorXd va_vec(3);
        va_vec << 1.1, 2.2, 3.3;
        VectorXd vb_vec(3);
        vb_vec << 10.1, 20.2, 30.3;
        VectorXd vc_vec(5);
        vc_vec << 100.0, 200.0, 300.0, 400.0, 500.0;
        node_a->SetVecXd(va_vec);
        node_b->SetVecXd(vb_vec);
        node_locked->SetVecXd(vc_vec);

        context->MarkSceneClean();
        auto* ed = Object::New<EditorPropertyVectorX>(
                TypeCategory::VectorXd,
                make_multi_model({&cc, &ca, &cb}, "vecxd"));
        // Read-only target has different size (5), writable targets match (3) -> allowed!
        EXPECT_FALSE(ed->GetPropertyDataModel()->HasIncompatibleDynamicMathDimensions());

        GridGeometry geom;
        auto render = [&]() {
            geom = RenderWindowFrame("MultiVecXdWin", 420.0f, [&]() { ed->OnImGuiContent(); });
        };
        render();
        render();

        const float btn_w = geom.frame_h + 3.0f;
        const ImVec2 row0_center(
                geom.content_start.x + btn_w + (geom.avail_x - btn_w) * 0.5f,
                geom.content_start.y + geom.frame_h * 0.5f);
        const ImVec2 row1_center(
                row0_center.x,
                geom.content_start.y + (geom.frame_h + geom.inner_spacing.y) + geom.frame_h * 0.5f);

        CtrlClickAndTypeValue(row1_center, "-0.555555555555", render);
        EXPECT_NEAR(node_a->GetVecXd()[0], 1.1, 1e-12);
        EXPECT_NEAR(node_a->GetVecXd()[1], -0.555555555555, 1e-11);
        EXPECT_NEAR(node_a->GetVecXd()[2], 3.3, 1e-12);
        EXPECT_NEAR(node_b->GetVecXd()[0], 10.1, 1e-12);
        EXPECT_NEAR(node_b->GetVecXd()[1], -0.555555555555, 1e-11);
        EXPECT_NEAR(node_b->GetVecXd()[2], 30.3, 1e-12);
        EXPECT_TRUE(node_locked->GetVecXd().isApprox(vc_vec, 1e-12));

        DragHorizontally(row0_center, 8.0f, 16.0f, render);
        const double dragged_v0 = node_a->GetVecXd()[0];
        EXPECT_DOUBLE_EQ(node_b->GetVecXd()[0], dragged_v0);
        EXPECT_NEAR(node_b->GetVecXd()[2], 30.3, 1e-12);

        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_NEAR(node_a->GetVecXd()[0], 1.1, 1e-12);
        EXPECT_NEAR(node_b->GetVecXd()[0], 10.1, 1e-12);
        ASSERT_TRUE(context->RedoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetVecXd()[0], dragged_v0);
        EXPECT_DOUBLE_EQ(node_b->GetVecXd()[0], dragged_v0);
        Object::Delete(ed);

        // Incompatible writable VectorXd sizes (3 vs 2, and 0 vs 3): atomic reject, zero partial writes.
        VectorXd va_keep = node_a->GetVecXd();
        VectorXd vb_short(2);
        vb_short << 77.0, 88.0;
        node_b->SetVecXd(vb_short);
        context->MarkSceneClean();
        const std::size_t ver_before_vec_reject = context->GetSceneCommandVersion();

        auto* bad_ed = Object::New<EditorPropertyVectorX>(
                TypeCategory::VectorXd,
                make_multi_model({&ca, &cb}, "vecxd"));
        PropertyDataModel* bad_model = bad_ed->GetPropertyDataModel();
        EXPECT_TRUE(bad_model->HasIncompatibleDynamicMathDimensions());
        EXPECT_TRUE(bad_model->HasMixedVectorComponent(0));
        EXPECT_FALSE(bad_model->SetVectorComponent(0, 99.0, false, 0));
        EXPECT_FALSE(bad_model->SetVectorComponent(2, 99.0, false, 0));
        // Rendering & clicking UI under incompatible sizes must stay safe and make zero edits.
        RenderWindowFrame("MultiVecXdBadWin", 420.0f, [&]() { bad_ed->OnImGuiContent(); });
        EXPECT_TRUE(node_a->GetVecXd().isApprox(va_keep, 1e-12));
        EXPECT_TRUE(node_b->GetVecXd().isApprox(vb_short, 1e-12));
        EXPECT_EQ(context->GetSceneCommandVersion(), ver_before_vec_reject);
        EXPECT_FALSE(editor->IsSceneDirty());

        // Empty (0) vs non-empty (3) must also be rejected cleanly.
        node_b->SetVecXd(VectorXd());
        EXPECT_TRUE(bad_model->HasIncompatibleDynamicMathDimensions());
        EXPECT_FALSE(bad_model->SetVectorComponent(0, 1.0, false, 0));
        EXPECT_TRUE(node_a->GetVecXd().isApprox(va_keep, 1e-12));
        EXPECT_EQ(node_b->GetVecXd().size(), 0);
        Object::Delete(bad_ed);

        // Restore compatible size for save/reload check below.
        VectorXd vb_restored(3);
        vb_restored << dragged_v0, -0.555555555555, 30.3;
        node_b->SetVecXd(vb_restored);
    }

    // 5. MatrixXd: compatible per-cell multi-edit + partial read-only different-shape target
    //    + continuous drag merging + incompatible writable shape rejection (zero partial writes).
    {
        MatrixXd mx_a(2, 3);
        mx_a << 1.0, 2.0, 3.0,
                4.0, 5.0, 6.0;
        MatrixXd mx_b(2, 3);
        mx_b << 10.0, 20.0, 30.0,
                40.0, 50.0, 60.0;
        MatrixXd mx_locked = MatrixXd::Constant(4, 4, 99.0);
        node_a->SetMatXd(mx_a);
        node_b->SetMatXd(mx_b);
        node_locked->SetMatXd(mx_locked);

        context->MarkSceneClean();
        auto* ed = Object::New<EditorPropertyMatrixX>(
                TypeCategory::MatrixXd,
                make_multi_model({&cc, &ca, &cb}, "matxd"));
        EXPECT_FALSE(ed->GetPropertyDataModel()->HasIncompatibleDynamicMathDimensions());

        ImVec2 cell_1_2_center{0.0f, 0.0f};
        ImVec2 cell_0_1_center{0.0f, 0.0f};
        auto render = [&]() {
            RenderWindowFrame("MultiMatXdWin", 540.0f, [&]() {
                const ImVec2 table_start = ImGui::GetCursorScreenPos();
                const float avail_x = ImGui::GetContentRegionAvail().x;
                ed->OnImGuiContent();
                const ImVec2 table_end = ImGui::GetCursorScreenPos();
                const float row_h = (table_end.y - table_start.y) / 3.0f;
                const float data_col_w = (avail_x - 40.0f) / 3.0f;
                cell_0_1_center = ImVec2(
                        table_start.x + 40.0f + data_col_w * 1.5f,
                        table_start.y + row_h * 1.5f);
                cell_1_2_center = ImVec2(
                        table_start.x + 40.0f + data_col_w * 2.5f,
                        table_start.y + row_h * 2.5f);
            });
        };
        render();
        render();

        CtrlClickAndTypeValue(cell_1_2_center, "0.876543210987", render);
        EXPECT_NEAR(node_a->GetMatXd()(0, 0), 1.0, 1e-12);
        EXPECT_NEAR(node_a->GetMatXd()(1, 2), 0.876543210987, 1e-11);
        EXPECT_NEAR(node_b->GetMatXd()(0, 0), 10.0, 1e-12);
        EXPECT_NEAR(node_b->GetMatXd()(1, 1), 50.0, 1e-12);
        EXPECT_NEAR(node_b->GetMatXd()(1, 2), 0.876543210987, 1e-11);
        EXPECT_TRUE(node_locked->GetMatXd().isApprox(mx_locked, 1e-12));

        DragHorizontally(cell_0_1_center, 8.0f, 16.0f, render);
        const double dragged_mx01 = node_a->GetMatXd()(0, 1);
        EXPECT_DOUBLE_EQ(node_b->GetMatXd()(0, 1), dragged_mx01);
        EXPECT_NEAR(node_b->GetMatXd()(0, 0), 10.0, 1e-12);
        EXPECT_NEAR(node_b->GetMatXd()(1, 2), 0.876543210987, 1e-11);

        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_NEAR(node_a->GetMatXd()(0, 1), 2.0, 1e-12);
        EXPECT_NEAR(node_b->GetMatXd()(0, 1), 20.0, 1e-12);
        ASSERT_TRUE(context->RedoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetMatXd()(0, 1), dragged_mx01);
        EXPECT_DOUBLE_EQ(node_b->GetMatXd()(0, 1), dragged_mx01);
        Object::Delete(ed);

        // Incompatible writable MatrixXd dimensions: 2x3 vs 3x2, 2x3 vs 0x0, and 1 read-only + 2 mismatched writables.
        MatrixXd mx_a_saved = node_a->GetMatXd();
        MatrixXd mx_b_saved = node_b->GetMatXd();

        MatrixXd mx_b_3x2(3, 2);
        mx_b_3x2 << 1.0, 2.0,
                    3.0, 4.0,
                    5.0, 6.0;
        node_b->SetMatXd(mx_b_3x2);
        context->MarkSceneClean();
        const std::size_t ver_before_mat_reject = context->GetSceneCommandVersion();

        auto* bad_ed = Object::New<EditorPropertyMatrixX>(
                TypeCategory::MatrixXd,
                make_multi_model({&cc, &ca, &cb}, "matxd"));
        PropertyDataModel* bad_model = bad_ed->GetPropertyDataModel();
        EXPECT_TRUE(bad_model->HasIncompatibleDynamicMathDimensions());
        EXPECT_TRUE(bad_model->HasMixedMatrixCell(0, 0));
        // Even (0,0) which is in-bounds on both 2x3 and 3x2 must be rejected when shapes differ!
        EXPECT_FALSE(bad_model->SetMatrixCell(0, 0, 123.0, false, 0));
        EXPECT_FALSE(bad_model->SetMatrixCell(0, 2, 123.0, false, 0));
        EXPECT_FALSE(bad_model->SetMatrixCell(2, 0, 123.0, false, 0));
        RenderWindowFrame("MultiMatXdBadWin", 540.0f, [&]() { bad_ed->OnImGuiContent(); });
        EXPECT_TRUE(node_a->GetMatXd().isApprox(mx_a_saved, 1e-12));
        EXPECT_TRUE(node_b->GetMatXd().isApprox(mx_b_3x2, 1e-12));
        EXPECT_TRUE(node_locked->GetMatXd().isApprox(mx_locked, 1e-12));
        EXPECT_EQ(context->GetSceneCommandVersion(), ver_before_mat_reject);
        EXPECT_FALSE(editor->IsSceneDirty());

        // 2x3 vs 0x0 empty matrix must also be rejected cleanly.
        node_b->SetMatXd(MatrixXd());
        EXPECT_TRUE(bad_model->HasIncompatibleDynamicMathDimensions());
        EXPECT_FALSE(bad_model->SetMatrixCell(0, 0, 5.0, false, 0));
        EXPECT_TRUE(node_a->GetMatXd().isApprox(mx_a_saved, 1e-12));
        EXPECT_EQ(node_b->GetMatXd().rows(), 0);
        EXPECT_EQ(node_b->GetMatXd().cols(), 0);
        Object::Delete(bad_ed);

        // Restore compatible MatrixXd values for Save -> Reload round-trip verification.
        node_b->SetMatXd(mx_b_saved);
    }

    // 6. Full .jscn Save -> Reload verifies all multi-selected edits & preserved unedited fields survive round-trip.
    {
        Ref<PackedScene> packed = MakeRef<PackedScene>();
        ASSERT_TRUE(packed->Pack(world));
        ASSERT_TRUE(ResourceSaver::Save(packed, "res://s47d2c_multiselect_roundtrip.jscn"));

        Ref<PackedScene> reloaded = dynamic_pointer_cast<PackedScene>(
                ResourceLoader::Load("res://s47d2c_multiselect_roundtrip.jscn",
                                     "",
                                     ResourceFormatLoader::CacheMode::Ignore));
        ASSERT_TRUE(reloaded.IsValid());
        Node* inst_root = reloaded->Instantiate();
        ASSERT_NE(inst_root, nullptr);
        auto* ra = Object::PointerCastTo<S47d2cMathPrecisionProbeNode>(
                inst_root->GetNodeOrNull(NodePath("MultiA")));
        auto* rb = Object::PointerCastTo<S47d2cMathPrecisionProbeNode>(
                inst_root->GetNodeOrNull(NodePath("MultiB")));
        auto* rc = Object::PointerCastTo<S47d2cMathPrecisionProbeNode>(
                inst_root->GetNodeOrNull(NodePath("MultiLocked")));
        ASSERT_NE(ra, nullptr);
        ASSERT_NE(rb, nullptr);
        ASSERT_NE(rc, nullptr);

        EXPECT_TRUE(ra->GetMat2d().isApprox(node_a->GetMat2d(), 1e-12));
        EXPECT_TRUE(rb->GetMat2d().isApprox(node_b->GetMat2d(), 1e-12));
        EXPECT_TRUE(rc->GetMat2d().isApprox(node_locked->GetMat2d(), 1e-12));
        EXPECT_EQ(ra->GetMat2i(), node_a->GetMat2i());
        EXPECT_EQ(rb->GetMat2i(), node_b->GetMat2i());

        EXPECT_TRUE(ra->GetMat3d().isApprox(node_a->GetMat3d(), 1e-12));
        EXPECT_TRUE(rb->GetMat3d().isApprox(node_b->GetMat3d(), 1e-12));

        EXPECT_TRUE(ra->GetAff2d().matrix().isApprox(node_a->GetAff2d().matrix(), 1e-12));
        EXPECT_TRUE(rb->GetAff2d().matrix().isApprox(node_b->GetAff2d().matrix(), 1e-12));
        EXPECT_TRUE(ra->GetAff3d().matrix().isApprox(node_a->GetAff3d().matrix(), 1e-12));
        EXPECT_TRUE(rb->GetAff3d().matrix().isApprox(node_b->GetAff3d().matrix(), 1e-12));
        EXPECT_TRUE(rc->GetAff3d().matrix().isApprox(node_locked->GetAff3d().matrix(), 1e-12));
        EXPECT_TRUE(ra->GetProj3d().matrix().isApprox(node_a->GetProj3d().matrix(), 1e-12));
        EXPECT_TRUE(rb->GetProj3d().matrix().isApprox(node_b->GetProj3d().matrix(), 1e-12));
        EXPECT_TRUE(ra->GetIso3d().matrix().isApprox(node_a->GetIso3d().matrix(), 1e-12));
        EXPECT_TRUE(rb->GetIso3d().matrix().isApprox(node_b->GetIso3d().matrix(), 1e-12));

        EXPECT_TRUE(ra->GetVecXd().isApprox(node_a->GetVecXd(), 1e-12));
        EXPECT_TRUE(rb->GetVecXd().isApprox(node_b->GetVecXd(), 1e-12));
        EXPECT_TRUE(rc->GetVecXd().isApprox(node_locked->GetVecXd(), 1e-12));

        EXPECT_TRUE(ra->GetMatXd().isApprox(node_a->GetMatXd(), 1e-12));
        EXPECT_TRUE(rb->GetMatXd().isApprox(node_b->GetMatXd(), 1e-12));
        EXPECT_TRUE(rc->GetMatXd().isApprox(node_locked->GetMatXd(), 1e-12));

        Object::Delete(inst_root);
    }

    Object::Delete(editor);
    Object::Delete(tree);
}

TEST(TestEditorInteractions, S47d2cMixedMathCellCommitMatchingFirstTargetAndNoOpControls) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_s47d2c_mixed_math_commit_test";
    std::error_code ec;
    std::filesystem::remove_all(project_dir, ec);
    std::filesystem::create_directories(project_dir, ec);
    ASSERT_FALSE(ec);
    struct DirCleanup {
        std::filesystem::path dir;
        ~DirCleanup() {
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{project_dir};

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    InitHeadlessImGuiOnCurrentContext();
    auto* context = editor->GetEngineContext();
    Node* world = editor->GetEditedSceneRoot();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(world, nullptr);

    auto* node_a = Object::New<S47d2cMathPrecisionProbeNode>();
    node_a->SetName("MixedA");
    world->AddChild(node_a);

    auto* node_b = Object::New<S47d2cMathPrecisionProbeNode>();
    node_b->SetName("MixedB");
    world->AddChild(node_b);

    auto* node_locked = Object::New<S47d2cMathPrecisionProbeNode>();
    node_locked->SetName("MixedLocked");
    node_locked->SetLocked(true);
    world->AddChild(node_locked);

    Variant va(node_a);
    Variant vb(node_b);
    Variant vc(node_locked);
    VariantCache ca(va);
    VariantCache cb(vb);
    VariantCache cc(vc);

    auto make_multi_model = [&](const std::vector<VariantCache*>& targets, const char* prop_name) {
        const Property prop = ca.type.get_property(prop_name);
        EXPECT_TRUE(prop.is_valid()) << prop_name;
        return std::make_unique<PropertyDataModel>(targets, prop);
    };

    const ImVec2 outside_click_pos(10.0f, 300.0f);

    // 1. Matrix2d (exact Codex R2 P2 counterexample): A(0,0)=1, B(0,0)=3.5.
    //    - No-input Enter, no-input blur, Escape after typing, invalid input, and click-without-drag
    //      must all be strict no-ops (no overwrite, no Undo entry, no dirty flag).
    //    - Explicitly typing "1" (matching target 0!) + Enter or blur must unify BOTH targets to 1,
    //      preserve unedited cells, and Undo back to distinct A=1, B=3.5.
    //    - Continuous horizontal drag on the mixed cell still works and merges into 1 Undo step.
    {
        Matrix2d m2_a;
        m2_a << 1.0, 1.25,
                0.25, 1.5;
        Matrix2d m2_b;
        m2_b << 3.5, 4.25,
                2.75, 5.5;
        Matrix2d m2_locked;
        m2_locked << 9.0, 8.0,
                     7.0, 6.0;
        node_a->SetMat2d(m2_a);
        node_b->SetMat2d(m2_b);
        node_locked->SetMat2d(m2_locked);

        auto* ed = Object::New<EditorPropertyMatrix2>(
                TypeCategory::Matrix2d,
                make_multi_model({&ca, &cb}, "mat2d"));
        PropertyDataModel* model = ed->GetPropertyDataModel();
        ASSERT_TRUE(model->HasMixedMatrixCell(0, 0));

        GridGeometry geom;
        auto render = [&]() {
            geom = RenderWindowFrame("MixedCommitMat2dWin", 420.0f, [&]() { ed->OnImGuiContent(); });
        };
        render();
        render();

        const ImVec2 cell_00 = ComputeMatrixCellCenter(geom, 2, 0, 0);
        const ImVec2 cell_10 = ComputeMatrixCellCenter(geom, 2, 1, 0);

        context->MarkSceneClean();
        const std::size_t ver_clean = context->GetSceneCommandVersion();

        // Negative controls: no-input Enter, no-input blur, Escape after typing, invalid text, click without drag.
        CtrlClickAndTypeValue(cell_00, "", render);
        CtrlClickTypeAndBlur(cell_00, "", outside_click_pos, render);
        CtrlClickTypeAndEscape(cell_00, "1", render);
        CtrlClickAndTypeValue(cell_00, "nan", render);
        CtrlClickAndTypeValue(cell_00, "abc", render);
        ClickWithoutDrag(cell_00, render);

        EXPECT_TRUE(node_a->GetMat2d().isApprox(m2_a, 1e-12));
        EXPECT_TRUE(node_b->GetMat2d().isApprox(m2_b, 1e-12));
        EXPECT_TRUE(model->HasMixedMatrixCell(0, 0));
        EXPECT_EQ(context->GetSceneCommandVersion(), ver_clean);
        EXPECT_FALSE(editor->IsSceneDirty());

        // Positive #1: Ctrl+Click -> explicitly type "1" (equal to A's baseline!) -> Enter.
        CtrlClickAndTypeValue(cell_00, "1", render);
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(0, 0), 1.0)
                << "Explicitly typing target-0 value on a mixed cell must unify other writable targets.";
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(0, 1), 1.25);
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(1, 0), 0.25);
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(1, 1), 1.5);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(0, 1), 4.25);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(1, 0), 2.75);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(1, 1), 5.5);
        EXPECT_FALSE(model->HasMixedMatrixCell(0, 0));
        EXPECT_TRUE(editor->IsSceneDirty());

        // Undo restores distinct initial values A=1.0 and B=3.5 and clean state!
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(0, 0), 3.5);
        EXPECT_TRUE(model->HasMixedMatrixCell(0, 0));
        EXPECT_FALSE(editor->IsSceneDirty());

        // Redo re-unifies both to 1.0; Undo restores distinct values again.
        ASSERT_TRUE(context->RedoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(0, 0), 1.0);
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(0, 0), 3.5);
        EXPECT_FALSE(editor->IsSceneDirty());

        // Positive #2: Ctrl+Click -> explicitly type "1" -> click outside (blur commit without Enter).
        CtrlClickTypeAndBlur(cell_00, "1", outside_click_pos, render);
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(1, 1), 5.5);
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(0, 0), 3.5);
        EXPECT_FALSE(editor->IsSceneDirty());

        // Positive #3: Direct cell-to-cell reverse-order blur commit (edit (1,0) with "0.25",
        // then Ctrl+Click earlier cell (0,0) and type "1" + Enter).
        {
            ImGuiIO& io = ImGui::GetIO();
            io.AddMousePosEvent(cell_10.x, cell_10.y);
            render();
            io.AddKeyEvent(ImGuiMod_Ctrl, true);
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
            render();
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
            io.AddKeyEvent(ImGuiMod_Ctrl, false);
            render();
            io.AddInputCharactersUTF8("0.25");
            render();
            // Directly Ctrl+Click earlier cell (0,0) without pressing Enter on (1,0).
            io.AddMousePosEvent(cell_00.x, cell_00.y);
            render();
            io.AddKeyEvent(ImGuiMod_Ctrl, true);
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
            render();
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
            io.AddKeyEvent(ImGuiMod_Ctrl, false);
            render();
            io.AddInputCharactersUTF8("1");
            render();
            io.AddKeyEvent(ImGuiKey_Enter, true);
            render();
            io.AddKeyEvent(ImGuiKey_Enter, false);
            render();
        }
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(1, 0), 0.25);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(1, 0), 0.25);
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(0, 0), 1.0);
        ASSERT_TRUE(context->UndoSceneCommand());
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_TRUE(node_a->GetMat2d().isApprox(m2_a, 1e-12));
        EXPECT_TRUE(node_b->GetMat2d().isApprox(m2_b, 1e-12));
        EXPECT_FALSE(editor->IsSceneDirty());

        // Positive #4: Double-Click on mixed (0,0) -> explicitly type "1" -> Enter unifies both & Undo restores.
        DoubleClickAndTypeValue(cell_00, "1", render);
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(0, 0), 1.0);
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(0, 0), 3.5);
        EXPECT_FALSE(editor->IsSceneDirty());

        // Positive #5: Continuous horizontal drag on mixed (0,0) still works & merges into 1 Undo step.
        AdvancePastDoubleClickWindow(render);
        DragHorizontally(cell_00, 10.0f, 20.0f, render);
        const double dragged_val = node_a->GetMat2d()(0, 0);
        EXPECT_GT(dragged_val, 2.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(0, 0), dragged_val);
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(0, 0), 3.5);
        EXPECT_FALSE(editor->IsSceneDirty());
        Object::Delete(ed);

        // Partial read-only selection {locked=9, A=1, B=3.5}: typing "1" unifies A & B, leaves locked untouched.
        auto* ro_ed = Object::New<EditorPropertyMatrix2>(
                TypeCategory::Matrix2d,
                make_multi_model({&cc, &ca, &cb}, "mat2d"));
        auto render_ro = [&]() {
            geom = RenderWindowFrame("MixedCommitMat2dRoWin", 420.0f, [&]() { ro_ed->OnImGuiContent(); });
        };
        render_ro();
        render_ro();
        const ImVec2 ro_cell_00 = ComputeMatrixCellCenter(geom, 2, 0, 0);
        context->MarkSceneClean();
        const std::size_t ver_ro = context->GetSceneCommandVersion();
        CtrlClickAndTypeValue(ro_cell_00, "", render_ro);
        EXPECT_EQ(context->GetSceneCommandVersion(), ver_ro);
        EXPECT_FALSE(editor->IsSceneDirty());
        CtrlClickAndTypeValue(ro_cell_00, "1", render_ro);
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_locked->GetMat2d()(0, 0), 9.0);
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetMat2d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat2d()(0, 0), 3.5);
        EXPECT_DOUBLE_EQ(node_locked->GetMat2d()(0, 0), 9.0);
        Object::Delete(ro_ed);
    }

    // 2. Matrix2i (integer): A(0,0)=1, B(0,0)=10 -> overflow rejected, no-op Enter clean, typing "1" unifies + Undo.
    {
        Matrix2i m2i_a;
        m2i_a << 1, 2, 3, 4;
        Matrix2i m2i_b;
        m2i_b << 10, 20, 30, 40;
        node_a->SetMat2i(m2i_a);
        node_b->SetMat2i(m2i_b);

        auto* ed = Object::New<EditorPropertyMatrix2>(
                TypeCategory::Matrix2i,
                make_multi_model({&ca, &cb}, "mat2i"));
        GridGeometry geom;
        auto render = [&]() {
            geom = RenderWindowFrame("MixedCommitMat2iWin", 420.0f, [&]() { ed->OnImGuiContent(); });
        };
        render();
        render();

        const ImVec2 cell_00 = ComputeMatrixCellCenter(geom, 2, 0, 0);
        context->MarkSceneClean();
        const std::size_t ver_clean = context->GetSceneCommandVersion();
        CtrlClickAndTypeValue(cell_00, "", render);
        CtrlClickAndTypeValue(cell_00, "1e30", render);
        EXPECT_EQ(node_a->GetMat2i(), m2i_a);
        EXPECT_EQ(node_b->GetMat2i(), m2i_b);
        EXPECT_EQ(context->GetSceneCommandVersion(), ver_clean);
        EXPECT_FALSE(editor->IsSceneDirty());

        CtrlClickAndTypeValue(cell_00, "1", render);
        EXPECT_EQ(node_a->GetMat2i()(0, 0), 1);
        EXPECT_EQ(node_b->GetMat2i()(0, 0), 1);
        EXPECT_EQ(node_b->GetMat2i()(0, 1), 20);
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_EQ(node_a->GetMat2i(), m2i_a);
        EXPECT_EQ(node_b->GetMat2i(), m2i_b);
        EXPECT_FALSE(editor->IsSceneDirty());
        Object::Delete(ed);
    }

    // 3. Matrix3d: A(0,0)=1.0, B(0,0)=11.0 -> no-op Enter/blur clean; typing "1" unifies + Undo restores distinct.
    {
        Matrix3d m3_a;
        m3_a << 1.0, 2.0, 3.0,
                4.0, 5.0, 6.0,
                7.0, 8.0, 9.0;
        Matrix3d m3_b;
        m3_b << 11.0, 12.0, 13.0,
                14.0, 15.0, 16.0,
                17.0, 18.0, 19.0;
        node_a->SetMat3d(m3_a);
        node_b->SetMat3d(m3_b);

        auto* ed = Object::New<EditorPropertyMatrix3>(
                TypeCategory::Matrix3d,
                make_multi_model({&ca, &cb}, "mat3d"));
        GridGeometry geom;
        auto render = [&]() {
            geom = RenderWindowFrame("MixedCommitMat3dWin", 540.0f, [&]() { ed->OnImGuiContent(); });
        };
        render();
        render();

        const ImVec2 cell_00 = ComputeMatrixCellCenter(geom, 3, 0, 0);
        context->MarkSceneClean();
        const std::size_t ver_clean = context->GetSceneCommandVersion();
        CtrlClickAndTypeValue(cell_00, "", render);
        CtrlClickTypeAndBlur(cell_00, "", outside_click_pos, render);
        EXPECT_EQ(context->GetSceneCommandVersion(), ver_clean);
        EXPECT_FALSE(editor->IsSceneDirty());

        CtrlClickAndTypeValue(cell_00, "1", render);
        EXPECT_DOUBLE_EQ(node_a->GetMat3d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat3d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMat3d()(2, 2), 19.0);
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_TRUE(node_a->GetMat3d().isApprox(m3_a, 1e-12));
        EXPECT_TRUE(node_b->GetMat3d().isApprox(m3_b, 1e-12));
        EXPECT_FALSE(editor->IsSceneDirty());
        Object::Delete(ed);
    }

    // 4. Transform2 (Affine2d) & Transform3 (Affine3d + Isometry3d clamp):
    //    explicitly typing target-0's linear value unifies B while preserving independent translations.
    {
        Affine2d a2_a = Affine2d::Identity();
        a2_a.linear() << 1.5, 0.25,
                         -0.35, 2.25;
        a2_a.translation() << 10.5, -20.25;
        Affine2d a2_b = Affine2d::Identity();
        a2_b.linear() << 3.25, -0.75,
                         0.45, 4.75;
        a2_b.translation() << -100.125, 250.625;
        node_a->SetAff2d(a2_a);
        node_b->SetAff2d(a2_b);

        auto* ed2 = Object::New<EditorPropertyTransform2>(
                TypeCategory::Affine2d,
                make_multi_model({&ca, &cb}, "aff2d"));
        GridGeometry geom2;
        auto render2 = [&]() {
            geom2 = RenderWindowFrame("MixedCommitAff2dWin", 420.0f, [&]() { ed2->OnImGuiContent(); });
        };
        render2();
        render2();

        const ImVec2 cell_00 = ComputeMatrixCellCenter(geom2, 2, 0, 0);
        context->MarkSceneClean();
        const std::size_t ver_clean = context->GetSceneCommandVersion();
        CtrlClickAndTypeValue(cell_00, "", render2);
        CtrlClickTypeAndBlur(cell_00, "", outside_click_pos, render2);
        EXPECT_EQ(context->GetSceneCommandVersion(), ver_clean);
        EXPECT_FALSE(editor->IsSceneDirty());

        CtrlClickAndTypeValue(cell_00, "1.5", render2);
        EXPECT_DOUBLE_EQ(node_a->GetAff2d()(0, 0), 1.5);
        EXPECT_DOUBLE_EQ(node_b->GetAff2d()(0, 0), 1.5);
        EXPECT_TRUE(node_a->GetAff2d().translation().isApprox(Vector2d(10.5, -20.25), 1e-12));
        EXPECT_TRUE(node_b->GetAff2d().translation().isApprox(Vector2d(-100.125, 250.625), 1e-12));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetAff2d()(0, 0), 1.5);
        EXPECT_DOUBLE_EQ(node_b->GetAff2d()(0, 0), 3.25);
        EXPECT_FALSE(editor->IsSceneDirty());
        Object::Delete(ed2);

        Affine3d a3_a = Affine3d::Identity();
        a3_a.linear()(0, 0) = 1.25;
        a3_a.translation() << 11.125, -22.25, 33.5;
        Affine3d a3_b = Affine3d::Identity();
        a3_b.linear()(0, 0) = 3.5;
        a3_b.translation() << -44.75, 55.875, -66.125;
        node_a->SetAff3d(a3_a);
        node_b->SetAff3d(a3_b);

        auto* ed3 = Object::New<EditorPropertyTransform3>(
                TypeCategory::Affine3d,
                make_multi_model({&ca, &cb}, "aff3d"));
        GridGeometry geom3;
        auto render3 = [&]() {
            geom3 = RenderWindowFrame("MixedCommitAff3dWin", 540.0f, [&]() { ed3->OnImGuiContent(); });
        };
        render3();
        render3();

        const ImVec2 cell3_00 = ComputeMatrixCellCenter(geom3, 3, 0, 0);
        context->MarkSceneClean();
        const std::size_t ver3_clean = context->GetSceneCommandVersion();
        CtrlClickAndTypeValue(cell3_00, "", render3);
        CtrlClickTypeAndBlur(cell3_00, "", outside_click_pos, render3);
        EXPECT_EQ(context->GetSceneCommandVersion(), ver3_clean);
        EXPECT_FALSE(editor->IsSceneDirty());

        CtrlClickAndTypeValue(cell3_00, "1.25", render3);
        EXPECT_DOUBLE_EQ(node_a->GetAff3d()(0, 0), 1.25);
        EXPECT_DOUBLE_EQ(node_b->GetAff3d()(0, 0), 1.25);
        EXPECT_TRUE(node_a->GetAff3d().translation().isApprox(Vector3d(11.125, -22.25, 33.5), 1e-12));
        EXPECT_TRUE(node_b->GetAff3d().translation().isApprox(Vector3d(-44.75, 55.875, -66.125), 1e-12));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetAff3d()(0, 0), 1.25);
        EXPECT_DOUBLE_EQ(node_b->GetAff3d()(0, 0), 3.5);
        EXPECT_FALSE(editor->IsSceneDirty());
        Object::Delete(ed3);

        // Isometry3d mixed cell clamp: A(0,0)=1.0, B(0,0)=0.5 -> typing "2.5" clamps to 1.0 and unifies B!
        Isometry3d iso_a = Isometry3d::Identity();
        iso_a.translation() << 1.0, 2.0, 3.0;
        Isometry3d iso_b = Isometry3d::Identity();
        iso_b(0, 0) = 0.5;
        iso_b.translation() << -7.0, -8.0, -9.0;
        node_a->SetIso3d(iso_a);
        node_b->SetIso3d(iso_b);

        auto* ed_iso = Object::New<EditorPropertyTransform3>(
                TypeCategory::Isometry3d,
                make_multi_model({&ca, &cb}, "iso3d"));
        GridGeometry geom_iso;
        auto render_iso = [&]() {
            geom_iso = RenderWindowFrame("MixedCommitIso3dWin", 540.0f, [&]() { ed_iso->OnImGuiContent(); });
        };
        render_iso();
        render_iso();
        CtrlClickAndTypeValue(ComputeMatrixCellCenter(geom_iso, 3, 0, 0), "2.5", render_iso);
        EXPECT_DOUBLE_EQ(node_a->GetIso3d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetIso3d()(0, 0), 1.0);
        EXPECT_TRUE(node_a->GetIso3d().translation().isApprox(Vector3d(1.0, 2.0, 3.0), 1e-12));
        EXPECT_TRUE(node_b->GetIso3d().translation().isApprox(Vector3d(-7.0, -8.0, -9.0), 1e-12));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetIso3d()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetIso3d()(0, 0), 0.5);
        Object::Delete(ed_iso);
    }

    // 5. VectorXd: A[0]=1.0, B[0]=3.5 -> no-op Enter/blur clean; typing "1" unifies + Undo restores distinct.
    {
        VectorXd va_vec(3);
        va_vec << 1.0, 2.2, 3.3;
        VectorXd vb_vec(3);
        vb_vec << 3.5, 20.2, 30.3;
        node_a->SetVecXd(va_vec);
        node_b->SetVecXd(vb_vec);

        auto* ed = Object::New<EditorPropertyVectorX>(
                TypeCategory::VectorXd,
                make_multi_model({&ca, &cb}, "vecxd"));
        GridGeometry geom;
        auto render = [&]() {
            geom = RenderWindowFrame("MixedCommitVecXdWin", 420.0f, [&]() { ed->OnImGuiContent(); });
        };
        render();
        render();

        const float btn_w = geom.frame_h + 3.0f;
        const ImVec2 row0_center(
                geom.content_start.x + btn_w + (geom.avail_x - btn_w) * 0.5f,
                geom.content_start.y + geom.frame_h * 0.5f);

        context->MarkSceneClean();
        const std::size_t ver_clean = context->GetSceneCommandVersion();
        CtrlClickAndTypeValue(row0_center, "", render);
        CtrlClickTypeAndBlur(row0_center, "", outside_click_pos, render);
        CtrlClickTypeAndEscape(row0_center, "1", render);
        EXPECT_EQ(context->GetSceneCommandVersion(), ver_clean);
        EXPECT_FALSE(editor->IsSceneDirty());

        CtrlClickAndTypeValue(row0_center, "1", render);
        EXPECT_DOUBLE_EQ(node_a->GetVecXd()[0], 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetVecXd()[0], 1.0);
        EXPECT_DOUBLE_EQ(node_a->GetVecXd()[1], 2.2);
        EXPECT_DOUBLE_EQ(node_b->GetVecXd()[1], 20.2);
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_TRUE(node_a->GetVecXd().isApprox(va_vec, 1e-12));
        EXPECT_TRUE(node_b->GetVecXd().isApprox(vb_vec, 1e-12));
        EXPECT_FALSE(editor->IsSceneDirty());
        Object::Delete(ed);
    }

    // 6. MatrixXd: A(0,0)=1.0, B(0,0)=3.5 -> no-op Enter/blur clean; typing "1" unifies + Undo restores distinct.
    {
        MatrixXd mx_a(2, 3);
        mx_a << 1.0, 2.0, 3.0,
                4.0, 5.0, 6.0;
        MatrixXd mx_b(2, 3);
        mx_b << 3.5, 20.0, 30.0,
                40.0, 50.0, 60.0;
        node_a->SetMatXd(mx_a);
        node_b->SetMatXd(mx_b);

        auto* ed = Object::New<EditorPropertyMatrixX>(
                TypeCategory::MatrixXd,
                make_multi_model({&ca, &cb}, "matxd"));
        ImVec2 cell_0_0_center{0.0f, 0.0f};
        auto render = [&]() {
            RenderWindowFrame("MixedCommitMatXdWin", 540.0f, [&]() {
                const ImVec2 table_start = ImGui::GetCursorScreenPos();
                const float avail_x = ImGui::GetContentRegionAvail().x;
                ed->OnImGuiContent();
                const ImVec2 table_end = ImGui::GetCursorScreenPos();
                const float row_h = (table_end.y - table_start.y) / 3.0f;
                const float data_col_w = (avail_x - 40.0f) / 3.0f;
                cell_0_0_center = ImVec2(
                        table_start.x + 40.0f + data_col_w * 0.5f,
                        table_start.y + row_h * 1.5f);
            });
        };
        render();
        render();

        context->MarkSceneClean();
        const std::size_t ver_clean = context->GetSceneCommandVersion();
        CtrlClickAndTypeValue(cell_0_0_center, "", render);
        CtrlClickTypeAndBlur(cell_0_0_center, "", outside_click_pos, render);
        CtrlClickTypeAndEscape(cell_0_0_center, "1", render);
        EXPECT_EQ(context->GetSceneCommandVersion(), ver_clean);
        EXPECT_FALSE(editor->IsSceneDirty());

        CtrlClickAndTypeValue(cell_0_0_center, "1", render);
        EXPECT_DOUBLE_EQ(node_a->GetMatXd()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMatXd()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMatXd()(0, 1), 20.0);
        EXPECT_DOUBLE_EQ(node_b->GetMatXd()(1, 2), 60.0);
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_TRUE(node_a->GetMatXd().isApprox(mx_a, 1e-12));
        EXPECT_TRUE(node_b->GetMatXd().isApprox(mx_b, 1e-12));
        EXPECT_FALSE(editor->IsSceneDirty());
        Object::Delete(ed);
    }

    Object::Delete(editor);
    Object::Delete(tree);
}

TEST(TestEditorInteractions, S47d2cMultiTargetMathPerFrameGetterReadBounds) {
    using namespace gobot;

    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_s47d2c_getter_read_bounds_test";
    std::error_code ec;
    std::filesystem::remove_all(project_dir, ec);
    std::filesystem::create_directories(project_dir, ec);
    ASSERT_FALSE(ec);
    struct DirCleanup {
        std::filesystem::path dir;
        ~DirCleanup() {
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{project_dir};

    auto default_plugin = MakeRef<EditorInspectorDefaultPlugin>();
    EditorInspector::AddInspectorPlugin(default_plugin);

    ProjectSettings settings;
    ASSERT_TRUE(settings.SetProjectPath(project_dir.string()));
    RenderServer render_server;
    SimulationServer simulation;
    auto* tree = Object::New<SceneTree>();
    tree->Initialize();
    auto* editor = Object::New<Editor>();
    InitHeadlessImGuiOnCurrentContext();
    auto* context = editor->GetEngineContext();
    Node* world = editor->GetEditedSceneRoot();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(world, nullptr);

    auto* node_a = Object::New<S47d2cMathPrecisionProbeNode>();
    node_a->SetName("TargetA");
    auto* node_b = Object::New<S47d2cMathPrecisionProbeNode>();
    node_b->SetName("TargetB");
    auto* node_locked = Object::New<S47d2cMathPrecisionProbeNode>();
    node_locked->SetName("TargetLocked");
    node_locked->SetLocked(true);
    world->AddChild(node_a);
    world->AddChild(node_b);
    world->AddChild(node_locked);

    Variant va(node_a);
    Variant vb(node_b);
    Variant vc(node_locked);
    VariantCache ca(va);
    VariantCache cb(vb);
    VariantCache cc(vc);
    const Type probe_type = ca.type;
    ASSERT_TRUE(probe_type.is_valid());

    auto make_model = [&](std::vector<VariantCache*> targets, const char* prop_name) {
        const Property prop = probe_type.get_property(prop_name);
        EXPECT_TRUE(prop.is_valid()) << prop_name;
        if (targets.size() == 1) {
            return std::make_unique<PropertyDataModel>(*targets[0], prop);
        }
        return std::make_unique<PropertyDataModel>(std::move(targets), prop);
    };

    // 1. MatrixXd 32x32, 64x64, 128x128: per-frame RTTR reads must be strictly O(N_targets),
    //    independent of rows * cols (1 read for single-select, 2 reads for dual-select).
    for (const int dim : {32, 64, 128}) {
        MatrixXd mat_a = MatrixXd::Constant(dim, dim, 1.0);
        MatrixXd mat_b = MatrixXd::Constant(dim, dim, 1.0);
        for (int r = 0; r < dim; ++r) {
            mat_b(r, r) = 3.5 + static_cast<double>(r) * 0.01;
        }
        node_a->SetMatXd(mat_a);
        node_b->SetMatXd(mat_b);

        auto* single_ed = Object::New<EditorPropertyMatrixX>(
                TypeCategory::MatrixXd, make_model({&ca}, "matxd"));
        node_a->ResetGetterCounts();
        RenderWindowFrame("SingleMatXdGetterWin", 900.0f, [&]() { single_ed->OnImGuiContent(); });
        EXPECT_EQ(node_a->GetMatXdGetCount(), 1u) << "dim=" << dim;
        Object::Delete(single_ed);

        auto* multi_ed = Object::New<EditorPropertyMatrixX>(
                TypeCategory::MatrixXd, make_model({&ca, &cb}, "matxd"));
        node_a->ResetGetterCounts();
        node_b->ResetGetterCounts();
        RenderWindowFrame("MultiMatXdGetterWin", 900.0f, [&]() { multi_ed->OnImGuiContent(); });
        EXPECT_EQ(node_a->GetMatXdGetCount(), 1u) << "dim=" << dim;
        EXPECT_EQ(node_b->GetMatXdGetCount(), 1u) << "dim=" << dim;

        // 3 consecutive frames must read fresh per-frame snapshots (no stale cross-frame cache).
        node_a->ResetGetterCounts();
        node_b->ResetGetterCounts();
        for (int frame = 0; frame < 3; ++frame) {
            RenderWindowFrame("MultiMatXdGetterWin", 900.0f, [&]() { multi_ed->OnImGuiContent(); });
        }
        EXPECT_EQ(node_a->GetMatXdGetCount(), 3u) << "dim=" << dim;
        EXPECT_EQ(node_b->GetMatXdGetCount(), 3u) << "dim=" << dim;
        Object::Delete(multi_ed);
    }

    // 2. MatrixXd 3-target partial read-only (different-shape 4x4 & same-shape 2x3),
    //    incompatible writable dimensions, and external between-frame mutation without cache drift.
    {
        MatrixXd mx_a(2, 3);
        mx_a << 1.0, 5.0, 3.0,
                4.0, 5.0, 6.0;
        MatrixXd mx_b(2, 3);
        mx_b << 3.5, 5.0, 30.0,
                40.0, 5.0, 60.0;
        MatrixXd mx_locked_4x4 = MatrixXd::Constant(4, 4, 9.0);
        node_a->SetMatXd(mx_a);
        node_b->SetMatXd(mx_b);
        node_locked->SetMatXd(mx_locked_4x4);

        auto* ed_diff_ro = Object::New<EditorPropertyMatrixX>(
                TypeCategory::MatrixXd, make_model({&cc, &ca, &cb}, "matxd"));
        ImVec2 cell_0_0_center{0.0f, 0.0f};
        auto render_diff_ro = [&]() {
            RenderWindowFrame("GetterMatXdDiffRoWin", 540.0f, [&]() {
                const ImVec2 table_start = ImGui::GetCursorScreenPos();
                const float avail_x = ImGui::GetContentRegionAvail().x;
                ed_diff_ro->OnImGuiContent();
                const ImVec2 table_end = ImGui::GetCursorScreenPos();
                const float row_h = (table_end.y - table_start.y) / 3.0f;
                const float data_col_w = (avail_x - 40.0f) / 3.0f;
                cell_0_0_center = ImVec2(
                        table_start.x + 40.0f + data_col_w * 0.5f,
                        table_start.y + row_h * 1.5f);
            });
        };
        node_locked->ResetGetterCounts();
        node_a->ResetGetterCounts();
        node_b->ResetGetterCounts();
        render_diff_ro();
        EXPECT_EQ(node_locked->GetMatXdGetCount(), 1u);
        EXPECT_EQ(node_a->GetMatXdGetCount(), 1u);
        EXPECT_EQ(node_b->GetMatXdGetCount(), 1u);
        render_diff_ro();

        // Mixed-cell commit matching baseline target (A(0,0)=1.0) still unifies B, preserves locked & unedited cells.
        context->MarkSceneClean();
        CtrlClickAndTypeValue(cell_0_0_center, "1", render_diff_ro);
        EXPECT_DOUBLE_EQ(node_a->GetMatXd()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMatXd()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMatXd()(0, 2), 30.0);
        EXPECT_TRUE(node_locked->GetMatXd().isApprox(mx_locked_4x4, 1e-12));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetMatXd()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMatXd()(0, 0), 3.5);
        EXPECT_FALSE(editor->IsSceneDirty());
        Object::Delete(ed_diff_ro);

        // Incompatible writable dimensions (32x32 vs 16x16): still O(N_targets) reads and zero writes.
        node_a->SetMatXd(MatrixXd::Ones(32, 32));
        node_b->SetMatXd(MatrixXd::Ones(16, 16));
        context->MarkSceneClean();
        const std::size_t ver_before_bad = context->GetSceneCommandVersion();
        auto* ed_bad = Object::New<EditorPropertyMatrixX>(
                TypeCategory::MatrixXd, make_model({&ca, &cb}, "matxd"));
        node_a->ResetGetterCounts();
        node_b->ResetGetterCounts();
        RenderWindowFrame("GetterMatXdBadWin", 540.0f, [&]() { ed_bad->OnImGuiContent(); });
        EXPECT_EQ(node_a->GetMatXdGetCount(), 1u);
        EXPECT_EQ(node_b->GetMatXdGetCount(), 1u);
        EXPECT_EQ(context->GetSceneCommandVersion(), ver_before_bad);
        EXPECT_FALSE(editor->IsSceneDirty());
        Object::Delete(ed_bad);

        // External mutation between frames: Frame 1 equal -> mutate B(0,0)=3.5 -> Frame 2 detects mixed & unifies on "1".
        MatrixXd eq_mat(2, 3);
        eq_mat << 1.0, 2.0, 3.0,
                  4.0, 5.0, 6.0;
        node_a->SetMatXd(eq_mat);
        node_b->SetMatXd(eq_mat);
        auto* ed_live = Object::New<EditorPropertyMatrixX>(
                TypeCategory::MatrixXd, make_model({&ca, &cb}, "matxd"));
        ImVec2 live_cell_0_0{0.0f, 0.0f};
        auto render_live = [&]() {
            RenderWindowFrame("GetterMatXdLiveWin", 540.0f, [&]() {
                const ImVec2 table_start = ImGui::GetCursorScreenPos();
                const float avail_x = ImGui::GetContentRegionAvail().x;
                ed_live->OnImGuiContent();
                const ImVec2 table_end = ImGui::GetCursorScreenPos();
                const float row_h = (table_end.y - table_start.y) / 3.0f;
                const float data_col_w = (avail_x - 40.0f) / 3.0f;
                live_cell_0_0 = ImVec2(
                        table_start.x + 40.0f + data_col_w * 0.5f,
                        table_start.y + row_h * 1.5f);
            });
        };
        node_a->ResetGetterCounts();
        node_b->ResetGetterCounts();
        render_live();
        EXPECT_EQ(node_a->GetMatXdGetCount(), 1u);
        EXPECT_EQ(node_b->GetMatXdGetCount(), 1u);

        MatrixXd mutated_b = eq_mat;
        mutated_b(0, 0) = 3.5;
        node_b->SetMatXd(mutated_b);

        node_a->ResetGetterCounts();
        node_b->ResetGetterCounts();
        render_live();
        EXPECT_EQ(node_a->GetMatXdGetCount(), 1u);
        EXPECT_EQ(node_b->GetMatXdGetCount(), 1u);

        context->MarkSceneClean();
        CtrlClickAndTypeValue(live_cell_0_0, "1", render_live);
        EXPECT_DOUBLE_EQ(node_a->GetMatXd()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMatXd()(0, 0), 1.0);
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetMatXd()(0, 0), 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetMatXd()(0, 0), 3.5);
        EXPECT_FALSE(editor->IsSceneDirty());
        Object::Delete(ed_live);
    }

    // 3. VectorXd sizes 32, 256, 1024 + partial read-only different-size + incompatible sizes.
    for (const int len : {32, 256, 1024}) {
        VectorXd va = VectorXd::Constant(len, 1.0);
        VectorXd vb = VectorXd::Constant(len, 1.0);
        vb[0] = 3.5;
        vb[len - 1] = -7.25;
        node_a->SetVecXd(va);
        node_b->SetVecXd(vb);

        auto* single_ed = Object::New<EditorPropertyVectorX>(
                TypeCategory::VectorXd, make_model({&ca}, "vecxd"));
        node_a->ResetGetterCounts();
        RenderWindowFrame("SingleVecXdGetterWin", 420.0f, [&]() { single_ed->OnImGuiContent(); });
        EXPECT_EQ(node_a->GetVecXdGetCount(), 1u) << "len=" << len;
        Object::Delete(single_ed);

        auto* multi_ed = Object::New<EditorPropertyVectorX>(
                TypeCategory::VectorXd, make_model({&ca, &cb}, "vecxd"));
        node_a->ResetGetterCounts();
        node_b->ResetGetterCounts();
        RenderWindowFrame("MultiVecXdGetterWin", 420.0f, [&]() { multi_ed->OnImGuiContent(); });
        EXPECT_EQ(node_a->GetVecXdGetCount(), 1u) << "len=" << len;
        EXPECT_EQ(node_b->GetVecXdGetCount(), 1u) << "len=" << len;
        Object::Delete(multi_ed);
    }
    {
        VectorXd va(3);
        va << 1.0, 2.2, 3.3;
        VectorXd vb(3);
        vb << 3.5, 20.2, 30.3;
        VectorXd vlocked = VectorXd::Constant(5, 99.0);
        node_a->SetVecXd(va);
        node_b->SetVecXd(vb);
        node_locked->SetVecXd(vlocked);

        auto* ed_vec = Object::New<EditorPropertyVectorX>(
                TypeCategory::VectorXd, make_model({&cc, &ca, &cb}, "vecxd"));
        GridGeometry geom;
        auto render_vec = [&]() {
            geom = RenderWindowFrame("GetterVecXdRoWin", 420.0f, [&]() { ed_vec->OnImGuiContent(); });
        };
        node_locked->ResetGetterCounts();
        node_a->ResetGetterCounts();
        node_b->ResetGetterCounts();
        render_vec();
        EXPECT_EQ(node_locked->GetVecXdGetCount(), 1u);
        EXPECT_EQ(node_a->GetVecXdGetCount(), 1u);
        EXPECT_EQ(node_b->GetVecXdGetCount(), 1u);
        render_vec();

        const float btn_w = geom.frame_h + 3.0f;
        const ImVec2 row0_center(
                geom.content_start.x + btn_w + (geom.avail_x - btn_w) * 0.5f,
                geom.content_start.y + geom.frame_h * 0.5f);
        context->MarkSceneClean();
        CtrlClickAndTypeValue(row0_center, "1", render_vec);
        EXPECT_DOUBLE_EQ(node_a->GetVecXd()[0], 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetVecXd()[0], 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetVecXd()[1], 20.2);
        EXPECT_TRUE(node_locked->GetVecXd().isApprox(vlocked, 1e-12));
        ASSERT_TRUE(context->UndoSceneCommand());
        EXPECT_DOUBLE_EQ(node_a->GetVecXd()[0], 1.0);
        EXPECT_DOUBLE_EQ(node_b->GetVecXd()[0], 3.5);
        EXPECT_FALSE(editor->IsSceneDirty());
        Object::Delete(ed_vec);

        // Incompatible writable VectorXd sizes (256 vs 128).
        node_a->SetVecXd(VectorXd::Ones(256));
        node_b->SetVecXd(VectorXd::Ones(128));
        auto* bad_vec_ed = Object::New<EditorPropertyVectorX>(
                TypeCategory::VectorXd, make_model({&ca, &cb}, "vecxd"));
        node_a->ResetGetterCounts();
        node_b->ResetGetterCounts();
        RenderWindowFrame("GetterVecXdBadWin", 420.0f, [&]() { bad_vec_ed->OnImGuiContent(); });
        EXPECT_EQ(node_a->GetVecXdGetCount(), 1u);
        EXPECT_EQ(node_b->GetVecXdGetCount(), 1u);
        Object::Delete(bad_vec_ed);
    }

    // 4. Fixed math editors (Matrix3d, Affine3d, Vector3d): also strictly 1 read per target per frame.
    {
        Matrix3d m3a = Matrix3d::Identity();
        Matrix3d m3b = Matrix3d::Identity();
        m3b(0, 0) = 3.5;
        node_a->SetMat3d(m3a);
        node_b->SetMat3d(m3b);
        auto* ed_m3 = Object::New<EditorPropertyMatrix3>(
                TypeCategory::Matrix3d, make_model({&ca, &cb}, "mat3d"));
        node_a->ResetGetterCounts();
        node_b->ResetGetterCounts();
        RenderWindowFrame("GetterMat3dWin", 540.0f, [&]() { ed_m3->OnImGuiContent(); });
        EXPECT_EQ(node_a->GetMat3dGetCount(), 1u);
        EXPECT_EQ(node_b->GetMat3dGetCount(), 1u);
        Object::Delete(ed_m3);

        Affine3d a3a = Affine3d::Identity();
        Affine3d a3b = Affine3d::Identity();
        a3b.linear()(0, 0) = 3.5;
        node_a->SetAff3d(a3a);
        node_b->SetAff3d(a3b);
        auto* ed_a3 = Object::New<EditorPropertyTransform3>(
                TypeCategory::Affine3d, make_model({&ca, &cb}, "aff3d"));
        node_a->ResetGetterCounts();
        node_b->ResetGetterCounts();
        RenderWindowFrame("GetterAff3dWin", 540.0f, [&]() { ed_a3->OnImGuiContent(); });
        EXPECT_EQ(node_a->GetAff3dGetCount(), 1u);
        EXPECT_EQ(node_b->GetAff3dGetCount(), 1u);
        Object::Delete(ed_a3);

        node_a->SetVec3d(Vector3d(1.0, 2.0, 3.0));
        node_b->SetVec3d(Vector3d(3.5, 2.0, 9.0));
        auto* ed_v3 = Object::New<EditorPropertyVector3>(
                TypeCategory::Vector3d, make_model({&ca, &cb}, "vec3d"));
        node_a->ResetGetterCounts();
        node_b->ResetGetterCounts();
        RenderWindowFrame("GetterVec3dWin", 420.0f, [&]() { ed_v3->OnImGuiContent(); });
        EXPECT_EQ(node_a->GetVec3dGetCount(), 1u);
        EXPECT_EQ(node_b->GetVec3dGetCount(), 1u);
        Object::Delete(ed_v3);
    }

    Object::Delete(editor);
    Object::Delete(tree);
}
