#include "gobot/rendering/render_product.hpp"

#include "gobot/core/object.hpp"
#include "gobot/rendering/render_server.hpp"
#include "gobot/scene/camera_3d.hpp"
#include "gobot/scene/node.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace gobot {

const char* RenderOutputTypeName(RenderOutputType output) {
    switch (output) {
        case RenderOutputType::Rgb: return "rgb";
        case RenderOutputType::LinearDepth: return "linear_depth";
        case RenderOutputType::WorldNormal: return "world_normal";
        case RenderOutputType::InstanceId: return "instance_id";
        case RenderOutputType::SemanticId: return "semantic_id";
    }
    return "unknown";
}

std::uint32_t RenderOutputBit(RenderOutputType output) {
    return 1u << static_cast<std::uint32_t>(output);
}

bool RenderOutputMaskContains(std::uint32_t mask, RenderOutputType output) {
    return (mask & RenderOutputBit(output)) != 0u;
}

RenderDataType RenderOutputDataType(RenderOutputType output) {
    switch (output) {
        case RenderOutputType::Rgb: return RenderDataType::UInt8;
        case RenderOutputType::LinearDepth:
        case RenderOutputType::WorldNormal: return RenderDataType::Float32;
        case RenderOutputType::InstanceId:
        case RenderOutputType::SemanticId: return RenderDataType::UInt32;
    }
    return RenderDataType::UInt8;
}

std::size_t RenderOutputChannelCount(RenderOutputType output) {
    return output == RenderOutputType::Rgb || output == RenderOutputType::WorldNormal ? 3u : 1u;
}

std::size_t RenderDataTypeSize(RenderDataType type) {
    switch (type) {
        case RenderDataType::UInt8: return sizeof(std::uint8_t);
        case RenderDataType::Float32: return sizeof(float);
        case RenderDataType::UInt32: return sizeof(std::uint32_t);
    }
    return 0;
}

RenderBuffer::RenderBuffer(RenderOutputType output,
                           RenderDevice device,
                           int width,
                           int height,
                           std::shared_ptr<Storage> storage,
                           std::shared_ptr<void> frame_lease)
    : output_(output),
      device_(device),
      width_(width),
      height_(height),
      storage_(std::move(storage)),
      frame_lease_(std::move(frame_lease)) {}

RenderOutputType RenderBuffer::GetOutputType() const { return output_; }
RenderDataType RenderBuffer::GetDataType() const { return RenderOutputDataType(output_); }
RenderDevice RenderBuffer::GetDevice() const { return device_; }
int RenderBuffer::GetWidth() const { return width_; }
int RenderBuffer::GetHeight() const { return height_; }
std::size_t RenderBuffer::GetChannelCount() const { return RenderOutputChannelCount(output_); }
std::size_t RenderBuffer::GetByteSize() const {
    return static_cast<std::size_t>(width_) * height_ * GetChannelCount() *
           RenderDataTypeSize(GetDataType());
}
const void* RenderBuffer::GetData() const {
    return storage_ != nullptr && device_ == RenderDevice::Cpu ? storage_->bytes.data() : nullptr;
}
void* RenderBuffer::GetData() {
    return storage_ != nullptr && device_ == RenderDevice::Cpu ? storage_->bytes.data() : nullptr;
}

std::vector<std::size_t> RenderBuffer::GetShape() const {
    if (GetChannelCount() == 1) {
        return {static_cast<std::size_t>(height_), static_cast<std::size_t>(width_)};
    }
    return {static_cast<std::size_t>(height_),
            static_cast<std::size_t>(width_),
            GetChannelCount()};
}

bool RenderBuffer::CopyToHost(void* destination, std::size_t destination_size) const {
    if (storage_ == nullptr || destination == nullptr || destination_size != GetByteSize()) {
        return false;
    }
    if (device_ == RenderDevice::Cpu) {
        if (storage_->bytes.size() != destination_size) {
            return false;
        }
        std::memcpy(destination, storage_->bytes.data(), destination_size);
        return true;
    }
    return storage_->copy_to_host != nullptr &&
           storage_->copy_to_host(destination, destination_size);
}

std::shared_ptr<RenderBuffer> RenderFrame::Get(RenderOutputType output) const {
    const auto iter = buffers_.find(output);
    return iter == buffers_.end() ? nullptr : iter->second;
}

bool RenderFrame::Contains(RenderOutputType output) const { return buffers_.contains(output); }

std::vector<RenderOutputType> RenderFrame::GetOutputs() const {
    std::vector<RenderOutputType> outputs;
    outputs.reserve(buffers_.size());
    for (const auto& [output, buffer] : buffers_) {
        outputs.push_back(output);
    }
    return outputs;
}

std::uint64_t RenderFrame::GetFrameIndex() const { return frame_index_; }

const std::map<std::uint32_t, std::string>& RenderFrame::GetInstancePaths() const {
    return instance_paths_;
}

const std::map<std::uint32_t, std::string>& RenderFrame::GetSemanticLabels() const {
    return semantic_labels_;
}

const CameraObservationMetadata& RenderFrame::GetMetadata() const { return metadata_; }
double RenderFrame::GetSimulationTime() const { return metadata_.simulation_time; }
std::uint64_t RenderFrame::GetSimulationTick() const { return metadata_.simulation_tick; }
std::uint64_t RenderFrame::GetSimulationEpoch() const { return metadata_.simulation_epoch; }
std::uint64_t RenderFrame::GetEnvironmentEpoch() const { return metadata_.environment_epoch; }
std::uint32_t RenderFrame::GetEnvironmentId() const { return metadata_.environment_id; }
bool RenderFrame::HasSimulationState() const { return metadata_.has_simulation_state; }
const std::string& RenderFrame::GetFrameId() const { return metadata_.frame_id; }
const std::string& RenderFrame::GetCameraName() const { return metadata_.camera_name; }
const std::string& RenderFrame::GetCameraPath() const { return metadata_.camera_path; }
const CameraIntrinsics& RenderFrame::GetIntrinsics() const { return metadata_.intrinsics; }
const CameraExtrinsics& RenderFrame::GetExtrinsics() const { return metadata_.extrinsics; }
double RenderFrame::GetStereoBaseline() const { return metadata_.stereo_baseline_m; }
const std::string& RenderFrame::GetStereoPairId() const { return metadata_.stereo_pair_id; }

RenderProduct::RenderProduct(RenderProductDesc desc) : desc_(std::move(desc)) {
    if (desc_.width <= 0 || desc_.height <= 0) {
        throw std::invalid_argument("render product dimensions must be positive");
    }
    if (desc_.frame_slots == 0) {
        throw std::invalid_argument("render product frame slot count must be positive");
    }
    if (desc_.outputs.empty()) {
        throw std::invalid_argument("render product must request at least one output");
    }

    std::unordered_set<std::uint32_t> seen;
    std::vector<RenderOutputType> unique_outputs;
    unique_outputs.reserve(desc_.outputs.size());
    for (const RenderOutputType output : desc_.outputs) {
        if (seen.insert(static_cast<std::uint32_t>(output)).second) {
            unique_outputs.push_back(output);
        }
    }
    desc_.outputs = std::move(unique_outputs);
    slots_.resize(desc_.frame_slots);
}

RenderProduct::~RenderProduct() {
    if (viewport_.IsValid() && RenderServer::HasInstance()) {
        RenderServer::GetInstance()->Free(viewport_);
    }
}

const RenderProductDesc& RenderProduct::GetDesc() const { return desc_; }
RenderDevice RenderProduct::GetDevice() const { return device_; }

void RenderProduct::EnsureDevice() {
    if (device_initialized_) {
        return;
    }
    if (!RenderServer::HasInstance()) {
        throw std::runtime_error("Gobot RenderServer is not initialized");
    }
    const SceneRendererCapabilities capabilities =
            RenderServer::GetInstance()->GetSceneRendererCapabilities();
    if (desc_.device == RenderDevice::Cuda && !capabilities.cuda_render_products) {
        throw std::runtime_error(
                "CUDA render products are unavailable; explicit device='cuda' does not fall back to CPU");
    }
    device_ = desc_.device == RenderDevice::Cuda ||
                      (desc_.device == RenderDevice::Auto && capabilities.cuda_render_products)
              ? RenderDevice::Cuda
              : RenderDevice::Cpu;
    device_initialized_ = true;
    if (device_ == RenderDevice::Cpu) {
        EnsureCpuViewport();
    }
}

void RenderProduct::EnsureCpuViewport() {
    if (viewport_.IsValid()) {
        return;
    }
    if (!RenderServer::HasInstance()) {
        throw std::runtime_error("Gobot RenderServer is not initialized");
    }
    RenderServer* render_server = RenderServer::GetInstance();
    viewport_ = render_server->ViewportCreate();
    std::uint32_t output_mask = 0;
    for (const RenderOutputType output : desc_.outputs) {
        output_mask |= RenderOutputBit(output);
    }
    render_server->ViewportSetOutputMask(viewport_, output_mask);
    render_server->ViewportSetSize(viewport_, desc_.width, desc_.height);
}

std::shared_ptr<RenderFrame> RenderProduct::Capture(const RenderSceneSnapshot& scene,
                                                    const RenderViewSnapshot& view,
                                                    const CameraObservationMetadata& metadata) {
    if (!scene.gaussian_splat_error.empty()) {
        throw std::runtime_error(scene.gaussian_splat_error);
    }
    EnsureDevice();
    auto available = std::find_if(slots_.begin(), slots_.end(), [](const FrameSlot& slot) {
        return slot.lease.expired();
    });
    if (available == slots_.end()) {
        throw std::runtime_error(
                "render product frame pool exhausted: all frame slots are still referenced");
    }

    std::uint32_t output_mask = 0;
    for (const RenderOutputType output : desc_.outputs) {
        output_mask |= RenderOutputBit(output);
    }

    RenderViewSnapshot capture_view = view;
    if (desc_.mode == RenderProductMode::Minimal) {
        capture_view.mode = RenderViewMode::Minimal;
    }

    RendererRenderProductFrame cuda_frame;
    const bool gaussian_active = !scene.gaussian_splats.empty();
    const bool gaussian_rgb_requested = gaussian_active &&
                                        RenderOutputMaskContains(
                                                output_mask, RenderOutputType::Rgb);
    bool captured_with_cuda = false;
    if (device_ == RenderDevice::Cuda || gaussian_rgb_requested) {
        // The slot lease is expired, so its previous backend frame can be
        // released before allocating the replacement.
        available->storage.clear();
        std::string error;
        captured_with_cuda = RenderServer::GetInstance()->CaptureCudaRenderProduct(
                    scene,
                    capture_view,
                    desc_.width,
                    desc_.height,
                    output_mask,
                    static_cast<std::uint32_t>(desc_.mode),
                    &cuda_frame,
                    &error);
        if (!captured_with_cuda) {
            if (gaussian_rgb_requested) {
                throw std::runtime_error(
                        "Gaussian Splatting capture requires the CUDA renderer: " + error);
            }
            if (desc_.device == RenderDevice::Cuda) {
                throw std::runtime_error(
                        "CUDA render-product capture failed; explicit device='cuda' does not fall back: " +
                        error);
            }
            device_ = RenderDevice::Cpu;
            EnsureCpuViewport();
        }
    }

    auto lease = std::make_shared<std::uint64_t>(++frame_index_);
    available->lease = lease;
    auto frame = std::make_shared<RenderFrame>();
    frame->frame_lease_ = lease;
    frame->frame_index_ = frame_index_;
    frame->instance_paths_ = scene.instance_paths;
    frame->semantic_labels_ = scene.semantic_labels;
    frame->metadata_ = metadata;

    RenderServer* render_server = RenderServer::GetInstance();
    if (device_ == RenderDevice::Cpu && !captured_with_cuda) {
        render_server->RenderSnapshotsToViewport(viewport_, scene, capture_view);
    }
    for (const RenderOutputType output : desc_.outputs) {
        std::shared_ptr<RenderBuffer::Storage>& storage = available->storage[output];
        if (storage == nullptr) {
            storage = std::make_shared<RenderBuffer::Storage>();
        }
        const std::size_t byte_size = static_cast<std::size_t>(desc_.width) * desc_.height *
                                      RenderOutputChannelCount(output) *
                                      RenderDataTypeSize(RenderOutputDataType(output));
        if (device_ == RenderDevice::Cpu) {
            storage->device_pointer = nullptr;
            storage->allocation_size = 0;
            storage->pixel_stride_bytes = 0;
            storage->device_id = 0;
            storage->backend_owner.reset();
            storage->copy_to_host = {};
            storage->bytes.resize(byte_size);
            if (captured_with_cuda) {
                const std::uint32_t index = static_cast<std::uint32_t>(output);
                if (!captured_with_cuda || cuda_frame.copy_to_host == nullptr ||
                    !cuda_frame.copy_to_host(index, storage->bytes.data(), storage->bytes.size())) {
                    throw std::runtime_error(std::string("failed to read CUDA render output '") +
                                             RenderOutputTypeName(output) + "'");
                }
            } else if (!render_server->ReadViewportOutput(
                               viewport_, output, storage->bytes.data(), storage->bytes.size(), true)) {
                throw std::runtime_error(std::string("failed to read render output '") +
                                         RenderOutputTypeName(output) + "'");
            }
        } else {
            const std::uint32_t index = static_cast<std::uint32_t>(output);
            const RendererRenderProductBuffer& backend_buffer = cuda_frame.buffers[index];
            if (backend_buffer.device_pointer == nullptr || backend_buffer.allocation_size == 0) {
                throw std::runtime_error(std::string("CUDA renderer did not return output '") +
                                         RenderOutputTypeName(output) + "'");
            }
            storage->bytes.clear();
            storage->device_pointer = backend_buffer.device_pointer;
            storage->allocation_size = backend_buffer.allocation_size;
            storage->pixel_stride_bytes = backend_buffer.pixel_stride_bytes;
            storage->device_id = cuda_frame.device_id;
            storage->backend_owner = cuda_frame.owner;
            storage->copy_to_host = [copy = cuda_frame.copy_to_host, index](void* destination,
                                                                            std::size_t size) {
                return copy != nullptr && copy(index, destination, size);
            };
        }
        frame->buffers_.emplace(output,
                                std::shared_ptr<RenderBuffer>(new RenderBuffer(
                                        output,
                                        device_,
                                        desc_.width,
                                        desc_.height,
                                        storage,
                                        lease)));
    }
    return frame;
}

namespace {

CapturedCameraPose BuildLiveCameraPose(const Camera3D& camera) {
    CapturedCameraPose pose;
    pose.camera_id = camera.GetInstanceId();
    pose.name = camera.GetName();
    pose.scene_path = camera.GetName();
    pose.frame_id = camera.GetFrameId().empty() ? camera.GetName() : camera.GetFrameId();
    pose.orthographic = camera.GetProjectionType() == Camera3D::ProjectionType::Orthogonal;
    pose.ortho_size = static_cast<double>(camera.GetOrthoSize());
    pose.intrinsics = camera.ComputeIntrinsics();
    pose.extrinsics = camera.ComputeExtrinsics();
    pose.stereo_baseline_m = static_cast<double>(camera.GetStereoBaseline());
    return pose;
}

CapturedCameraPose ResolveCameraPoseForSnapshot(const ObservationSceneSnapshot& snapshot,
                                                ObjectID camera_id,
                                                const char* role_label) {
    if (const CapturedCameraPose* captured = snapshot.FindCameraById(camera_id)) {
        return *captured;
    }
    throw std::runtime_error(
            std::string(role_label) +
            " camera (id=" + std::to_string(static_cast<std::uint64_t>(camera_id)) +
            ") is missing from the provided ObservationSceneSnapshot");
}

CameraObservationMetadata BuildMetadataFromSnapshot(const ObservationSceneSnapshot& snapshot,
                                                    const CapturedCameraPose& pose,
                                                    int width,
                                                    int height,
                                                    const CameraExtrinsics& extrinsics,
                                                    double stereo_baseline_m,
                                                    std::string stereo_pair_id,
                                                    std::string frame_id_override = {}) {
    CameraObservationMetadata meta;
    meta.camera_name = pose.name;
    meta.camera_path = pose.scene_path;
    meta.frame_id = frame_id_override.empty() ? pose.frame_id : std::move(frame_id_override);
    meta.simulation_time = snapshot.simulation_time;
    meta.simulation_tick = snapshot.simulation_tick;
    meta.simulation_epoch = snapshot.simulation_epoch;
    meta.environment_epoch = snapshot.environment_epoch;
    meta.environment_id = snapshot.environment_id;
    meta.has_simulation_state = snapshot.has_simulation_state;
    meta.intrinsics = pose.ComputeIntrinsicsForResolution(width, height);
    meta.extrinsics = extrinsics;
    meta.stereo_baseline_m = stereo_baseline_m;
    meta.stereo_pair_id = std::move(stereo_pair_id);
    return meta;
}

} // namespace

CameraSensor::CameraSensor(Camera3D* camera, Node* root, RenderProductDesc desc)
    : camera_id_(camera != nullptr ? camera->GetInstanceId() : ObjectID()),
      root_id_(root != nullptr ? root->GetInstanceId() : ObjectID()),
      render_product_(std::make_shared<RenderProduct>(std::move(desc))) {
    if (camera == nullptr || root == nullptr ||
        camera->IsDeletedInUndo() || root->IsDeletedInUndo()) {
        throw std::invalid_argument("camera sensor requires a camera and scene root");
    }
}

std::shared_ptr<RenderFrame> CameraSensor::Capture() {
    auto* camera = Object::PointerCastTo<Camera3D>(ObjectDB::GetInstance(camera_id_));
    auto* root = Object::PointerCastTo<Node>(ObjectDB::GetInstance(root_id_));
    if (camera == nullptr || root == nullptr ||
        camera->IsDeletedInUndo() || root->IsDeletedInUndo()) {
        throw std::runtime_error("camera sensor camera or scene root is no longer valid");
    }

    ObservationSceneSnapshot snapshot = CaptureObservationSnapshot(root);
    if (snapshot.FindCameraById(camera_id_) == nullptr) {
        snapshot.cameras.push_back(BuildLiveCameraPose(*camera));
    }
    return Capture(snapshot);
}

std::shared_ptr<RenderFrame> CameraSensor::Capture(const ObservationSceneSnapshot& snapshot) {
    const CapturedCameraPose pose =
            ResolveCameraPoseForSnapshot(snapshot, camera_id_, "camera sensor");
    const RenderProductDesc& desc = render_product_->GetDesc();
    const RenderViewMode view_mode = desc.mode == RenderProductMode::Minimal
                                             ? RenderViewMode::Minimal
                                             : RenderViewMode::Viewport;
    const RenderViewSnapshot view =
            CaptureRenderViewSnapshot(pose, desc.width, desc.height, view_mode);
    const CameraObservationMetadata metadata = BuildMetadataFromSnapshot(
            snapshot, pose, desc.width, desc.height, pose.extrinsics, pose.stereo_baseline_m, {});
    return render_product_->Capture(snapshot.render_scene, view, metadata);
}

std::shared_ptr<RenderProduct> CameraSensor::GetRenderProduct() const { return render_product_; }
ObjectID CameraSensor::GetCameraId() const { return camera_id_; }

StereoCameraSensor::StereoCameraSensor(Camera3D* stereo_camera,
                                       Node* root,
                                       RenderProductDesc desc,
                                       double baseline_override_m)
    : left_camera_id_(stereo_camera != nullptr ? stereo_camera->GetInstanceId() : ObjectID()),
      right_camera_id_(left_camera_id_),
      root_id_(root != nullptr ? root->GetInstanceId() : ObjectID()),
      symmetric_single_camera_(true),
      baseline_override_m_(baseline_override_m),
      left_product_(std::make_shared<RenderProduct>(desc)),
      right_product_(std::make_shared<RenderProduct>(std::move(desc))) {
    if (stereo_camera == nullptr || root == nullptr ||
        stereo_camera->IsDeletedInUndo() || root->IsDeletedInUndo()) {
        throw std::invalid_argument("stereo camera sensor requires a valid camera and scene root");
    }
    const double effective_baseline =
            baseline_override_m_ >= 0.0 ? baseline_override_m_
                                        : static_cast<double>(stereo_camera->GetStereoBaseline());
    if (!std::isfinite(effective_baseline) || effective_baseline <= 0.0) {
        throw std::invalid_argument(
                "single-camera stereo sensor requires a positive stereo_baseline or baseline override");
    }
}

StereoCameraSensor::StereoCameraSensor(Camera3D* left_camera,
                                       Camera3D* right_camera,
                                       Node* root,
                                       RenderProductDesc desc)
    : left_camera_id_(left_camera != nullptr ? left_camera->GetInstanceId() : ObjectID()),
      right_camera_id_(right_camera != nullptr ? right_camera->GetInstanceId() : ObjectID()),
      root_id_(root != nullptr ? root->GetInstanceId() : ObjectID()),
      symmetric_single_camera_(false),
      baseline_override_m_(-1.0),
      left_product_(std::make_shared<RenderProduct>(desc)),
      right_product_(std::make_shared<RenderProduct>(std::move(desc))) {
    if (left_camera == nullptr || right_camera == nullptr || root == nullptr ||
        left_camera->IsDeletedInUndo() || right_camera->IsDeletedInUndo() ||
        root->IsDeletedInUndo()) {
        throw std::invalid_argument("dual stereo camera sensor requires valid left/right cameras and scene root");
    }
    if (left_camera == right_camera) {
        throw std::invalid_argument("dual stereo camera sensor requires two distinct Camera3D nodes");
    }
}

StereoCameraFrame StereoCameraSensor::Capture() {
    auto* root = Object::PointerCastTo<Node>(ObjectDB::GetInstance(root_id_));
    auto* left_camera = Object::PointerCastTo<Camera3D>(ObjectDB::GetInstance(left_camera_id_));
    Camera3D* right_camera = symmetric_single_camera_
                                     ? left_camera
                                     : Object::PointerCastTo<Camera3D>(ObjectDB::GetInstance(right_camera_id_));
    if (root == nullptr || root->IsDeletedInUndo() ||
        left_camera == nullptr || left_camera->IsDeletedInUndo() ||
        right_camera == nullptr || right_camera->IsDeletedInUndo()) {
        throw std::runtime_error("stereo camera sensor camera or scene root is no longer valid");
    }
    ObservationSceneSnapshot snapshot = CaptureObservationSnapshot(root);
    if (snapshot.FindCameraById(left_camera_id_) == nullptr) {
        snapshot.cameras.push_back(BuildLiveCameraPose(*left_camera));
    }
    if (!symmetric_single_camera_ && snapshot.FindCameraById(right_camera_id_) == nullptr) {
        snapshot.cameras.push_back(BuildLiveCameraPose(*right_camera));
    }
    return Capture(snapshot);
}

StereoCameraFrame StereoCameraSensor::Capture(const ObservationSceneSnapshot& snapshot) {
    const RenderProductDesc& desc = left_product_->GetDesc();
    const RenderViewMode view_mode = desc.mode == RenderProductMode::Minimal
                                             ? RenderViewMode::Minimal
                                             : RenderViewMode::Viewport;

    StereoCameraFrame result;
    result.simulation_time = snapshot.simulation_time;
    result.simulation_tick = snapshot.simulation_tick;
    result.simulation_epoch = snapshot.simulation_epoch;
    result.environment_epoch = snapshot.environment_epoch;
    result.environment_id = snapshot.environment_id;
    result.has_simulation_state = snapshot.has_simulation_state;

    if (symmetric_single_camera_) {
        const CapturedCameraPose rig_pose =
                ResolveCameraPoseForSnapshot(snapshot, left_camera_id_, "stereo");
        const double baseline = baseline_override_m_ >= 0.0
                                        ? baseline_override_m_
                                        : rig_pose.stereo_baseline_m;
        if (!std::isfinite(baseline) || baseline <= 0.0) {
            throw std::runtime_error("stereo camera baseline must be finite and positive");
        }
        const CameraExtrinsics left_ext =
                rig_pose.ComputeStereoEyeExtrinsics(StereoEye::Left, baseline);
        const CameraExtrinsics right_ext =
                rig_pose.ComputeStereoEyeExtrinsics(StereoEye::Right, baseline);

        CapturedCameraPose left_pose = rig_pose;
        left_pose.extrinsics = left_ext;
        CapturedCameraPose right_pose = rig_pose;
        right_pose.extrinsics = right_ext;

        const std::string pair_id = rig_pose.frame_id.empty() ? rig_pose.scene_path : rig_pose.frame_id;
        const CameraObservationMetadata left_meta = BuildMetadataFromSnapshot(
                snapshot, left_pose, desc.width, desc.height, left_ext, baseline, pair_id,
                pair_id + "/left");
        const CameraObservationMetadata right_meta = BuildMetadataFromSnapshot(
                snapshot, right_pose, desc.width, desc.height, right_ext, baseline, pair_id,
                pair_id + "/right");

        const RenderViewSnapshot left_view =
                CaptureRenderViewSnapshot(left_pose, desc.width, desc.height, view_mode);
        const RenderViewSnapshot right_view =
                CaptureRenderViewSnapshot(right_pose, desc.width, desc.height, view_mode);

        result.left = left_product_->Capture(snapshot.render_scene, left_view, left_meta);
        result.right = right_product_->Capture(snapshot.render_scene, right_view, right_meta);
        result.pair_id = pair_id;
        result.baseline_m = baseline;
        result.left_from_right_optical =
                RigidTransformInverse(left_ext.world_from_optical) * right_ext.world_from_optical;
        result.left_from_right_opencv =
                RigidTransformInverse(left_ext.world_from_opencv) * right_ext.world_from_opencv;
        return result;
    }

    const CapturedCameraPose left_pose =
            ResolveCameraPoseForSnapshot(snapshot, left_camera_id_, "stereo left");
    const CapturedCameraPose right_pose =
            ResolveCameraPoseForSnapshot(snapshot, right_camera_id_, "stereo right");
    const double baseline =
            (right_pose.extrinsics.world_position - left_pose.extrinsics.world_position).norm();
    const std::string pair_id = left_pose.frame_id + "|" + right_pose.frame_id;

    const CameraObservationMetadata left_meta = BuildMetadataFromSnapshot(
            snapshot, left_pose, desc.width, desc.height, left_pose.extrinsics, baseline, pair_id);
    const CameraObservationMetadata right_meta = BuildMetadataFromSnapshot(
            snapshot, right_pose, desc.width, desc.height, right_pose.extrinsics, baseline, pair_id);

    const RenderViewSnapshot left_view =
            CaptureRenderViewSnapshot(left_pose, desc.width, desc.height, view_mode);
    const RenderViewSnapshot right_view =
            CaptureRenderViewSnapshot(right_pose, desc.width, desc.height, view_mode);

    result.left = left_product_->Capture(snapshot.render_scene, left_view, left_meta);
    result.right = right_product_->Capture(snapshot.render_scene, right_view, right_meta);
    result.pair_id = pair_id;
    result.baseline_m = baseline;
    result.left_from_right_optical =
            RigidTransformInverse(left_pose.extrinsics.world_from_optical) *
            right_pose.extrinsics.world_from_optical;
    result.left_from_right_opencv =
            RigidTransformInverse(left_pose.extrinsics.world_from_opencv) *
            right_pose.extrinsics.world_from_opencv;
    return result;
}

std::shared_ptr<RenderProduct> StereoCameraSensor::GetLeftRenderProduct() const {
    return left_product_;
}

std::shared_ptr<RenderProduct> StereoCameraSensor::GetRightRenderProduct() const {
    return right_product_;
}

} // namespace gobot
