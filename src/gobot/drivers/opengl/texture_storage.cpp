/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-6-13
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/drivers/opengl/texture_storage.hpp"
#include "gobot/scene/resources/texture.hpp"

#include <stb_image.h>
#include <gli/gli.hpp>
#include <gli/texture2d.hpp>

#include <algorithm>
#include <array>
#include <cstring>

namespace gobot::opengl {

TextureStorage *TextureStorage::s_singleton = nullptr;

const GLuint TextureStorage::s_system_fbo = 0;

static const GLenum s_cube_side_enum[6] = {
        GL_TEXTURE_CUBE_MAP_NEGATIVE_X,
        GL_TEXTURE_CUBE_MAP_POSITIVE_X,
        GL_TEXTURE_CUBE_MAP_NEGATIVE_Y,
        GL_TEXTURE_CUBE_MAP_POSITIVE_Y,
        GL_TEXTURE_CUBE_MAP_NEGATIVE_Z,
        GL_TEXTURE_CUBE_MAP_POSITIVE_Z,
};

TextureStorage* TextureStorage::GetInstance() {
    return s_singleton;
}

TextureStorage::TextureStorage() {
    s_singleton = this;
}

TextureStorage::~TextureStorage() {
    s_singleton = nullptr;

}

void* TextureStorage::GetTextureNativeHandle(RID rid) {
    auto* texture = GetTexture(rid);
    return texture ? reinterpret_cast<void*>(static_cast<std::uintptr_t>(texture->tex_id)) : nullptr;
}

void TextureStorage::TextureSetLinearFilter(RID rid, bool linear) {
    auto* texture = GetTexture(rid);
    if (!texture) return;
    glTextureParameteri(texture->tex_id, GL_TEXTURE_MIN_FILTER, linear ? GL_LINEAR : GL_NEAREST);
    glTextureParameteri(texture->tex_id, GL_TEXTURE_MAG_FILTER, linear ? GL_LINEAR : GL_NEAREST);
}

RID TextureStorage::TextureAllocate() {
    return texture_owner_.AllocateRID();
}

void TextureStorage::TextureFree(RID p_rid) {
    Texture *t = texture_owner_.GetOrNull(p_rid);
    ERR_FAIL_COND(!t);
    ERR_FAIL_COND(t->is_render_target);

    if (t->tex_id != 0) {
        glDeleteTextures(1, &t->tex_id);
        t->tex_id = 0;
    }

    texture_owner_.Free(p_rid);
}

RID TextureStorage::RenderTargetCreate() {
    RenderTarget render_target;

    Texture t;
    t.active = true;
    t.is_render_target = true;

    render_target.texture = texture_owner_.MakeRID(t);
    RID render_target_rid = render_target_owner_.MakeRID(render_target);
    if (Texture* texture = GetTexture(render_target.texture)) {
        texture->render_target = render_target_owner_.GetOrNull(render_target_rid);
    }
    return render_target_rid;
}

void TextureStorage::RenderTargetFree(RID p_rid) {
    RenderTarget *rt = render_target_owner_.GetOrNull(p_rid);
    ClearRenderTarget(rt);

    Texture *t = GetTexture(rt->texture);
    if (t) {
        t->is_render_target = false;
    }
    if (rt->texture.IsValid()) {
        texture_owner_.Free(rt->texture);
        rt->texture = RID();
    }
    render_target_owner_.Free(p_rid);
}

void TextureStorage::ClearRenderTarget(RenderTarget *rt) {
    // there is nothing to clear when DIRECT_TO_SCREEN is used
    if (rt->direct_to_screen) {
        return;
    }

    if (rt->fbo) {
        glDeleteFramebuffers(1, &rt->fbo);
        rt->fbo = 0;
    }

    if (rt->texture.IsValid()) {
        Texture *tex = GetTexture(rt->texture);
        tex->width = 0;
        tex->height = 0;
        tex->active = false;
        tex->render_target = nullptr;
        tex->is_render_target = false;
        tex->tex_id = 0;
    }

    if (rt->color) {
        glDeleteTextures(1, &rt->color);
    }
    rt->color = 0;

    const std::array<GLuint*, 4> aov_textures = {
            &rt->linear_depth,
            &rt->world_normal,
            &rt->instance_id,
            &rt->semantic_id};
    for (GLuint* texture : aov_textures) {
        if (*texture != 0) {
            glDeleteTextures(1, texture);
            *texture = 0;
        }
    }

    if (rt->depth) {
        glDeleteTextures(1, &rt->depth);
    }
    rt->depth = 0;
}

void TextureStorage::RenderTargetSetSize(RID p_render_target, int p_width, int p_height, uint32_t p_view_count) {
    RenderTarget *rt = render_target_owner_.GetOrNull(p_render_target);
    ERR_FAIL_COND(!rt);

    if (p_width == rt->size.x() && p_height == rt->size.y() && p_view_count == rt->view_count) {
        return;
    }

    ClearRenderTarget(rt);

    rt->size = Vector2i(p_width, p_height);
    rt->view_count = p_view_count;

    UpdateRenderTarget(rt);
}

void TextureStorage::RenderTargetSetOutputMask(RID p_render_target, std::uint32_t output_mask) {
    RenderTarget* rt = render_target_owner_.GetOrNull(p_render_target);
    ERR_FAIL_COND(!rt);
    constexpr std::uint32_t valid_mask = (1u << 5u) - 1u;
    output_mask &= valid_mask;
    ERR_FAIL_COND_MSG(output_mask == 0u, "Render target must request at least one output");
    if (rt->output_mask == output_mask) {
        return;
    }
    ClearRenderTarget(rt);
    rt->output_mask = output_mask;
    UpdateRenderTarget(rt);
}

void TextureStorage::Texture2DPlaceholderInitialize(RID texture) {
    //this could be better optimized to reuse an existing image , done this way
    //for now to get it working
    Ref<Image> image = MakeRef<Image>(4, 4, false, ImageFormat::RGBA8);
    image->Fill(Color(1, 0, 1, 1));
    Texture2DInitialize(texture, image);
}

void TextureStorage::TextureSetData(RID texture_id, const Ref<Image> &image, int layer) {
    TextureSetData(texture_id, image, layer, false);
}


void TextureStorage::TextureSetData(RID p_texture, const Ref<Image> &p_image, int p_layer, bool initialize) {
    Texture *texture = texture_owner_.GetOrNull(p_texture);

    ERR_FAIL_COND(!texture);
    if (texture->target == GL_TEXTURE_3D) {
        // Target is set to a 3D texture or array texture, exit early to avoid spamming errors
        return;
    }
    ERR_FAIL_COND(!texture->active);
    ERR_FAIL_COND(texture->is_render_target);
    ERR_FAIL_COND(!p_image.IsValid());
    ERR_FAIL_COND(texture->format != p_image->GetFormat());

    ERR_FAIL_COND(!p_image->GetWidth());
    ERR_FAIL_COND(!p_image->GetHeight());

    GLenum type;
    GLenum format;
    GLenum internal_format;
    bool compressed = false;

    ImageFormat real_format;
    Ref<Image> img = GetGLImageAndFormat(p_image, p_image->GetFormat(), real_format, format, internal_format, type, compressed,
                                         false);
    ERR_FAIL_COND(!img);

    std::vector<uint8_t> read = img->GetData();

    glTextureParameteri(texture->tex_id, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(texture->tex_id, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTextureParameteri(texture->tex_id, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTextureParameteri(texture->tex_id, GL_TEXTURE_WRAP_T, GL_REPEAT);

    int mipmaps = img->HasMipmaps() ? img->GetMipmapCount() + 1 : 1;

    int w = img->GetWidth();
    int h = img->GetHeight();

    int tsize = 0;

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    if (texture->target == GL_TEXTURE_2D_ARRAY) {
        ERR_FAIL_COND(p_layer < 0 || p_layer >= texture->layers);
        if (initialize) {
            glTextureStorage3D(texture->tex_id, mipmaps, internal_format, w, h, texture->layers);
        }
    } else if (initialize) {
        glTextureStorage2D(texture->tex_id, mipmaps, internal_format, w, h);
    }
    for (int i = 0; i < mipmaps; i++) {
        int size, ofs;
        img->GetMipmapOffsetAndSize(i, ofs, size);

        if (texture->target == GL_TEXTURE_2D_ARRAY) {
            glTextureSubImage3D(texture->tex_id, i, 0, 0, p_layer, w, h, 1, format, type, &read[ofs]);
        } else {
            glTextureSubImage2D(texture->tex_id, i, 0, 0, w, h, format, type, &read[ofs]);
        }

        tsize += size;

        w = std::max(1, w >> 1);
        h = std::max(1, h >> 1);
    }

    texture->total_data_size = tsize;

    texture->mipmaps = mipmaps;
}

void* TextureStorage::GetRenderTargetColorTextureNativeHandle(RID p_render_target){
    auto* rt = GetRenderTarget(p_render_target);
    ERR_FAIL_COND_V_MSG(!rt, nullptr, "Render target cannot be null");
    return reinterpret_cast<void*>(rt->color);
}

std::vector<std::uint8_t> TextureStorage::RenderTargetReadRgbPixels(RID p_render_target, bool p_flip_y) {
    auto* rt = GetRenderTarget(p_render_target);
    ERR_FAIL_COND_V_MSG(!rt, {}, "Render target cannot be null");
    ERR_FAIL_COND_V_MSG(rt->fbo == 0, {}, "Render target has no framebuffer");
    ERR_FAIL_COND_V_MSG(rt->size.x() <= 0 || rt->size.y() <= 0, {}, "Render target has no size");

    const int width = rt->size.x();
    const int height = rt->size.y();
    std::vector<std::uint8_t> bottom_left_data(static_cast<std::size_t>(width) * height * 3);

    GLint previous_read_framebuffer = 0;
    GLint previous_pack_alignment = 0;
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &previous_read_framebuffer);
    glGetIntegerv(GL_PACK_ALIGNMENT, &previous_pack_alignment);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, rt->fbo);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, bottom_left_data.data());

    glPixelStorei(GL_PACK_ALIGNMENT, previous_pack_alignment);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, static_cast<GLuint>(previous_read_framebuffer));

    if (!p_flip_y) {
        return bottom_left_data;
    }

    std::vector<std::uint8_t> top_left_data(bottom_left_data.size());
    const std::size_t row_bytes = static_cast<std::size_t>(width) * 3;
    for (int y = 0; y < height; ++y) {
        const std::size_t src = static_cast<std::size_t>(height - 1 - y) * row_bytes;
        const std::size_t dst = static_cast<std::size_t>(y) * row_bytes;
        std::copy_n(bottom_left_data.data() + src, row_bytes, top_left_data.data() + dst);
    }
    return top_left_data;
}

bool TextureStorage::RenderTargetReadOutput(RID p_render_target,
                                            RenderOutputType output,
                                            void* destination,
                                            std::size_t destination_size,
                                            bool p_flip_y) {
    auto* rt = GetRenderTarget(p_render_target);
    ERR_FAIL_COND_V_MSG(!rt, false, "Render target cannot be null");
    ERR_FAIL_COND_V_MSG(rt->fbo == 0, false, "Render target has no framebuffer");
    ERR_FAIL_COND_V_MSG(destination == nullptr, false, "Render output destination cannot be null");
    if (!RenderOutputMaskContains(rt->output_mask, output)) {
        return false;
    }

    const std::size_t row_bytes = static_cast<std::size_t>(rt->size.x()) *
                                  RenderOutputChannelCount(output) *
                                  RenderDataTypeSize(RenderOutputDataType(output));
    const std::size_t expected_size = row_bytes * static_cast<std::size_t>(rt->size.y());
    if (destination_size != expected_size) {
        return false;
    }

    GLenum pixel_format = GL_RGB;
    GLenum pixel_type = GL_UNSIGNED_BYTE;
    switch (output) {
        case RenderOutputType::Rgb:
            pixel_format = GL_RGB;
            pixel_type = GL_UNSIGNED_BYTE;
            break;
        case RenderOutputType::LinearDepth:
            pixel_format = GL_RED;
            pixel_type = GL_FLOAT;
            break;
        case RenderOutputType::WorldNormal:
            pixel_format = GL_RGB;
            pixel_type = GL_FLOAT;
            break;
        case RenderOutputType::InstanceId:
        case RenderOutputType::SemanticId:
            pixel_format = GL_RED_INTEGER;
            pixel_type = GL_UNSIGNED_INT;
            break;
    }

    GLint previous_read_framebuffer = 0;
    GLint previous_pack_alignment = 0;
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &previous_read_framebuffer);
    glGetIntegerv(GL_PACK_ALIGNMENT, &previous_pack_alignment);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, rt->fbo);
    glReadBuffer(GL_COLOR_ATTACHMENT0 + static_cast<GLenum>(output));
    glPixelStorei(GL_PACK_ALIGNMENT, 1);

    if (!p_flip_y) {
        glReadPixels(0, 0, rt->size.x(), rt->size.y(), pixel_format, pixel_type, destination);
    } else {
        std::vector<std::byte> bottom_left_data(expected_size);
        glReadPixels(0,
                     0,
                     rt->size.x(),
                     rt->size.y(),
                     pixel_format,
                     pixel_type,
                     bottom_left_data.data());
        auto* top_left_data = static_cast<std::byte*>(destination);
        for (int y = 0; y < rt->size.y(); ++y) {
            const std::size_t source = static_cast<std::size_t>(rt->size.y() - 1 - y) * row_bytes;
            const std::size_t target = static_cast<std::size_t>(y) * row_bytes;
            std::memcpy(top_left_data + target, bottom_left_data.data() + source, row_bytes);
        }
    }

    glPixelStorei(GL_PACK_ALIGNMENT, previous_pack_alignment);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, static_cast<GLuint>(previous_read_framebuffer));
    return glGetError() == GL_NO_ERROR;
}

void TextureStorage::Texture2DInitialize(RID texture_id, const Ref<Image> &image) {
    ERR_FAIL_COND(!image.IsValid());

    Texture texture;
    texture.width = image->GetWidth();
    texture.height = image->GetHeight();
    texture.mipmaps = image->GetMipmapCount() + 1;
    texture.format = image->GetFormat();
    texture.type = Texture::Type_2D;
    texture.target = GL_TEXTURE_2D;
    GetGLImageAndFormat(Ref<Image>(), texture.format, texture.real_format, texture.gl_format_cache,
                        texture.gl_internal_format_cache, texture.gl_type_cache, texture.compressed, false);
    texture.total_data_size = image->GetImageDataSize(texture.width, texture.height, texture.format, image->HasMipmaps());
    texture.active = true;
    glCreateTextures(GL_TEXTURE_2D, 1, &texture.tex_id);
    texture_owner_.InitializeRID(texture_id, texture);
    TextureSetData(texture_id, image, 0, true);
}


Ref<Image> TextureStorage::GetGLImageAndFormat(const Ref<Image> &p_image, ImageFormat p_format, ImageFormat &r_real_format,
                                               GLenum &r_gl_format, GLenum &r_gl_internal_format, GLenum &r_gl_type,
                                               bool &r_compressed, bool p_force_decompress) const {
    switch (p_format) {
        case ImageFormat::L8: {
            r_gl_internal_format = GL_R8;
			r_gl_format = GL_RED;
			r_gl_type = GL_UNSIGNED_BYTE;
        } break;
        case ImageFormat::LA8: {
            r_gl_internal_format = GL_RG8;
			r_gl_format = GL_RG;
			r_gl_type = GL_UNSIGNED_BYTE;
        } break;
        case ImageFormat::R8: {
            r_gl_internal_format = GL_R8;
            r_gl_format = GL_RED;
            r_gl_type = GL_UNSIGNED_BYTE;

        } break;
        case ImageFormat::RG8: {
            r_gl_internal_format = GL_RG8;
            r_gl_format = GL_RG;
            r_gl_type = GL_UNSIGNED_BYTE;

        } break;
        case ImageFormat::RGB8: {
            r_gl_internal_format = GL_RGB8;
            r_gl_format = GL_RGB;
            r_gl_type = GL_UNSIGNED_BYTE;

        } break;
        case ImageFormat::RGBA8: {
            r_gl_format = GL_RGBA;
            r_gl_internal_format = GL_RGBA8;
            r_gl_type = GL_UNSIGNED_BYTE;

        } break;
        case ImageFormat::RGBA4444: {
            r_gl_internal_format = GL_RGBA4;
            r_gl_format = GL_RGBA;
            r_gl_type = GL_UNSIGNED_SHORT_4_4_4_4;

        } break;
        case ImageFormat::RF: {
            r_gl_internal_format = GL_R32F;
            r_gl_format = GL_RED;
            r_gl_type = GL_FLOAT;

        } break;
        case ImageFormat::RGF: {
            r_gl_internal_format = GL_RG32F;
            r_gl_format = GL_RG;
            r_gl_type = GL_FLOAT;

        } break;
        case ImageFormat::RGBF: {
            r_gl_internal_format = GL_RGB32F;
            r_gl_format = GL_RGB;
            r_gl_type = GL_FLOAT;

        } break;
        case ImageFormat::RGBAF: {
            r_gl_internal_format = GL_RGBA32F;
            r_gl_format = GL_RGBA;
            r_gl_type = GL_FLOAT;

        } break;
        case ImageFormat::RH: {
            r_gl_internal_format = GL_R16F;
            r_gl_format = GL_RED;
            r_gl_type = GL_HALF_FLOAT;
        } break;
        case ImageFormat::RGH: {
            r_gl_internal_format = GL_RG16F;
            r_gl_format = GL_RG;
            r_gl_type = GL_HALF_FLOAT;

        } break;
        case ImageFormat::RGBH: {
            r_gl_internal_format = GL_RGB16F;
            r_gl_format = GL_RGB;
            r_gl_type = GL_HALF_FLOAT;

        } break;
        case ImageFormat::RGBAH: {
            r_gl_internal_format = GL_RGBA16F;
            r_gl_format = GL_RGBA;
            r_gl_type = GL_HALF_FLOAT;

        } break;
        case ImageFormat::RGBE9995: {
            r_gl_internal_format = GL_RGB9_E5;
            r_gl_format = GL_RGB;
            r_gl_type = GL_UNSIGNED_INT_5_9_9_9_REV;

        } break;
        default: {
            ERR_FAIL_V_MSG(Ref<Image>(), fmt::format("Image Format: is not supported by the OpenGL46 Renderer",
                                                     magic_enum::enum_name(p_format).data()).data());
        }
    }


    return p_image;
}

// use OpenGL Direct State Access (DSA)
void TextureStorage::UpdateRenderTarget(RenderTarget* rt) {
    // do not allocate a render target with no size
    if (rt->size.x() <= 0 || rt->size.y() <= 0) {
        return;
    }

    // do not allocate a render target that is attached to the screen
    if (rt->direct_to_screen) {
        rt->fbo = s_system_fbo;
        return;
    }

    // GL_RGBA8 is supported by CUDA-OpenGL image interop and remains the
    // presentation texture for both raster and optional CUDA renderers.
    rt->color_internal_format = GL_RGBA8;
    rt->color_format = GL_RGBA;
    rt->color_type = GL_UNSIGNED_BYTE;
    rt->image_format = ImageFormat::RGBA8;

    // TODO(wqq): Do we need this.
//    glDisable(GL_SCISSOR_TEST);
//    glColorMask(1, 1, 1, 1);
//    glDepthMask(GL_FALSE);

    {
        // TODO(wqq) support use_multiview
        GLenum texture_target = GL_TEXTURE_2D;

        // create fbo
        glCreateFramebuffers(1, &rt->fbo);

        // Allocate only the requested color/AOV attachments. Output locations
        // remain fixed so one shader can serve viewports and render products.
        auto* texture = GetTexture(rt->texture);
        ERR_FAIL_COND(!texture);

        auto allocate_attachment = [&](RenderOutputType output,
                                       GLuint* handle,
                                       GLenum internal_format) {
            if (!RenderOutputMaskContains(rt->output_mask, output)) {
                return;
            }
            glCreateTextures(texture_target, 1, handle);
            glTextureParameteri(*handle, GL_TEXTURE_MAX_LEVEL, 0);
            glTextureParameteri(*handle, GL_TEXTURE_BASE_LEVEL, 0);
            glTextureParameteri(*handle, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTextureParameteri(*handle, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glTextureParameteri(*handle, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTextureParameteri(*handle, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glTextureStorage2D(*handle, 1, internal_format, rt->size.x(), rt->size.y());
            glNamedFramebufferTexture(rt->fbo,
                                      GL_COLOR_ATTACHMENT0 + static_cast<GLenum>(output),
                                      *handle,
                                      0);
        };

        allocate_attachment(RenderOutputType::Rgb, &rt->color, GL_RGBA8);
        allocate_attachment(RenderOutputType::LinearDepth, &rt->linear_depth, GL_R32F);
        allocate_attachment(RenderOutputType::WorldNormal, &rt->world_normal, GL_RGB32F);
        allocate_attachment(RenderOutputType::InstanceId, &rt->instance_id, GL_R32UI);
        allocate_attachment(RenderOutputType::SemanticId, &rt->semantic_id, GL_R32UI);

        std::array<GLenum, 5> draw_buffers{};
        draw_buffers.fill(GL_NONE);
        for (std::uint32_t index = 0; index < draw_buffers.size(); ++index) {
            const auto output = static_cast<RenderOutputType>(index);
            if (RenderOutputMaskContains(rt->output_mask, output)) {
                draw_buffers[index] = GL_COLOR_ATTACHMENT0 + index;
            }
        }
        glNamedFramebufferDrawBuffers(rt->fbo,
                                      static_cast<GLsizei>(draw_buffers.size()),
                                      draw_buffers.data());

        // init attachment depth
        glCreateTextures(texture_target, 1, &rt->depth);

        glTextureParameteri(rt->depth, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTextureParameteri(rt->depth, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTextureParameteri(rt->depth, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTextureParameteri(rt->depth, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        glTextureStorage2D(rt->depth, 1, GL_DEPTH_COMPONENT24, rt->size.x(), rt->size.y());
        glNamedFramebufferTexture(rt->fbo, GL_DEPTH_ATTACHMENT, rt->depth, 0);

        GLenum status = glCheckNamedFramebufferStatus(rt->fbo, GL_FRAMEBUFFER);
        if (status != GL_FRAMEBUFFER_COMPLETE) {
            const int width = rt->size.x();
            const int height = rt->size.y();
            const GLuint color_internal_format = rt->color_internal_format;
            const GLuint depth_internal_format = GL_DEPTH_COMPONENT24;
            // bind to default frame buffer
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            ClearRenderTarget(rt);
            rt->size.x() = 0;
            rt->size.y() = 0;
            LOG_WARN("Could not create render target, status: {}, size: {}x{}, color format: 0x{:X}, depth format: 0x{:X}",
                     GetFramebufferError(status),
                     width,
                     height,
                     color_internal_format,
                     depth_internal_format);
            return;
        }

        texture->is_render_target = true;
        texture->render_target = rt;
        texture->tex_id = rt->color;
        texture->active = rt->color != 0;
    }

    const std::array<float, 4> zero_float{0.0f, 0.0f, 0.0f, 0.0f};
    const std::array<float, 4> inf_depth{std::numeric_limits<float>::infinity(), 0.0f, 0.0f, 0.0f};
    const std::array<std::uint32_t, 4> zero_uint{0u, 0u, 0u, 0u};
    if (rt->color != 0) {
        glClearNamedFramebufferfv(rt->fbo, GL_COLOR, static_cast<GLint>(RenderOutputType::Rgb), zero_float.data());
    }
    if (rt->linear_depth != 0) {
        glClearNamedFramebufferfv(rt->fbo, GL_COLOR, static_cast<GLint>(RenderOutputType::LinearDepth), inf_depth.data());
    }
    if (rt->world_normal != 0) {
        glClearNamedFramebufferfv(rt->fbo, GL_COLOR, static_cast<GLint>(RenderOutputType::WorldNormal), zero_float.data());
    }
    if (rt->instance_id != 0) {
        glClearNamedFramebufferuiv(rt->fbo, GL_COLOR, static_cast<GLint>(RenderOutputType::InstanceId), zero_uint.data());
    }
    if (rt->semantic_id != 0) {
        glClearNamedFramebufferuiv(rt->fbo, GL_COLOR, static_cast<GLint>(RenderOutputType::SemanticId), zero_uint.data());
    }
    if (rt->depth != 0) {
        const float clear_depth = 1.0f;
        glClearNamedFramebufferfv(rt->fbo, GL_DEPTH, 0, &clear_depth);
    }
}

/// Draw a checkerboard on a pre-allocated square RGB image.
static uint8_t* GenerateDefaultCheckerboardImage(int* width, int* height)
{
    const int w = 128;
    const int h = 128;

    uint8_t* imgData = (uint8_t*)malloc(w * h * 3); // stbi_load() uses malloc(), so this is safe

    assert(imgData && w > 0 && h > 0);
    assert(w == h);

    if (!imgData || w <= 0 || h <= 0) return nullptr;
    if (w != h) return nullptr;

    for (int i = 0; i < w * h; i++)
    {
        const int row = i / w;
        const int col = i % w;
        imgData[i * 3 + 0] = imgData[i * 3 + 1] = imgData[i * 3 + 2] = 0xFF * ((row + col) % 2);
    }

    if (width) *width = w;
    if (height) *height = h;

    return imgData;
}



}
