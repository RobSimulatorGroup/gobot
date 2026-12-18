/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-2-17
 * SPDX-License-Identifier: Apache-2.0
 */

#include "gobot/scene/scene_initializer.hpp"
#include <mutex>
#include "gobot/core/io/resource_format_mesh.hpp"
#include "gobot/core/io/resource_format_gaussian_splat.hpp"
#include "gobot/core/io/resource_format_mjcf.hpp"
#include "gobot/core/io/python_script.hpp"
#include "gobot/core/io/resource_format_scene.hpp"
#include "gobot/core/io/resource_format_urdf.hpp"
#include "gobot/core/io/resource_format_usd.hpp"
#include "gobot/scene/resources/shader.hpp"

namespace gobot {

static Ref<ResourceFormatSaverScene> s_resource_saver_scene = nullptr;
static Ref<ResourceFormatSaverPLY> s_resource_saver_ply = nullptr;
static Ref<ResourceFormatLoaderScene> s_resource_loader_scene = nullptr;
static Ref<ResourceFormatLoaderMesh> s_resource_loader_mesh = nullptr;
static Ref<ResourceFormatLoaderGaussianSplat> s_resource_loader_gaussian_splat = nullptr;
static Ref<ResourceFormatLoaderMJCF> s_resource_loader_mjcf = nullptr;
static Ref<ResourceFormatLoaderShader> s_resource_loader_shader = nullptr;
static Ref<ResourceFormatLoaderURDF> s_resource_loader_urdf = nullptr;
static Ref<ResourceFormatLoaderUSD> s_resource_loader_usd = nullptr;
static Ref<ResourceFormatLoaderPythonScript> s_resource_loader_python_script = nullptr;


// Editor and embedded Python share the same format registry.
static std::mutex s_initializer_mutex;
static std::size_t s_initializer_users = 0;

void SceneInitializer::Init() {
    std::lock_guard<std::mutex> lock(s_initializer_mutex);
    if (s_initializer_users++ != 0) return;
    s_resource_saver_scene = MakeRef<ResourceFormatSaverScene>();
    ResourceSaver::AddResourceFormatSaver(s_resource_saver_scene, true);

    s_resource_saver_ply = MakeRef<ResourceFormatSaverPLY>();
    ResourceSaver::AddResourceFormatSaver(s_resource_saver_ply, true);

    s_resource_loader_scene = MakeRef<ResourceFormatLoaderScene>();
    ResourceLoader::AddResourceFormatLoader(s_resource_loader_scene, true);

    s_resource_loader_usd = MakeRef<ResourceFormatLoaderUSD>();
    ResourceLoader::AddResourceFormatLoader(s_resource_loader_usd, true);

    s_resource_loader_mesh = MakeRef<ResourceFormatLoaderMesh>();
    ResourceLoader::AddResourceFormatLoader(s_resource_loader_mesh, true);

    s_resource_loader_gaussian_splat = MakeRef<ResourceFormatLoaderGaussianSplat>();
    ResourceLoader::AddResourceFormatLoader(s_resource_loader_gaussian_splat, true);

    s_resource_loader_mjcf = MakeRef<ResourceFormatLoaderMJCF>();
    ResourceLoader::AddResourceFormatLoader(s_resource_loader_mjcf, true);

    s_resource_loader_urdf = MakeRef<ResourceFormatLoaderURDF>();
    ResourceLoader::AddResourceFormatLoader(s_resource_loader_urdf, true);

    s_resource_loader_shader = MakeRef<ResourceFormatLoaderShader>();
    ResourceLoader::AddResourceFormatLoader(s_resource_loader_shader, true);

    s_resource_loader_python_script = MakeRef<ResourceFormatLoaderPythonScript>();
    ResourceLoader::AddResourceFormatLoader(s_resource_loader_python_script, true);
}

void SceneInitializer::Destroy() {
    std::lock_guard<std::mutex> lock(s_initializer_mutex);
    if (s_initializer_users == 0 || --s_initializer_users != 0) return;
    ResourceSaver::RemoveResourceFormatSaver(s_resource_saver_ply);
    s_resource_saver_ply.Reset();

    ResourceSaver::RemoveResourceFormatSaver(s_resource_saver_scene);
    s_resource_saver_scene.Reset();

    ResourceLoader::RemoveResourceFormatLoader(s_resource_loader_scene);
    s_resource_loader_scene.Reset();

    ResourceLoader::RemoveResourceFormatLoader(s_resource_loader_usd);
    s_resource_loader_usd.Reset();

    ResourceLoader::RemoveResourceFormatLoader(s_resource_loader_mesh);
    s_resource_loader_mesh.Reset();

    ResourceLoader::RemoveResourceFormatLoader(s_resource_loader_gaussian_splat);
    s_resource_loader_gaussian_splat.Reset();

    ResourceLoader::RemoveResourceFormatLoader(s_resource_loader_mjcf);
    s_resource_loader_mjcf.Reset();

    ResourceLoader::RemoveResourceFormatLoader(s_resource_loader_urdf);
    s_resource_loader_urdf.Reset();

    ResourceLoader::RemoveResourceFormatLoader(s_resource_loader_shader);
    s_resource_loader_shader.Reset();

    ResourceLoader::RemoveResourceFormatLoader(s_resource_loader_python_script);
    s_resource_loader_python_script.Reset();
}

}
