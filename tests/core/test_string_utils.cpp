/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-1-15
 * SPDX-License-Identifier: Apache-2.0
 */

#include <filesystem>
#include <gtest/gtest.h>
#include <gobot/core/config/project_setting.hpp>
#include <gobot/core/string_utils.hpp>
#include <gobot/log.hpp>

TEST(TestStringUtils, test_get_file_extension) {
    ASSERT_TRUE(gobot::GetFileExtension("1111.json") == "json");
    ASSERT_TRUE(gobot::GetFileExtension("res://1111.json") == "json");
    EXPECT_EQ(gobot::GetFileExtension(""), "");
    EXPECT_EQ(gobot::GetFileExtension("Makefile"), "");
    EXPECT_EQ(gobot::GetFileExtension("/tmp/dir/file"), "");
    EXPECT_EQ(gobot::GetFileExtension("/tmp/dir.v1/file"), "");
    EXPECT_EQ(gobot::GetFileExtension(".bashrc"), "");
    EXPECT_EQ(gobot::GetFileExtension("file."), "");
    EXPECT_EQ(gobot::GetFileExtension("archive.tar.gz"), "gz");
}

TEST(TestStringUtils, test_case_conversion) {
    ASSERT_EQ(gobot::ToLower("AbC.JSON"), "abc.json");
    ASSERT_EQ(gobot::ToUpper("AbC.json"), "ABC.JSON");
}

TEST(TestStringUtils, test_is_absolute_path) {
    ASSERT_FALSE(gobot::IsAbsolutePath(""));
    ASSERT_TRUE(gobot::IsAbsolutePath("/"));
    ASSERT_TRUE(gobot::IsAbsolutePath("/1111"));
    ASSERT_TRUE(gobot::IsAbsolutePath("C:/1111.json"));
    ASSERT_TRUE(gobot::IsAbsolutePath("C:\\1111.json"));
}

TEST(TestStringUtils, test_simplify_path) {
    ASSERT_TRUE(gobot::SimplifyPath("/usr/lib/../") == "/usr");
    ASSERT_TRUE(gobot::SimplifyPath("res://test.jscn") == "res://test.jscn");
    ASSERT_TRUE(gobot::SimplifyPath("/usr/lib/./dpkg") == "/usr/lib/dpkg");
    ASSERT_TRUE(gobot::SimplifyPath("res://font/test/../") == "res://font");
    ASSERT_TRUE(gobot::SimplifyPath("res://font/./test.jscn") == "res://font/test.jscn");
    EXPECT_EQ(gobot::SimplifyPath("res://a\\b\\c.jscn"), "res://a/b/c.jscn");
    EXPECT_EQ(gobot::SimplifyPath("a\\b\\..\\c.jscn"), "a/c.jscn");
}

TEST(TestStringUtils, test_normalize_and_resolve_external_resource_path) {
    const std::filesystem::path project_dir =
            std::filesystem::temp_directory_path() / "gobot_string_utils_proj";
    std::error_code ec;
    std::filesystem::create_directories(project_dir, ec);
    ASSERT_FALSE(ec);
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            std::error_code cleanup_ec;
            std::filesystem::remove_all(dir, cleanup_ec);
        }
    } cleanup{project_dir};

    gobot::ProjectSettings project_settings;
    ASSERT_TRUE(project_settings.SetProjectPath(project_dir.string()));
    gobot::ProjectSettings::Scope scope(&project_settings);

    EXPECT_EQ(gobot::NormalizeResourcePath("sub/A.jscn"), "res://sub/A.jscn");
    EXPECT_EQ(gobot::NormalizeResourcePath("./sub/A.jscn"), "res://sub/A.jscn");
    EXPECT_EQ(gobot::NormalizeResourcePath("sub\\deep\\A.jscn"), "res://sub/deep/A.jscn");
    EXPECT_EQ(gobot::NormalizeResourcePath("res://sub\\deep\\A.jscn"), "res://sub/deep/A.jscn");
    EXPECT_EQ(gobot::NormalizeResourcePath((project_dir / "sub" / "A.jscn").string()), "res://sub/A.jscn");
    EXPECT_EQ(gobot::NormalizeResourcePath("/tmp/outside/sub\\A.jscn"), "/tmp/outside/sub/A.jscn");

    EXPECT_EQ(gobot::ResolveExternalResourcePath("res://B.jscn", "sub\\A.jscn"), "res://sub/A.jscn");
    EXPECT_EQ(gobot::ResolveExternalResourcePath("res://B.jscn", "a\\b\\A.jscn"), "res://a/b/A.jscn");
    EXPECT_EQ(gobot::ResolveExternalResourcePath("res://dir1/B.jscn", "..\\sub\\A.jscn"), "res://sub/A.jscn");
    EXPECT_EQ(gobot::ResolveExternalResourcePath("res://dir1/B.jscn", "res://sub\\A.jscn"), "res://sub/A.jscn");
    EXPECT_EQ(gobot::ResolveExternalResourcePath("/tmp/outside/dir1/B.jscn", "..\\dir2\\A.jscn"),
              "/tmp/outside/dir2/A.jscn");

    const std::string expected_sub_a =
            (std::filesystem::weakly_canonical(project_dir) / "sub" / "A.jscn").lexically_normal().generic_string();
    EXPECT_EQ(gobot::ResolveAbsoluteResourcePath("sub/A.jscn"), expected_sub_a);
    EXPECT_EQ(gobot::ResolveAbsoluteResourcePath("res://sub\\A.jscn"), expected_sub_a);
    EXPECT_EQ(gobot::ResolveAbsoluteResourcePath((project_dir / "sub" / "A.jscn").string()), expected_sub_a);
    EXPECT_EQ(gobot::ResolveAbsoluteResourcePath("/tmp/outside/sub\\A.jscn"), "/tmp/outside/sub/A.jscn");

    gobot::ProjectSettings empty_project_settings(false);
    gobot::ProjectSettings::Scope empty_scope(&empty_project_settings);
    EXPECT_TRUE(gobot::ResolveAbsoluteResourcePath("res://does_not_exist_anywhere.jscn").empty());
    EXPECT_EQ(gobot::ResolveAbsoluteResourcePath("/tmp/outside/sub\\A.jscn"), "/tmp/outside/sub/A.jscn");
}

TEST(TestStringUtils, test_validate_local_path) {
    ASSERT_TRUE(gobot::ValidateLocalPath("font") == "res://font");
}

TEST(TestStringUtils, test_base_dir) {
    ASSERT_TRUE(gobot::GetBaseDir("font.json") == "");
    ASSERT_TRUE(gobot::GetBaseDir("C:\\font.json") == "C:\\");
    LOG_INFO("{}", gobot::GetBaseDir("/usr/lib/font.json"));
    ASSERT_TRUE(gobot::GetBaseDir("/usr/lib/font.json") == "/usr/lib");
}

TEST(TestStringUtils, test_path_join) {
    ASSERT_TRUE(gobot::PathJoin("/usr", "font.json") == "/usr/font.json");
    ASSERT_TRUE(gobot::PathJoin("/usr/", "font.json") == "/usr/font.json");
}

