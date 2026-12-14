/*
 * The gobot is a robot simulation platform.
 * Copyright(c) 2021-2026, RobSimulatorGroup, Qiqi Wu<1258552199@qq.com>.
 * This file is created by Qiqi Wu, 23-1-15
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <limits>
#include <set>

#include <gobot/core/io/resource.hpp>
#include <gobot/core/io/variant_serializer.hpp>
#include <gobot/core/math/geometry.hpp>
#include <gobot/core/math/matrix.hpp>
#include <gobot/core/registration.hpp>
#include <gobot/core/types.hpp>
#include <gobot/log.hpp>

namespace gobot {
struct VectorTestStruct {
  std::vector<int> test_int;
  std::vector<float> test_float;
  std::vector<std::string> test_string;
  std::map<std::string, int> labels;

  bool operator==(const VectorTestStruct& rhs) const = default;

  friend std::ostream& operator<<(std::ostream& os, const VectorTestStruct& data) {
    os << "VectorTestStruct: [";
    for (auto value : data.test_int) {
      os << " " << std::to_string(value);
    }

    for (auto value : data.test_float) {
      os << " " << std::to_string(value);
    }

    for (auto value : data.test_string) {
      os << " " << value;
    }

    return os << "]";
  }
};
}  // namespace gobot

GOBOT_REGISTRATION {
  Class_<VectorTestStruct>("VectorTestStruct")
      .constructor()(CtorAsObject)
      .property("test_int", &VectorTestStruct::test_int)
      .property("test_float", &VectorTestStruct::test_float)
      .property("test_string", &VectorTestStruct::test_string)
      .property("labels", &VectorTestStruct::labels);
}

TEST(TestVariantSerializer, test_primitive_type) {
  // test int
  {
    int i{1};
    auto json = gobot::VariantSerializer::VariantToJson(i);
    int i_2;
    gobot::Variant variant(i_2);
    ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(variant, json));
    ASSERT_TRUE(variant.get_value<int>() == i);
  }
  // test uint
  {
    uint16_t u16{1};
    auto json = gobot::VariantSerializer::VariantToJson(u16);
    uint16_t u16_2;
    gobot::Variant variant(u16_2);
    ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(variant, json));
    ASSERT_TRUE(variant.get_value<uint16_t>() == u16);
  }

  // test float/double
  {
    float f{0.1};
    auto json = gobot::VariantSerializer::VariantToJson(f);
    float f_2;
    gobot::Variant variant(f_2);
    ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(variant, json));
    ASSERT_TRUE(variant.get_value<float>() == f);
  }
  {
    gobot::Variant float_variant(0.0f);
    ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(float_variant, 1));
    EXPECT_FLOAT_EQ(float_variant.get_value<float>(), 1.0f);

    gobot::Variant double_variant(0.0);
    ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(double_variant, 2u));
    EXPECT_DOUBLE_EQ(double_variant.get_value<double>(), 2.0);
  }

  // test std::string
  {
    std::string str{"111"};
    auto json = gobot::VariantSerializer::VariantToJson(str);
    std::string str_2;
    gobot::Variant variant(str_2);
    ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(variant, json));
    ASSERT_TRUE(variant.get_value<std::string>() == str);
  }


  // test gobot::String
  {
    std::string str{"111"};
    auto json = gobot::VariantSerializer::VariantToJson(str);
      std::string str_2;
    gobot::Variant variant(str_2);
    ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(variant, json));
    ASSERT_TRUE(variant.get_value<std::string>() == str);
  }

  // test enum
  {
    gobot::PropertyUsageFlags flags{gobot::PropertyUsageFlags::Editor};
    auto json = gobot::VariantSerializer::VariantToJson(flags);
    gobot::PropertyUsageFlags flags_2;
    gobot::Variant variant(flags_2);
    ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(variant, json));
    ASSERT_TRUE(variant.get_value<gobot::PropertyUsageFlags>() == flags);
  }
}

TEST(TestVariantSerializer, rejects_out_of_range_integer_conversion) {
  gobot::Variant int8_variant(int8_t{});
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(int8_variant, 128));

  gobot::Variant uint8_variant(uint8_t{});
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(uint8_variant, -1));

  gobot::Variant int64_variant(int64_t{});
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(
      int64_variant,
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1));

  gobot::Variant float_variant(0.0f);
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(float_variant, 1e60));
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(float_variant, -1e60));
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(float_variant, 3.4028236e38));
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(float_variant, -3.4028236e38));
  EXPECT_FLOAT_EQ(float_variant.get_value<float>(), 0.0f);
  EXPECT_TRUE(gobot::VariantSerializer::JsonToVariant(float_variant, 3.4028235e38));
  EXPECT_FLOAT_EQ(float_variant.get_value<float>(), std::numeric_limits<float>::max());
  EXPECT_TRUE(gobot::VariantSerializer::JsonToVariant(float_variant, -3.4028235e38));
  EXPECT_FLOAT_EQ(float_variant.get_value<float>(), -std::numeric_limits<float>::max());
  EXPECT_TRUE(gobot::VariantSerializer::JsonToVariant(float_variant, 45.5));
  EXPECT_FLOAT_EQ(float_variant.get_value<float>(), 45.5f);

  gobot::Variant double_variant(0.0);
  EXPECT_TRUE(gobot::VariantSerializer::JsonToVariant(double_variant, 1e60));
  EXPECT_DOUBLE_EQ(double_variant.get_value<double>(), 1e60);
}

TEST(TestVariantSerializer, test_vector_int) {
  std::vector<int> vector_int{1, 2, 3};
  gobot::Variant var(vector_int);
  auto json = gobot::VariantSerializer::VariantToJson(var);
  std::vector<int> vector_int_2;
  gobot::Variant variant(vector_int_2);
  ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(variant, json));
  ASSERT_TRUE(variant.get_value<std::vector<int>>() == vector_int);
}

TEST(TestVariantSerializer, test_struct) {
  gobot::PropertyInfo property_info;
  property_info.name = "name1";
  property_info.hint_string = "hint";
  auto json = gobot::VariantSerializer::VariantToJson(property_info);
  gobot::PropertyInfo property_info_2;
  gobot::Variant variant(property_info_2);
  ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(variant, json));
  ASSERT_TRUE(variant.get_value<gobot::PropertyInfo>() == property_info);
}

TEST(TestVariantSerializer, test_vector_struct) {
  std::vector<gobot::PropertyInfo> property_info_vec{{"name1"}, {"name2"}};
  gobot::Variant var(property_info_vec);
  auto json = gobot::VariantSerializer::VariantToJson(var);
  std::vector<gobot::PropertyInfo> property_info_vec_2;
  gobot::Variant variant(property_info_vec_2);
  ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(variant, json));
  ASSERT_TRUE(variant.get_value<std::vector<gobot::PropertyInfo>>() ==
              property_info_vec);
}

TEST(TestVariantSerializer, test_simple_map) {
  std::map<std::string, std::string> map{{"111", "222"}, {"2222", "22"}};
  auto json = gobot::VariantSerializer::VariantToJson(map);
  std::map<std::string, std::string> map_2;
  gobot::Variant variant(map_2);
  ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(variant, json));
  auto equal =
      variant.get_value<std::map<std::string, std::string>>() == map;
  ASSERT_TRUE(equal);
}

TEST(TestVariantSerializer, test_struct_map) {
  std::map<std::string, gobot::PropertyInfo> property_info_map{
      {"111", {"name1"}}, {"2222", {"name2"}}};
  auto json = gobot::VariantSerializer::VariantToJson(property_info_map);
  std::map<std::string, gobot::PropertyInfo> map_2;
  gobot::Variant variant(map_2);
  ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(variant, json));
  auto equal =
      variant.get_value<std::map<std::string, gobot::PropertyInfo>>() ==
      property_info_map;
  ASSERT_TRUE(equal);
}

TEST(TestVariantSerializer, test_struct_of_vector) {
  using gobot::VectorTestStruct;
  VectorTestStruct test{{1, 2, 3}, {4.0, 5.0}, {"hello"}};
  gobot::Variant var(test);
  auto json = gobot::VariantSerializer::VariantToJson(var);
  VectorTestStruct deserialized;
  gobot::Variant variant(deserialized);
  ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(variant, json));
  ASSERT_EQ(variant.get_value<VectorTestStruct>(), test);
}

TEST(TestVariantSerializer, rejects_malformed_container_values) {
  gobot::Variant sequence(std::vector<int>{});
  gobot::Variant dictionary(std::map<std::string, int>{});
  for (const gobot::Json& wrong_shape :
       {gobot::Json{{"index", 1}}, gobot::Json(42), gobot::Json("text")}) {
    EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(sequence, wrong_shape));
    EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(dictionary, wrong_shape));
  }
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(sequence, gobot::Json::array({"bad"})));
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(sequence, gobot::Json::array({gobot::Json::object()})));
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(dictionary, gobot::Json::array({{{"key", "a"}}})));
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(dictionary, gobot::Json::array({"a"})));

  gobot::Variant fixed(std::array<int, 2>{});
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(fixed, gobot::Json::array({1, 2, 3})));
  EXPECT_TRUE(gobot::VariantSerializer::JsonToVariant(fixed, gobot::Json::array({1, 2})));
}

TEST(TestVariantSerializer, propagates_nested_property_type_errors) {
  gobot::Variant object(gobot::VectorTestStruct{});
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(object, gobot::Json::array()));
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(object, {{"test_int", gobot::Json::object()}}));
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(object, {{"test_string", {1}}}));

  gobot::Variant map_of_structs(std::map<std::string, gobot::PropertyInfo>{});
  const auto bad_entry = gobot::Json{{"key", "entry"}, {"value", {{"name", 5}}}};
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(map_of_structs, gobot::Json::array({bad_entry})));
}

TEST(TestVariantSerializer, round_trips_empty_maps_and_reads_older_reflected_maps) {
  gobot::VectorTestStruct input{};
  const auto json = gobot::VariantSerializer::VariantToJson(input);
  EXPECT_EQ(json.at("labels"), gobot::Json::array());
  input.labels["existing"] = 1;
  gobot::Variant destination(input);
  ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(destination, json));
  EXPECT_TRUE(destination.get_value<gobot::VectorTestStruct>().labels.empty());
  destination = input;
  ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(destination, {{"labels", nullptr}}));
  EXPECT_TRUE(destination.get_value<gobot::VectorTestStruct>().labels.empty());
}

TEST(TestVariantSerializer, duplicate_keys_follow_the_destination_container_semantics) {
  const auto entries = gobot::Json::array({{{"key", "one"}, {"value", 1}},
                                           {{"key", "one"}, {"value", 2}}});
  gobot::Variant unique_map(std::map<std::string, int>{});
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(unique_map, entries));
  gobot::Variant multi_map(std::multimap<std::string, int>{});
  ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(multi_map, entries));
  EXPECT_EQ(multi_map.create_associative_view().get_size(), 2u);

  const auto keys = gobot::Json::array({"one", "one"});
  gobot::Variant unique_set(std::set<std::string>{});
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(unique_set, keys));
  gobot::Variant multi_set(std::multiset<std::string>{});
  ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(multi_set, keys));
  EXPECT_EQ(multi_set.create_associative_view().get_size(), 2u);
}

TEST(TestVariantSerializer, rejects_malformed_matrix_and_transform_payloads) {
  gobot::Variant vec(gobot::Vector3(2.0, 3.0, 4.0));
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(
      vec, {{"matrix_data", {{"rows", 3}, {"cols", 1}, {"storage", {1.0, 2.0}}}}}));
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(
      vec, {{"matrix_data", {{"rows", 2}, {"cols", 1}, {"storage", {1.0, 2.0}}}}}));
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(
      vec, {{"matrix_data", {{"rows", 1}, {"cols", 3}, {"storage", {1.0, 2.0, 3.0}}}}}));
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(
      vec, {{"matrix_data", {{"rows", -3}, {"cols", -1}, {"storage", {1.0, 2.0, 3.0}}}}}));
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(
      vec, {{"matrix_data", {{"rows", 3}, {"cols", 1}}}}));
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(vec, gobot::Json::object()));
  EXPECT_TRUE(vec.get_value<gobot::Vector3>().isApprox(gobot::Vector3(2.0, 3.0, 4.0), 1.0e-5));

  ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(
      vec, {{"matrix_data", {{"rows", 3}, {"cols", 1}, {"storage", {7.0, 8.0, 9.0}}}}}));
  EXPECT_TRUE(vec.get_value<gobot::Vector3>().isApprox(gobot::Vector3(7.0, 8.0, 9.0), 1.0e-5));

  gobot::Affine3 xf = gobot::Affine3::Identity();
  gobot::Variant xf_var(xf);
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(
      xf_var, {{"matrix_data", {1.0, 2.0, 3.0}}}));
  EXPECT_FALSE(gobot::VariantSerializer::JsonToVariant(xf_var, gobot::Json::object()));

  const gobot::Json valid_xf_json = gobot::VariantSerializer::VariantToJson(xf_var);
  ASSERT_TRUE(gobot::VariantSerializer::JsonToVariant(xf_var, valid_xf_json));
}
