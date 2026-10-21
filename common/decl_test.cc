// Copyright 2024 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "common/decl.h"

#include <string>
#include <vector>

#include "absl/log/die_if_null.h"  // IWYU pragma: keep
#include "absl/status/status.h"
#include "common/constant.h"
#include "common/type.h"
#include "google/protobuf/arena.h"
#include "google/protobuf/descriptor.pb.h"
#include "internal/testing.h"
#include "internal/testing_descriptor_pool.h"

namespace cel {
namespace {

using ::absl_testing::StatusIs;
using ::cel::internal::GetTestingDescriptorPool;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Property;
using ::testing::UnorderedElementsAre;

TEST(VariableDecl, Name) {
  VariableDecl variable_decl;
  EXPECT_THAT(variable_decl.name(), IsEmpty());
  variable_decl.set_name("foo");
  EXPECT_EQ(variable_decl.name(), "foo");
  EXPECT_EQ(variable_decl.release_name(), "foo");
  EXPECT_THAT(variable_decl.name(), IsEmpty());
}

TEST(VariableDecl, Type) {
  VariableDecl variable_decl;
  EXPECT_EQ(variable_decl.type(), DynType{});
  variable_decl.set_type(StringType{});
  EXPECT_EQ(variable_decl.type(), StringType{});
}

TEST(VariableDecl, Value) {
  VariableDecl variable_decl;
  EXPECT_FALSE(variable_decl.has_value());
  EXPECT_EQ(variable_decl.value(), Constant{});
  Constant value;
  value.set_bool_value(true);
  variable_decl.set_value(value);
  EXPECT_TRUE(variable_decl.has_value());
  EXPECT_EQ(variable_decl.value(), value);
  EXPECT_EQ(variable_decl.release_value(), value);
  EXPECT_EQ(variable_decl.value(), Constant{});
}

Constant MakeBoolConstant(bool value) {
  Constant constant;
  constant.set_bool_value(value);
  return constant;
}

TEST(VariableDecl, Equality) {
  VariableDecl variable_decl;
  EXPECT_EQ(variable_decl, VariableDecl{});
  variable_decl.mutable_value().set_bool_value(true);
  EXPECT_NE(variable_decl, VariableDecl{});

  EXPECT_EQ(MakeVariableDecl("foo", StringType{}),
            MakeVariableDecl("foo", StringType{}));
  EXPECT_EQ(MakeVariableDecl("foo", StringType{}),
            MakeVariableDecl("foo", StringType{}));
  EXPECT_EQ(
      MakeConstantVariableDecl("foo", StringType{}, MakeBoolConstant(true)),
      MakeConstantVariableDecl("foo", StringType{}, MakeBoolConstant(true)));
  EXPECT_EQ(
      MakeConstantVariableDecl("foo", StringType{}, MakeBoolConstant(true)),
      MakeConstantVariableDecl("foo", StringType{}, MakeBoolConstant(true)));
}

TEST(OverloadDecl, Id) {
  OverloadDecl overload_decl;
  EXPECT_THAT(overload_decl.id(), IsEmpty());
  overload_decl.set_id("foo");
  EXPECT_EQ(overload_decl.id(), "foo");
  EXPECT_EQ(overload_decl.release_id(), "foo");
  EXPECT_THAT(overload_decl.id(), IsEmpty());
}

TEST(OverloadDecl, Result) {
  OverloadDecl overload_decl;
  EXPECT_EQ(overload_decl.result(), DynType{});
  overload_decl.set_result(StringType{});
  EXPECT_EQ(overload_decl.result(), StringType{});
}

TEST(OverloadDecl, Args) {
  OverloadDecl overload_decl;
  EXPECT_THAT(overload_decl.args(), IsEmpty());
  overload_decl.mutable_args().push_back(StringType{});
  EXPECT_THAT(overload_decl.args(), ElementsAre(StringType{}));
  EXPECT_THAT(overload_decl.release_args(), ElementsAre(StringType{}));
  EXPECT_THAT(overload_decl.args(), IsEmpty());
}

TEST(OverloadDecl, Member) {
  OverloadDecl overload_decl;
  EXPECT_FALSE(overload_decl.member());
  overload_decl.set_member(true);
  EXPECT_TRUE(overload_decl.member());
}

TEST(OverloadDecl, Equality) {
  OverloadDecl overload_decl;
  EXPECT_EQ(overload_decl, OverloadDecl{});
  overload_decl.set_member(true);
  EXPECT_NE(overload_decl, OverloadDecl{});
}

TEST(OverloadDecl, GetTypeParams) {
  google::protobuf::Arena arena;
  auto overload_decl = MakeOverloadDecl(
      "foo", ListType(&arena, TypeParamType("A")),
      MapType(&arena, TypeParamType("B"), TypeParamType("C")),
      OpaqueType(&arena, "bar",
                 {FunctionType(&arena, TypeParamType("D"), {})}));
  EXPECT_THAT(overload_decl.GetTypeParams(),
              UnorderedElementsAre("A", "B", "C", "D"));
}

TEST(OverloadDecl, TypeValueParameters) {
  google::protobuf::Arena arena;
  auto decl = MakeOverloadDecl(
      "f", TypeType(&arena, TypeParamType("A")),
      OpaqueType(&arena, "Tag",
                 {TypeType(&arena, ListType(&arena, TypeParamType("B")))}),
      TypeType());
  EXPECT_THAT(decl.GetTypeParams(), UnorderedElementsAre("A", "B"));
}

TEST(FunctionDecl, Name) {
  FunctionDecl function_decl;
  EXPECT_THAT(function_decl.name(), IsEmpty());
  function_decl.set_name("foo");
  EXPECT_EQ(function_decl.name(), "foo");
  EXPECT_EQ(function_decl.release_name(), "foo");
  EXPECT_THAT(function_decl.name(), IsEmpty());
}

TEST(FunctionDecl, Overloads) {
  ASSERT_OK_AND_ASSIGN(
      auto function_decl,
      MakeFunctionDecl(
          "hello", MakeOverloadDecl("foo", StringType{}, StringType{}),
          MakeMemberOverloadDecl("bar", StringType{}, StringType{}),
          MakeOverloadDecl("baz", IntType{}, IntType{})));

  EXPECT_THAT(function_decl.overloads(),
              ElementsAre(Property(&OverloadDecl::id, "foo"),
                          Property(&OverloadDecl::id, "bar"),
                          Property(&OverloadDecl::id, "baz")));

  EXPECT_THAT(function_decl.AddOverload(
                  MakeOverloadDecl("qux", DynType{}, StringType{})),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(FunctionDecl, AddOverloadInvalidSignature) {
  FunctionDecl function_decl;
  function_decl.set_name("foo");
  // Member overload must have at least one argument (the receiver).
  // This should fail to add because signature generation fails.
  EXPECT_THAT(function_decl.AddOverload(MakeMemberOverloadDecl(StringType{})),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(FunctionDecl, AddOverloadDuplicateId) {
  ASSERT_OK_AND_ASSIGN(
      auto function_decl,
      MakeFunctionDecl("hello",
                       MakeOverloadDecl("foo", StringType{}, StringType{})));
  // Adding another overload with the same ID "foo" should fail.
  EXPECT_THAT(
      function_decl.AddOverload(MakeOverloadDecl("foo", IntType{}, IntType{})),
      StatusIs(absl::StatusCode::kAlreadyExists));
}

TEST(FunctionDecl, FindOverload) {
  ASSERT_OK_AND_ASSIGN(
      auto function_decl,
      MakeFunctionDecl(
          "hello", MakeOverloadDecl("foo", StringType{}, StringType{}),
          MakeMemberOverloadDecl("bar", StringType{}, StringType{}),
          MakeOverloadDecl(IntType{}, IntType{})));

  // Find by explicit ID
  const OverloadDecl* overload = function_decl.FindOverloadById("foo");
  ASSERT_NE(overload, nullptr);
  EXPECT_EQ(overload->id(), "foo");

  // Find by ID fallback to signature
  overload = function_decl.FindOverloadById("hello(string)");
  ASSERT_NE(overload, nullptr);
  EXPECT_EQ(overload->id(), "foo");

  // Find implicit overload (where ID == signature)
  overload = function_decl.FindOverloadById("hello(int)");
  ASSERT_NE(overload, nullptr);
  EXPECT_EQ(overload->id(), "hello(int)");

  // Non-existent
  EXPECT_EQ(function_decl.FindOverloadById("non_existent"), nullptr);
}

TEST(FunctionDecl, OverloadId) {
  google::protobuf::Arena arena;
  const auto* descriptor =
      ABSL_DIE_IF_NULL(GetTestingDescriptorPool()->FindMessageTypeByName(
          "cel.expr.conformance.proto3.TestAllTypes"));

  ASSERT_OK_AND_ASSIGN(
      auto function_decl,
      MakeFunctionDecl(
          "hello", MakeOverloadDecl(DoubleType{}),
          MakeOverloadDecl(StringType{}, StringType{}),
          MakeOverloadDecl(IntType{}, IntType{}, UintType{}),
          MakeOverloadDecl(IntType{}, ListType(&arena, TypeParamType("A"))),
          MakeOverloadDecl(IntType{}, MapType(&arena, TypeParamType("B"),
                                              TypeParamType("C"))),
          MakeOverloadDecl(
              IntType{},
              OpaqueType(&arena, "bar",
                         {FunctionType(&arena, TypeParamType("D"), {})})),
          MakeOverloadDecl(IntType{}, DurationType{}),
          MakeOverloadDecl(IntType{}, TimestampType{}),
          MakeOverloadDecl(IntType{}, IntWrapperType{}),
          MakeOverloadDecl(IntType{}, MessageType(descriptor)),
          MakeMemberOverloadDecl(StringType{}, StringType{}),
          MakeMemberOverloadDecl(StringType{}, StringType{},
                                 ListType(&arena, BoolType{})),
          MakeMemberOverloadDecl(StringType{}, StringType{}, BoolType{},
                                 DynType{})));

  EXPECT_THAT(
      function_decl.overloads(),
      ElementsAre(Property(&OverloadDecl::id, "hello()"),
                  Property(&OverloadDecl::id, "hello(string)"),
                  Property(&OverloadDecl::id, "hello(int,uint)"),
                  Property(&OverloadDecl::id, "hello(list<~A>)"),
                  Property(&OverloadDecl::id, "hello(map<~B,~C>)"),
                  Property(&OverloadDecl::id, "hello(bar<function<~D>>)"),
                  Property(&OverloadDecl::id, "hello(duration)"),
                  Property(&OverloadDecl::id, "hello(timestamp)"),
                  Property(&OverloadDecl::id, "hello(int_wrapper)"),
                  Property(&OverloadDecl::id,
                           "hello(cel.expr.conformance.proto3.TestAllTypes)"),
                  Property(&OverloadDecl::id, "string.hello()"),
                  Property(&OverloadDecl::id, "string.hello(list<bool>)"),
                  Property(&OverloadDecl::id, "string.hello(bool,dyn)")));
}

TEST(FunctionDecl, AnyOverloadId) {
  ASSERT_OK_AND_ASSIGN(
      auto decl,
      MakeFunctionDecl("hello", MakeOverloadDecl(IntType{}, AnyType{})));
  ASSERT_EQ(decl.overloads().size(), 1);
  EXPECT_EQ(decl.overloads()[0].id(), "hello(any)");
}

TEST(FunctionDecl, GenericSignatureCollisions) {
  google::protobuf::Arena arena;
  const Type a = TypeParamType("A"), b = TypeParamType("B");
  const auto type = [&](Type t) -> Type { return TypeType(&arena, t); };
  const auto map = [&](Type k, Type v) -> Type {
    return MapType(&arena, k, v);
  };
  const auto list = [&](Type t) -> Type { return ListType(&arena, t); };
  const auto opt = [&](Type t) -> Type { return OptionalType(&arena, t); };
  const auto tag = [&](Type t) -> Type {
    return OpaqueType(&arena, "Tag", {t});
  };
  const Type fn_int = FunctionType(&arena, IntType(), {IntType()});
  const Type fn_str = FunctionType(&arena, StringType(), {StringType()});
  const Type fn_a = FunctionType(&arena, a, {a});
  const Type fn_b = FunctionType(&arena, b, {b});
  const auto* proto = google::protobuf::FieldDescriptorProto::descriptor();
  struct Case {
    const char* name;
    std::vector<Type> left;
    std::vector<Type> right;
    bool collision;
  };
  const std::vector<Case> cases = {
      {"generic concrete", {a}, {IntType()}, true},
      {"generic and dyn", {a, DynType()}, {list(IntType()), IntType()}, true},
      {"parameter rename", {a, a}, {b, b}, true},
      {"repeated parameter", {a, a}, {IntType(), IntType()}, true},
      {"disjoint repeated parameter", {a, a}, {IntType(), StringType()}, false},
      {"separate parameter scopes", {a, IntType()}, {StringType(), a}, true},
      {"occurs check", {a, list(a)}, {list(b), b}, false},
      {"list parameter", {list(a)}, {list(IntType())}, true},
      {"map parameter",
       {MapType(&arena, a, b)},
       {MapType(&arena, StringType(), IntType())},
       true},
      {"optional parameter", {opt(a)}, {opt(IntType())}, true},
      {"disjoint optional constraint",
       {a, opt(a)},
       {IntType(), opt(StringType())},
       false},
      {"distinct element types",
       {list(IntType())},
       {list(StringType())},
       false},
      {"opaque parameter", {tag(a)}, {tag(IntType())}, true},
      {"distinct opaque names",
       {tag(a)},
       {OpaqueType(&arena, "OtherTag", {IntType()})},
       false},
      {"opaque function metadata", {tag(fn_int)}, {tag(fn_str)}, false},
      {"opaque zero-arity function metadata",
       {tag(FunctionType(&arena, IntType(), {}))},
       {tag(FunctionType(&arena, StringType(), {}))},
       false},
      {"opaque function parameter rename", {tag(fn_a)}, {tag(fn_b)}, true},
      {"opaque function occurs check", {a, tag(fn_a)}, {tag(fn_b), b}, false},
      {"opaque function constraint",
       {tag(fn_a), a},
       {tag(fn_int), StringType()},
       false},
      {"opaque function shared variable",
       {tag(fn_a), a},
       {tag(fn_int), IntType()},
       true},
      {"opaque function arity",
       {tag(fn_int)},
       {tag(FunctionType(&arena, IntType(), {IntType(), IntType()}))},
       false},
      {"opaque enum names",
       {tag(EnumType(proto->FindEnumTypeByName("Type")))},
       {tag(EnumType(proto->FindEnumTypeByName("Label")))},
       false},
      {"any", {AnyType()}, {IntType()}, true},
      {"independent dynamic arguments",
       {DynType(), DynType()},
       {IntType(), StringType()},
       true},
      {"independent any arguments",
       {AnyType(), AnyType()},
       {IntType(), StringType()},
       true},
      {"nested any", {list(AnyType())}, {list(IntType())}, true},
      {"generic wrapper", {a, a}, {IntType(), IntWrapperType()}, true},
      {"generic wrapper null", {a, a}, {NullType(), IntWrapperType()}, true},
      {"incompatible generic wrapper",
       {a, a},
       {StringType(), IntWrapperType()},
       false},
      {"represented wrapper",
       {type(map(a, IntType()))},
       {type(map(b, IntWrapperType()))},
       true},
      {"incompatible represented wrapper",
       {type(map(a, StringType()))},
       {type(map(b, IntWrapperType()))},
       false},
      {"literal null cannot be primitive",
       {type(map(StringType(), a)), a},
       {type(map(b, NullType())), IntType()},
       false},
      {"nullable opaque cannot be primitive",
       {type(a), a},
       {type(tag(b)), IntType()},
       false},
      {"nullable opaque and duration",
       {type(a), a},
       {type(tag(b)), DurationType()},
       false},
      {"represented opaque names share null",
       {type(tag(a))},
       {type(OpaqueType(&arena, "OtherTag", {b}))},
       false},
      {"opaque parameter rename wrapper",
       {tag(map(a, IntType()))},
       {tag(map(b, IntWrapperType()))},
       true},
      {"opaque parameter rename incompatible",
       {tag(map(a, IntType()))},
       {tag(map(b, StringWrapperType()))},
       false},
      {"represented names with disjoint siblings",
       {type(map(IntType(), tag(a)))},
       {type(map(StringType(), OpaqueType(&arena, "OtherTag", {b})))},
       false},
      {"late aggregate cannot repair arguments",
       {a, a, list(type(a))},
       {IntType(), StringType(), list(type(b))},
       false},
      {"nested concrete type",
       {type(map(a, type(IntType())))},
       {type(map(b, type(list(b))))},
       true},
      {"nested nullable",
       {a, a},
       {list(DurationType()), list(NullType())},
       false},
      {"disjoint represented parameter",
       {type(a), a},
       {type(list(b)), IntType()},
       false},
      {"represented enum",
       {type(map(a, IntType()))},
       {type(map(b, EnumType(proto->FindEnumTypeByName("Type"))))},
       true},
      {"early type binding",
       {type(a), a, a},
       {type(b), IntType(), NullType()},
       true},
      {"preserve open type parameter veto",
       {type(a), a, a},
       {type(b), IntType(), StringType()},
       true},
      {"preserve bare type veto",
       {type(a), a, a},
       {TypeType(), IntType(), StringType()},
       true},
      {"open type cannot erase peer constraints",
       {IntType(), a, type(a), StringType()},
       {b, b, type(TypeParamType("K")), b},
       false},
      {"late type binding",
       {a, a, type(a)},
       {IntType(), NullType(), type(b)},
       false},
      {"ordinary primitive and null", {a, a}, {IntType(), NullType()}, false},
      {"explicit wrapper last",
       {a, a, a},
       {IntType(), NullType(), IntWrapperType()},
       true},
      {"wrong wrapper last",
       {a, a, a},
       {IntType(), NullType(), StringWrapperType()},
       false},
      {"unrelated wrapper",
       {a, a, b},
       {IntType(), NullType(), IntWrapperType()},
       false},
      {"legacy null only", {a, a}, {DurationType(), NullType()}, false},
      {"opaque null only",
       {tag(a), a},
       {tag(DurationType()), NullType()},
       false},
      {"opaque wrapper",
       {a, a, tag(a)},
       {IntType(), NullType(), tag(IntWrapperType())},
       true},
      {"wrapper primitive", {IntWrapperType()}, {IntType()}, true},
      {"wrapper null", {IntWrapperType()}, {NullType()}, true},
      {"nested wrapper", {list(IntWrapperType())}, {list(IntType())}, true},
  };
  for (const auto& test : cases) {
    for (bool reverse : {false, true}) {
      SCOPED_TRACE(test.name);
      SCOPED_TRACE(reverse);
      FunctionDecl decl;
      decl.set_name("f");
      auto left = MakeOverloadDecl("left", BoolType());
      left.mutable_args() = reverse ? test.right : test.left;
      auto right = MakeOverloadDecl("right", StringType());
      right.mutable_args() = reverse ? test.left : test.right;
      ASSERT_TRUE(decl.AddOverload(left).ok());
      const auto status = decl.AddOverload(right);
      if (test.collision) {
        EXPECT_THAT(status, StatusIs(absl::StatusCode::kInvalidArgument));
        EXPECT_EQ(decl.overloads().size(), 1);
      } else {
        EXPECT_TRUE(status.ok()) << status;
        EXPECT_EQ(decl.overloads().size(), 2);
      }
    }
  }
}

using common_internal::TypeIsAssignable;

TEST(TypeIsAssignable, BoolWrapper) {
  EXPECT_TRUE(TypeIsAssignable(BoolWrapperType{}, BoolWrapperType{}));
  EXPECT_TRUE(TypeIsAssignable(BoolWrapperType{}, NullType{}));
  EXPECT_TRUE(TypeIsAssignable(BoolWrapperType{}, BoolType{}));
  EXPECT_FALSE(TypeIsAssignable(BoolWrapperType{}, DurationType{}));
}

TEST(TypeIsAssignable, IntWrapper) {
  EXPECT_TRUE(TypeIsAssignable(IntWrapperType{}, IntWrapperType{}));
  EXPECT_TRUE(TypeIsAssignable(IntWrapperType{}, NullType{}));
  EXPECT_TRUE(TypeIsAssignable(IntWrapperType{}, IntType{}));
  EXPECT_FALSE(TypeIsAssignable(IntWrapperType{}, DurationType{}));
}

TEST(TypeIsAssignable, UintWrapper) {
  EXPECT_TRUE(TypeIsAssignable(UintWrapperType{}, UintWrapperType{}));
  EXPECT_TRUE(TypeIsAssignable(UintWrapperType{}, NullType{}));
  EXPECT_TRUE(TypeIsAssignable(UintWrapperType{}, UintType{}));
  EXPECT_FALSE(TypeIsAssignable(UintWrapperType{}, DurationType{}));
}

TEST(TypeIsAssignable, DoubleWrapper) {
  EXPECT_TRUE(TypeIsAssignable(DoubleWrapperType{}, DoubleWrapperType{}));
  EXPECT_TRUE(TypeIsAssignable(DoubleWrapperType{}, NullType{}));
  EXPECT_TRUE(TypeIsAssignable(DoubleWrapperType{}, DoubleType{}));
  EXPECT_FALSE(TypeIsAssignable(DoubleWrapperType{}, DurationType{}));
}

TEST(TypeIsAssignable, BytesWrapper) {
  EXPECT_TRUE(TypeIsAssignable(BytesWrapperType{}, BytesWrapperType{}));
  EXPECT_TRUE(TypeIsAssignable(BytesWrapperType{}, NullType{}));
  EXPECT_TRUE(TypeIsAssignable(BytesWrapperType{}, BytesType{}));
  EXPECT_FALSE(TypeIsAssignable(BytesWrapperType{}, DurationType{}));
}

TEST(TypeIsAssignable, StringWrapper) {
  EXPECT_TRUE(TypeIsAssignable(StringWrapperType{}, StringWrapperType{}));
  EXPECT_TRUE(TypeIsAssignable(StringWrapperType{}, NullType{}));
  EXPECT_TRUE(TypeIsAssignable(StringWrapperType{}, StringType{}));
  EXPECT_FALSE(TypeIsAssignable(StringWrapperType{}, DurationType{}));
}

TEST(TypeIsAssignable, Complex) {
  google::protobuf::Arena arena;
  EXPECT_TRUE(TypeIsAssignable(OptionalType(&arena, DynType{}),
                               OptionalType(&arena, StringType{})));
  EXPECT_FALSE(TypeIsAssignable(OptionalType(&arena, BoolType{}),
                                OptionalType(&arena, StringType{})));
}

}  // namespace
}  // namespace cel
