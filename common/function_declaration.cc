// Copyright 2026 Google LLC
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

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "absl/types/span.h"
#include "common/function_descriptor.h"
#include "common/function_type_constraints.h"
#include "common/type.h"

namespace cel::common_internal {
namespace {

// A declaration collision needs one direct substitution for the complete
// argument lists. Each overload has its own binders, including the parameters
// of nominal metadata. The runtime's null conversions and opaque value
// capabilities do not participate in this check.
class DeclarationIntersection final : private FunctionTypeGraph {
 public:
  bool Overlap(absl::Span<const Type> lhs, absl::Span<const Type> rhs) {
    if (lhs.size() != rhs.size()) return false;
    if (Solve(lhs, rhs)) return true;
    if (!open_payload_) return false;
    // Preserve the existing veto for an unconstrained TypeValue that may
    // bind dyn. This is a compatibility decision, not a closed witness.
    // Use fresh scopes so the failed substitution cannot affect the retry.
    DeclarationIntersection open;
    open.allow_open_ = true;
    return open.Solve(lhs, rhs);
  }

 private:
  bool Solve(absl::Span<const Type> lhs, absl::Span<const Type> rhs) {
    left_ = NewScope();
    right_ = NewScope();
    for (size_t i = 0; i < lhs.size(); ++i) {
      if (!Constrain(lhs[i], rhs[i], false)) return false;
    }
    return CheckScalars();
  }

  Id Build(const Type& type, size_t scope, bool represented) {
    if (type.IsTypeParam()) {
      Id id = Variable(type, scope);
      // A join already witnessed by an earlier aggregate leaves subsequent
      // occurrences independent. Keep all earlier equations intact.
      return nodes_[id].form == Form::kDynamic ? Add(DynType(), Form::kHole)
                                               : id;
    }
    if (type.IsDyn() || type.IsAny() || type.IsError())
      return Add(type, Form::kHole);
    // Payload equations are added by ConstrainPayloads only where the
    // declarations actually compare two open type values. Capturing a
    // type value in a variable must not identify every payload it sees.
    if (type.IsType()) return Add(type, Form::kKind);
    if (represented && type.IsEnum()) return Add(IntType(), Form::kTerm);
    if ((type.IsStruct() && !type.GetStruct()) ||
        (type.IsOpaque() && !type.GetOpaque()) ||
        (type.IsFunction() && !type.GetFunction()) ||
        (type.IsEnum() && !type.GetEnum())) {
      return Add(type, Form::kKind);
    }
    std::vector<Id> children;
    for (const Type& child : type.GetParameters()) {
      children.push_back(Build(child, scope, represented));
    }
    return Add(type, Form::kTerm, Origin::kOrdinary, std::move(children));
  }

  bool Merge(Id a, Id b, bool represented) {
    // In a paired type value, two free parameters can choose the same
    // concrete wrapper at any payload depth. Keep this separate from the
    // open-payload retry, which only applies at the type(...) boundary.
    const bool variables =
        nodes_[a].type.IsTypeParam() && nodes_[b].type.IsTypeParam();
    a = Root(a);
    b = Root(b);
    const auto& x = nodes_[a];
    const auto& y = nodes_[b];
    if (represented && variables && x.form == Form::kHole &&
        y.form == Form::kHole) {
      represented_.push_back(a);
    }
    if (a == b) return true;
    if (x.form == Form::kHole) return Link(a, b);
    if (y.form == Form::kHole) return Link(b, a);
    if (x.type.kind() != y.type.kind()) {
      // A later explicit wrapper in this same class can bridge a primitive
      // and null. Defer just these scalar decisions until all equations,
      // including those from child positions, have been collected.
      return Scalar(x.type) && Scalar(y.type) && Link(a, b);
    }
    if (x.form == Form::kKind) return Link(a, b);
    if (y.form == Form::kKind) return Link(b, a);
    if ((x.type.IsOpaque() || x.type.IsStruct() || x.type.IsEnum()) &&
        x.type.name() != y.type.name())
      return false;
    if (x.children.size() != y.children.size()) return false;
    for (size_t i = 0; i < x.children.size(); ++i) {
      if (!Merge(x.children[i], y.children[i], represented)) return false;
    }
    return Link(a, b);
  }

  void Release(const Type& type, size_t scope) {
    if (type.IsTypeParam()) {
      scopes_[scope][std::string(type.GetTypeParam().name())] =
          Add(DynType(), Form::kDynamic);
      return;
    }
    for (const Type& child : type.GetParameters()) Release(child, scope);
  }

  bool Constrain(const Type& l, const Type& r, bool represented) {
    const Id x = Build(l, left_, represented);
    const Id y = Build(r, right_, represented);
    return Merge(x, y, represented) &&
           ConstrainPayloads(l, r, false, !represented);
  }

  bool ConstrainPayloads(const Type& l, const Type& r, bool repeated,
                         bool value) {
    if (l.kind() != r.kind()) return true;
    if (l.IsType()) {
      const Type a = RepresentedType(l), b = RepresentedType(r);
      if (repeated) {
        // A nonempty list or map can actually join distinct payloads to dyn.
        Release(a, left_);
        Release(b, right_);
        return true;
      }
      const bool open_l = FunctionTypeContains(a, TypeKind::kTypeParam);
      const bool open_r = FunctionTypeContains(b, TypeKind::kTypeParam);
      // The open alternative only exists when neither overload requires a
      // particular payload shape. A free variable already constrained by
      // an earlier argument cannot retroactively erase that constraint.
      if ((a.IsTypeParam() || !open_l) && (b.IsTypeParam() || !open_r) &&
          (open_l || open_r)) {
        const bool free_l =
            !open_l || nodes_[Root(Variable(a, left_))].form == Form::kHole;
        const bool free_r =
            !open_r || nodes_[Root(Variable(b, right_))].form == Form::kHole;
        if (free_l && free_r) {
          open_payload_ = true;
          if (allow_open_) {
            if (open_l) Release(a, left_);
            if (open_r) Release(b, right_);
            return true;
          }
        }
      }
      return !open_l || !open_r || Constrain(a, b, true);
    }
    if (!l.IsList() && !l.IsMap() &&
        !(l.IsOpaque() && l.GetOpaque() && r.GetOpaque()) &&
        !(l.IsFunction() && l.GetFunction() && r.GetFunction()))
      return true;
    const auto x = l.GetParameters(), y = r.GetParameters();
    if (x.size() != y.size()) return false;
    const bool collection = value && (l.IsList() || l.IsMap());
    for (size_t i = 0; i < x.size(); ++i) {
      const bool elements = collection && (l.IsList() || i == 1);
      if (!ConstrainPayloads(x[i], y[i], repeated || elements,
                             elements || (value && l.IsOptional())))
        return false;
    }
    return true;
  }

  static bool Scalar(const Type& t) {
    return t.IsNull() || t.IsWrapper() || t.Wrap().IsWrapper();
  }

  struct Scalars {
    std::optional<TypeKind> primitive;
    bool nullable = false;
    bool wrapper = false;
  };

  bool CheckScalars() {
    std::vector<Scalars> classes(nodes_.size());
    // A represented wrapper can also occur inside a represented list,
    // map or nominal type. Propagate eligibility only to its own children.
    while (!represented_.empty()) {
      const Id id = Root(represented_.back());
      represented_.pop_back();
      if (classes[id].wrapper) continue;
      classes[id].wrapper = true;
      for (Id child : nodes_[id].children) represented_.push_back(child);
    }
    for (Id i = 0; i < nodes_.size(); ++i) {
      const Type& t = nodes_[i].type;
      if (nodes_[i].form != Form::kTerm || !Scalar(t)) continue;
      auto& group = classes[Root(i)];
      if (t.IsNull()) {
        group.nullable = true;
      } else {
        const auto primitive = t.Unwrap().kind();
        if (group.primitive && *group.primitive != primitive) return false;
        group.primitive = primitive;
        group.wrapper |= t.IsWrapper();
      }
    }
    for (const auto& group : classes) {
      if (group.nullable && group.primitive && !group.wrapper) return false;
    }
    return true;
  }

  bool open_payload_ = false;
  bool allow_open_ = false;
  size_t left_, right_;
  std::vector<Id> represented_;
};

}  // namespace

bool FunctionDeclarationTypesOverlap(absl::Span<const Type> lhs,
                                     absl::Span<const Type> rhs) {
  return DeclarationIntersection().Overlap(lhs, rhs);
}

}  // namespace cel::common_internal
