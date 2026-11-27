#pragma once

#include "ast.hpp"

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

struct TensorType {
    std::string element_type;
    std::vector<std::size_t> shape;
};

class TypeChecker {
public:
    void check(const Program& program);

    const TensorType& type_of(const std::string& name) const;

private:
    TensorType check_expression(const Expression& expression);

    void declare(
        const std::string& name,
        const TensorType& type,
        SourceLocation location
    );

    std::unordered_map<std::string, TensorType> symbols_;
};