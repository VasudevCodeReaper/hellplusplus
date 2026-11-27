#include "checker.hpp"

#include <stdexcept>
#include <string>

namespace {

std::string location_text(SourceLocation location) {
    return "line " + std::to_string(location.line) +
           ", column " + std::to_string(location.column);
}

std::string type_text(const TensorType& type) {
    std::string result = "tensor<" + type.element_type + ">[";

    for (std::size_t index = 0; index < type.shape.size(); ++index) {
        if (index != 0) {
            result += ", ";
        }

        result += std::to_string(type.shape[index]);
    }

    result += "]";

    return result;
}

}

void TypeChecker::declare(
    const std::string& name,
    const TensorType& type,
    SourceLocation location
) {
    if (symbols_.find(name) != symbols_.end()) {
        throw std::runtime_error(
            "duplicate declaration of '" + name +
            "' at " + location_text(location)
        );
    }

    symbols_.emplace(name, type);
}

TensorType TypeChecker::check_expression(const Expression& expression) {
    if (expression.kind == Expression::Kind::Name) {
        const auto found = symbols_.find(expression.name);

        if (found == symbols_.end()) {
            throw std::runtime_error(
                "unknown tensor '" + expression.name +
                "' at " + location_text(expression.location)
            );
        }

        return found->second;
    }

    const TensorType left = check_expression(*expression.left);
    const TensorType right = check_expression(*expression.right);

    if (left.element_type != right.element_type) {
        throw std::runtime_error(
            "cannot multiply " + type_text(left) +
            " by " + type_text(right) +
            ": element types differ at " +
            location_text(expression.location)
        );
    }

    if (left.shape.size() != 2 || right.shape.size() != 2) {
        throw std::runtime_error(
            "matmul currently requires two-dimensional tensors at " +
            location_text(expression.location)
        );
    }

    if (left.shape[1] != right.shape[0]) {
        throw std::runtime_error(
            "cannot multiply " + type_text(left) +
            " by " + type_text(right) +
            ": inner dimensions " +
            std::to_string(left.shape[1]) +
            " and " +
            std::to_string(right.shape[0]) +
            " differ at " +
            location_text(expression.location)
        );
    }

    return TensorType{
        left.element_type,
        {left.shape[0], right.shape[1]}
    };
}

void TypeChecker::check(const Program& program) {
    symbols_.clear();

    for (const TensorDeclaration& declaration : program.tensor_declarations) {
        if (declaration.type.element_type != "f32") {
            throw std::runtime_error(
                "unsupported tensor element type '" +
                declaration.type.element_type +
                "' at " +
                location_text(declaration.type.location)
            );
        }

        for (const std::size_t dimension : declaration.type.shape) {
            if (dimension == 0) {
                throw std::runtime_error(
                    "tensor dimensions must be greater than zero at " +
                    location_text(declaration.type.location)
                );
            }
        }

        declare(
            declaration.name,
            TensorType{
                declaration.type.element_type,
                declaration.type.shape
            },
            declaration.location
        );
    }

    for (const LetStatement& statement : program.let_statements) {
        const TensorType value_type = check_expression(*statement.value);

        declare(
            statement.name,
            value_type,
            statement.location
        );
    }
}

const TensorType& TypeChecker::type_of(const std::string& name) const {
    const auto found = symbols_.find(name);

    if (found == symbols_.end()) {
        throw std::runtime_error(
            "internal compiler error: no type for '" + name + "'"
        );
    }

    return found->second;
}