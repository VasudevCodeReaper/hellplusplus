#include "checker.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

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

const TensorType& TypeChecker::check_expression(const Expression& expression) {
    // Keep the verified type of each node so IR generation can reuse it.
    TensorType type = infer_expression_type(expression);
    return expression_types_.emplace(&expression, std::move(type)).first->second;
}

TensorType TypeChecker::infer_expression_type(const Expression& expression) {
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

    const TensorType& left = check_expression(*expression.left);
    if (left.shape.size() != 2) {
        throw std::runtime_error(
            "tensor operations currently require two-dimensional tensors at " +
            location_text(expression.location)
        );
    }

    if (expression.kind == Expression::Kind::Tanh) {
        return left;
    }

    if (expression.kind == Expression::Kind::Sum) {
        return TensorType{left.element_type, {1, 1}};
    }

    const TensorType& right = check_expression(*expression.right);
    if (right.shape.size() != 2) {
        throw std::runtime_error(
            "tensor operations currently require two-dimensional tensors at " +
            location_text(expression.location)
        );
    }

    if (expression.kind == Expression::Kind::Add) {
        // A bias with one row can be added to every row in a batch.
        if (left.shape[1] != right.shape[1] ||
            (left.shape[0] != right.shape[0] &&
             left.shape[0] != 1 && right.shape[0] != 1)) {
            throw std::runtime_error(
                "cannot add " + type_text(left) + " and " + type_text(right) +
                ": expected matching shapes or a one-row bias at " +
                location_text(expression.location)
            );
        }

        const std::size_t rows = left.shape[0] == 1 ? right.shape[0] : left.shape[0];
        return TensorType{left.element_type, {rows, left.shape[1]}};
    }

    if (expression.kind == Expression::Kind::Mse) {
        if (left.shape != right.shape) {
            throw std::runtime_error(
                "mse requires matching shapes, got " +
                type_text(left) + " and " + type_text(right) + " at " +
                location_text(expression.location)
            );
        }

        return TensorType{left.element_type, {1, 1}};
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
    expression_types_.clear();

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

        if (declaration.trainable && declaration.initializer == TensorInitializer::Unbound) {
            throw std::runtime_error(
                "parameter '" + declaration.name + "' needs an initializer at " +
                location_text(declaration.location)
            );
        }

        if (declaration.initializer != TensorInitializer::Unbound &&
            declaration.type.shape.size() != 2) {
            throw std::runtime_error(
                "initialized tensors must have two dimensions at " +
                location_text(declaration.type.location)
            );
        }

        if (declaration.initializer == TensorInitializer::Values) {
            const std::size_t rows = declaration.type.shape[0];
            const std::size_t columns = declaration.type.shape[1];

            if (declaration.values.size() != rows) {
                throw std::runtime_error(
                    "matrix initializer for '" + declaration.name +
                    "' must contain " + std::to_string(rows) + " rows at " +
                    location_text(declaration.location)
                );
            }

            for (const auto& row : declaration.values) {
                if (row.size() != columns) {
                    throw std::runtime_error(
                        "each row of '" + declaration.name +
                        "' must contain " + std::to_string(columns) + " values at " +
                        location_text(declaration.location)
                    );
                }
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
        const TensorType& value_type = check_expression(*statement.value);

        declare(
            statement.name,
            value_type,
            statement.location
        );
    }

    if (program.training) {
        const TrainingStatement& training = *program.training;
        const auto loss = symbols_.find(training.loss);
        if (loss == symbols_.end()) {
            throw std::runtime_error(
                "unknown loss '" + training.loss + "' at " + location_text(training.location)
            );
        }

        if (loss->second.shape != std::vector<std::size_t>{1, 1}) {
            throw std::runtime_error(
                "training loss must have shape [1, 1] at " + location_text(training.location)
            );
        }

        if (training.epochs == 0) {
            throw std::runtime_error(
                "epochs must be greater than zero at " + location_text(training.location)
            );
        }

        if (!std::isfinite(training.learning_rate) || training.learning_rate <= 0.0f) {
            throw std::runtime_error(
                "learning rate must be positive and finite at " + location_text(training.location)
            );
        }
    }

    for (const PrintStatement& statement : program.prints) {
        const auto value = symbols_.find(statement.name);
        if (value == symbols_.end()) {
            throw std::runtime_error(
                "unknown tensor '" + statement.name + "' at " + location_text(statement.location)
            );
        }

        if (value->second.shape.size() != 2) {
            throw std::runtime_error(
                "print requires a two-dimensional tensor at " + location_text(statement.location)
            );
        }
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

const TensorType& TypeChecker::type_of(const Expression& expression) const {
    return expression_types_.at(&expression);
}
