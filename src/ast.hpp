#pragma once

#include "token.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

struct TensorTypeSyntax {
    std::string element_type;
    std::vector<std::size_t> shape;
    SourceLocation location;
};

struct Expression {
    enum class Kind {
        Name,
        MatMul,
        Add,
        Tanh,
        Sum,
        Mse
    };

    Kind kind;
    SourceLocation location;
    std::string name;

    std::unique_ptr<Expression> left = nullptr;
    std::unique_ptr<Expression> right = nullptr;
};

enum class TensorInitializer {
    Unbound,
    Values,
    Zeros,
    Xavier
};

struct TensorDeclaration {
    SourceLocation location;
    std::string name;
    TensorTypeSyntax type;
    bool trainable = false;
    TensorInitializer initializer = TensorInitializer::Unbound;
    std::vector<std::vector<float>> values;
};

struct LetStatement {
    SourceLocation location;
    std::string name;
    std::unique_ptr<Expression> value;
};

struct TrainingStatement {
    SourceLocation location;
    std::string loss;
    std::size_t epochs;
    float learning_rate;
};

struct PrintStatement {
    SourceLocation location;
    std::string name;
};

struct Program {
    std::vector<TensorDeclaration> tensor_declarations;
    std::vector<LetStatement> let_statements;
    std::optional<TrainingStatement> training;
    std::vector<PrintStatement> prints;
};
