#pragma once

#include "token.hpp"

#include <cstddef>
#include <memory>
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
        MatMul
    };

    Kind kind;
    SourceLocation location;
    std::string name;

    std::unique_ptr<Expression> left = nullptr;
    std::unique_ptr<Expression> right = nullptr;
};

struct TensorDeclaration {
    SourceLocation location;
    std::string name;
    TensorTypeSyntax type;
};

struct LetStatement {
    SourceLocation location;
    std::string name;
    std::unique_ptr<Expression> value;
};

struct Program {
    std::vector<TensorDeclaration> tensor_declarations;
    std::vector<LetStatement> let_statements;
};