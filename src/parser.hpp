#pragma once

#include "ast.hpp"
#include "lexer.hpp"

#include <memory>
#include <string_view>
#include <vector>

class Parser {
public:
    explicit Parser(std::string_view source);

    Program parse_program();

private:
    void advance();

    bool check(TokenKind kind) const;

    Token expect(TokenKind kind, const char* message);
    void expect_word(std::string_view word);
    std::size_t parse_size(const char* message);
    float parse_number();

    TensorDeclaration parse_tensor_declaration();
    TensorTypeSyntax parse_tensor_type();
    std::vector<std::vector<float>> parse_matrix();
    LetStatement parse_let_statement();
    TrainingStatement parse_training();

    std::unique_ptr<Expression> parse_expression();
    std::unique_ptr<Expression> parse_matmul();
    std::unique_ptr<Expression> parse_primary();

    Lexer lexer_;
    Token current_;
};
