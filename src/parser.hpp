#pragma once

#include "ast.hpp"
#include "lexer.hpp"

#include <memory>
#include <string_view>

class Parser {
public:
    explicit Parser(std::string_view source);

    Program parse_program();

private:
    void advance();

    bool check(TokenKind kind) const;

    Token expect(TokenKind kind, const char* message);

    TensorDeclaration parse_tensor_declaration();
    TensorTypeSyntax parse_tensor_type();
    LetStatement parse_let_statement();

    std::unique_ptr<Expression> parse_expression();
    std::unique_ptr<Expression> parse_primary();

    Lexer lexer_;
    Token current_;
};