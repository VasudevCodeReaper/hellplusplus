#include "parser.hpp"

#include <stdexcept>
#include <string>
#include <vector>
#include <memory>
#include <utility>

Parser::Parser(std::string_view source)
    : lexer_(source), current_(lexer_.next()) {
}

void Parser::advance() {
    current_ = lexer_.next();
}

bool Parser::check(TokenKind kind) const {
    return current_.kind == kind;
}

Token Parser::expect(TokenKind kind, const char* message) {
    if (!check(kind)) {
        throw std::runtime_error(
            std::string(message) +
            " at line " + std::to_string(current_.location.line) +
            ", column " + std::to_string(current_.location.column)
        );
    }

    const Token token = current_;
    advance();

    return token;
}
TensorTypeSyntax Parser::parse_tensor_type() {
    const Token element_type = expect(
        TokenKind::Identifier,
        "expected tensor element type"
    );

    expect(TokenKind::LeftBracket, "expected '[' after tensor element type");

    std::vector<std::size_t> shape;

    const Token first_dimension = expect(
        TokenKind::Integer,
        "expected tensor dimension"
    );

    shape.push_back(
        static_cast<std::size_t>(std::stoull(first_dimension.text))
    );

    while (check(TokenKind::Comma)) {
        advance();

        const Token dimension = expect(
            TokenKind::Integer,
            "expected tensor dimension after ','"
        );

        shape.push_back(
            static_cast<std::size_t>(std::stoull(dimension.text))
        );
    }

    expect(TokenKind::RightBracket, "expected ']' after tensor shape");

    return TensorTypeSyntax{
        element_type.text,
        shape,
        element_type.location
    };
}

TensorDeclaration Parser::parse_tensor_declaration() {
    const Token tensor_keyword = expect(
        TokenKind::KeywordTensor,
        "expected 'tensor'"
    );

    const Token name = expect(
        TokenKind::Identifier,
        "expected tensor name"
    );

    expect(TokenKind::Colon, "expected ':' after tensor name");

    const TensorTypeSyntax type = parse_tensor_type();

    return TensorDeclaration{
        tensor_keyword.location,
        name.text,
        type
    };
}


std::unique_ptr<Expression> Parser::parse_primary() {
    const Token name = expect(
        TokenKind::Identifier,
        "expected tensor name"
    );

    return std::make_unique<Expression>(
        Expression{
            Expression::Kind::Name,
            name.location,
            name.text,
            nullptr,
            nullptr
        }
    );
}

std::unique_ptr<Expression> Parser::parse_expression() {
    std::unique_ptr<Expression> expression = parse_primary();

    while (check(TokenKind::At)) {
        const Token at = expect(
            TokenKind::At,
            "expected '@'"
        );

        std::unique_ptr<Expression> right = parse_primary();

        expression = std::make_unique<Expression>(
            Expression{
                Expression::Kind::MatMul,
                at.location,
                "",
                std::move(expression),
                std::move(right)
            }
        );
    }

    return expression;
}

LetStatement Parser::parse_let_statement() {
    const Token let_keyword = expect(
        TokenKind::KeywordLet,
        "expected 'let'"
    );

    const Token name = expect(
        TokenKind::Identifier,
        "expected variable name after 'let'"
    );

    expect(TokenKind::Equal, "expected '=' after variable name");

    std::unique_ptr<Expression> value = parse_expression();

    return LetStatement{
        let_keyword.location,
        name.text,
        std::move(value)
    };
}

Program Parser::parse_program() {
    Program program;

    while (!check(TokenKind::EndOfFile)) {
        if (check(TokenKind::KeywordTensor)) {
            program.tensor_declarations.push_back(
                parse_tensor_declaration()
            );
        } else if (check(TokenKind::KeywordLet)) {
            program.let_statements.push_back(
                parse_let_statement()
            );
        } else {
            throw std::runtime_error(
                "expected 'tensor' or 'let' at line " +
                std::to_string(current_.location.line) +
                ", column " +
                std::to_string(current_.location.column)
            );
        }
    }

    return program;
}