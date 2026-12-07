#include "parser.hpp"

#include <charconv>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

std::runtime_error parse_error(SourceLocation location, const std::string& message) {
    return std::runtime_error(
        message + " at line " + std::to_string(location.line) +
        ", column " + std::to_string(location.column)
    );
}

}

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
        throw parse_error(current_.location, message);
    }

    const Token token = current_;
    advance();

    return token;
}

void Parser::expect_word(std::string_view word) {
    if (!check(TokenKind::Identifier) || current_.text != word) {
        throw parse_error(current_.location, "expected '" + std::string(word) + "'");
    }

    advance();
}

std::size_t Parser::parse_size(const char* message) {
    const Token token = expect(TokenKind::Integer, message);
    const char* end = token.text.data() + token.text.size();
    std::size_t result = 0;
    const auto conversion = std::from_chars(token.text.data(), end, result);

    if (conversion.ec != std::errc{} || conversion.ptr != end) {
        throw parse_error(token.location, "integer is out of range");
    }

    return result;
}

float Parser::parse_number() {
    if (!check(TokenKind::Integer) && !check(TokenKind::Number)) {
        throw parse_error(current_.location, "expected a number");
    }

    const Token token = current_;
    advance();

    const char* end = token.text.data() + token.text.size();
    float result = 0.0f;
    const auto conversion = std::from_chars(token.text.data(), end, result);

    if (conversion.ec != std::errc{} || conversion.ptr != end) {
        throw parse_error(token.location, "number is out of range for f32");
    }

    return result;
}

TensorTypeSyntax Parser::parse_tensor_type() {
    const Token element_type = expect(
        TokenKind::Identifier,
        "expected tensor element type"
    );

    expect(TokenKind::LeftBracket, "expected '[' after tensor element type");

    std::vector<std::size_t> shape;

    shape.push_back(parse_size("expected tensor dimension"));

    while (check(TokenKind::Comma)) {
        advance();

        shape.push_back(parse_size("expected tensor dimension after ','"));
    }

    expect(TokenKind::RightBracket, "expected ']' after tensor shape");

    return TensorTypeSyntax{
        element_type.text,
        std::move(shape),
        element_type.location
    };
}

std::vector<std::vector<float>> Parser::parse_matrix() {
    expect(TokenKind::LeftBracket, "expected '[' to start matrix");

    std::vector<std::vector<float>> rows;
    while (true) {
        expect(TokenKind::LeftBracket, "expected '[' to start matrix row");

        std::vector<float> row;
        row.push_back(parse_number());
        while (check(TokenKind::Comma)) {
            advance();
            row.push_back(parse_number());
        }

        expect(TokenKind::RightBracket, "expected ']' after matrix row");
        rows.push_back(std::move(row));
        if (!check(TokenKind::Comma)) {
            break;
        }
        advance();
    }

    expect(TokenKind::RightBracket, "expected ']' after matrix");
    return rows;
}

TensorDeclaration Parser::parse_tensor_declaration() {
    const Token keyword = current_;
    const bool trainable = check(TokenKind::KeywordParameter);
    advance();

    const Token name = expect(
        TokenKind::Identifier,
        "expected tensor name"
    );

    expect(TokenKind::Colon, "expected ':' after tensor name");

    TensorDeclaration declaration{
        keyword.location,
        name.text,
        parse_tensor_type(),
        trainable,
        TensorInitializer::Unbound,
        {}
    };

    if (check(TokenKind::Equal)) {
        advance();

        if (check(TokenKind::Identifier) && current_.text == "zeros") {
            declaration.initializer = TensorInitializer::Zeros;
            advance();
        } else if (check(TokenKind::Identifier) && current_.text == "xavier") {
            declaration.initializer = TensorInitializer::Xavier;
            advance();
        } else if (check(TokenKind::LeftBracket)) {
            declaration.initializer = TensorInitializer::Values;
            declaration.values = parse_matrix();
        } else {
            throw parse_error(current_.location, "expected a matrix, 'zeros' or 'xavier'");
        }
    }

    return declaration;
}

std::unique_ptr<Expression> Parser::parse_primary() {
    if (check(TokenKind::LeftParen)) {
        advance();
        std::unique_ptr<Expression> expression = parse_expression();
        expect(TokenKind::RightParen, "expected ')' after expression");
        return expression;
    }

    const Token name = expect(
        TokenKind::Identifier,
        "expected tensor name or expression"
    );

    if (!check(TokenKind::LeftParen)) {
        return std::make_unique<Expression>(Expression{
            Expression::Kind::Name,
            name.location,
            name.text,
            nullptr,
            nullptr
        });
    }

    Expression::Kind kind;
    if (name.text == "tanh") {
        kind = Expression::Kind::Tanh;
    } else if (name.text == "sum") {
        kind = Expression::Kind::Sum;
    } else if (name.text == "mse") {
        kind = Expression::Kind::Mse;
    } else {
        throw parse_error(name.location, "unknown operation '" + name.text + "'");
    }

    advance();
    std::unique_ptr<Expression> left = parse_expression();
    std::unique_ptr<Expression> right;
    if (kind == Expression::Kind::Mse) {
        expect(TokenKind::Comma, "expected ',' between arguments to mse");
        right = parse_expression();
    }
    expect(TokenKind::RightParen, "expected ')' after arguments");

    return std::make_unique<Expression>(Expression{
        kind, name.location, "", std::move(left), std::move(right)
    });
}

std::unique_ptr<Expression> Parser::parse_expression() {
    std::unique_ptr<Expression> expression = parse_matmul();

    while (check(TokenKind::Plus)) {
        const Token plus = expect(TokenKind::Plus, "expected '+'");
        std::unique_ptr<Expression> right = parse_matmul();

        expression = std::make_unique<Expression>(Expression{
            Expression::Kind::Add,
            plus.location,
            "",
            std::move(expression),
            std::move(right)
        });
    }

    return expression;
}

std::unique_ptr<Expression> Parser::parse_matmul() {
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

TrainingStatement Parser::parse_training() {
    const Token keyword = expect(TokenKind::KeywordTrain, "expected 'train'");
    const Token loss = expect(TokenKind::Identifier, "expected loss name after 'train'");

    expect_word("epochs");
    const std::size_t epochs = parse_size("expected a whole number of epochs");

    expect_word("lr");
    const float learning_rate = parse_number();

    return TrainingStatement{keyword.location, loss.text, epochs, learning_rate};
}

Program Parser::parse_program() {
    Program program;

    while (check(TokenKind::KeywordTensor) || check(TokenKind::KeywordParameter) ||
           check(TokenKind::KeywordLet)) {
        if (check(TokenKind::KeywordLet)) {
            program.let_statements.push_back(
                parse_let_statement()
            );
        } else {
            program.tensor_declarations.push_back(
                parse_tensor_declaration()
            );
        }
    }

    if (check(TokenKind::KeywordTrain)) {
        program.training = parse_training();
    }

    while (check(TokenKind::KeywordPrint)) {
        expect(TokenKind::KeywordPrint, "expected 'print'");
        const Token name = expect(TokenKind::Identifier, "expected tensor name after 'print'");
        program.prints.push_back(PrintStatement{name.location, name.text});
    }

    expect(TokenKind::EndOfFile, "expected a definition, one 'train', or a final 'print'");
    return program;
}
