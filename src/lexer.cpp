#include "lexer.hpp"

#include <cctype>
#include <stdexcept>
#include <string>

namespace {

bool is_identifier_start(char character) {
    const unsigned char value = static_cast<unsigned char>(character);

    return std::isalpha(value) || character == '_';
}

bool is_identifier_continue(char character) {
    const unsigned char value = static_cast<unsigned char>(character);

    return std::isalnum(value) || character == '_';
}

bool is_digit(char character) {
    return std::isdigit(static_cast<unsigned char>(character)) != 0;
}

}

Lexer::Lexer(std::string_view source)
    : source_(source) {
}

bool Lexer::at_end() const {
    return index_ >= source_.size();
}

char Lexer::current() const {
    return source_[index_];
}

char Lexer::advance() {
    const char character = current();

    ++index_;

    if (character == '\n') {
        ++location_.line;
        location_.column = 1;
    } else {
        ++location_.column;
    }

    return character;
}

void Lexer::skip_whitespace() {
    while (!at_end()) {
        const char character = current();

        if (character == ' ' ||
            character == '\t' ||
            character == '\r' ||
            character == '\n') {
            advance();
        } else if (character == '#') {
            while (!at_end() && current() != '\n') {
                advance();
            }
        } else {
            return;
        }
    }
}

Token Lexer::read_identifier_or_keyword() {
    const SourceLocation start = location_;
    const std::size_t start_index = index_;

    while (!at_end() && is_identifier_continue(current())) {
        advance();
    }

    const std::string text(source_.substr(start_index, index_ - start_index));

    if (text == "tensor") {
        return Token{TokenKind::KeywordTensor, text, start};
    }

    if (text == "parameter") {
        return Token{TokenKind::KeywordParameter, text, start};
    }

    if (text == "let") {
        return Token{TokenKind::KeywordLet, text, start};
    }

    if (text == "train") {
        return Token{TokenKind::KeywordTrain, text, start};
    }

    if (text == "print") {
        return Token{TokenKind::KeywordPrint, text, start};
    }

    return Token{TokenKind::Identifier, text, start};
}

Token Lexer::read_number() {
    const SourceLocation start = location_;
    const std::size_t start_index = index_;
    TokenKind kind = TokenKind::Integer;

    if (current() == '-') {
        advance();
        kind = TokenKind::Number;
    }

    const auto read_digits = [&]() {
        if (at_end() || !is_digit(current())) {
            throw std::runtime_error(
                "expected digits in number at line " +
                std::to_string(start.line) + ", column " +
                std::to_string(start.column)
            );
        }

        while (!at_end() && is_digit(current())) {
            advance();
        }
    };

    read_digits();

    if (!at_end() && current() == '.') {
        advance();
        read_digits();
        kind = TokenKind::Number;
    }

    if (!at_end() && (current() == 'e' || current() == 'E')) {
        advance();
        if (!at_end() && (current() == '+' || current() == '-')) {
            advance();
        }
        read_digits();
        kind = TokenKind::Number;
    }

    const std::string text(source_.substr(start_index, index_ - start_index));

    return Token{kind, text, start};
}

Token Lexer::next() {
    skip_whitespace();

    const SourceLocation start = location_;

    if (at_end()) {
        return Token{TokenKind::EndOfFile, "", start};
    }

    const char character = current();

    if (is_identifier_start(character)) {
        return read_identifier_or_keyword();
    }

    if (is_digit(character) || character == '-') {
        return read_number();
    }

    advance();

    switch (character) {
        case ':':
            return Token{TokenKind::Colon, ":", start};
        case '[':
            return Token{TokenKind::LeftBracket, "[", start};
        case ']':
            return Token{TokenKind::RightBracket, "]", start};
        case '(':
            return Token{TokenKind::LeftParen, "(", start};
        case ')':
            return Token{TokenKind::RightParen, ")", start};
        case ',':
            return Token{TokenKind::Comma, ",", start};
        case '=':
            return Token{TokenKind::Equal, "=", start};
        case '@':
            return Token{TokenKind::At, "@", start};
        case '+':
            return Token{TokenKind::Plus, "+", start};
        default:
            throw std::runtime_error(
                "unexpected character '" + std::string(1, character) +
                "' at line " + std::to_string(start.line) +
                ", column " + std::to_string(start.column)
            );
    }
}
