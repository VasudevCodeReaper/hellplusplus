#pragma once 

#include "token.hpp"

#include <cstddef>
#include <string_view>

class Lexer {
public:
    explicit Lexer(std::string_view source);

    Token next();
private:
    bool at_end() const;
    char current() const;
    char advance();

    void skip_whitespace();

    Token read_identifier_or_keyword();
    Token read_integer();

    std::string_view source_;
    std::size_t index_ = 0;
    SourceLocation location_{};
};