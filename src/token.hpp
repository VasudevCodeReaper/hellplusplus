#pragma once

#include <cstddef>
#include <string>


enum class TokenKind {
    EndOfFile,

    Identifier,
    Integer,

    KeywordTensor,
    KeywordLet,

    Colon,
    LeftBracket,
    RightBracket,
    Comma,
    Equal,
    At
};


struct SourceLocation {
    std::size_t line = 1;
    std::size_t column = 1;
};

struct Token {
    TokenKind kind;
    std::string text;
    SourceLocation location;
};