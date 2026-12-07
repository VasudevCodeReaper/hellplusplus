#pragma once

#include <cstddef>
#include <string>


enum class TokenKind {
    EndOfFile,

    Identifier,
    Integer,
    Number,

    KeywordTensor,
    KeywordParameter,
    KeywordLet,
    KeywordTrain,
    KeywordPrint,

    Colon,
    LeftBracket,
    RightBracket,
    LeftParen,
    RightParen,
    Comma,
    Equal,
    At,
    Plus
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
