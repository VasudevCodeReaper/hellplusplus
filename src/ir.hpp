#pragma once

#include "ast.hpp"
#include "checker.hpp"

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

struct IRInstruction {
    std::string result;
    std::string operation;
    std::string left;
    std::string right;
    TensorType type;
};

struct IRProgram {
    std::vector<IRInstruction> instructions;
};

class IRGenerator {
public:
    explicit IRGenerator(const TypeChecker& checker);

    IRProgram generate(const Program& program);

private:
    std::string lower_expression(
        const Expression& expression,
        IRProgram& program
    );

    TensorType expression_type(const Expression& expression) const;

    std::string next_temporary();

    const TypeChecker& checker_;
    std::unordered_map<std::string, std::string> values_;
    std::size_t temporary_count_ = 0;
};