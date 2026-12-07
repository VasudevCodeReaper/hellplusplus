#pragma once

#include "ast.hpp"
#include "checker.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

enum class IROperation {
    MatMul,
    Add,
    Tanh,
    Sum,
    Mse
};

const char* operation_name(IROperation operation);

struct IRInput {
    std::string name;
    TensorType type;
    bool trainable;
    TensorInitializer initializer;
    std::vector<float> data;
};

struct IRInstruction {
    std::string result;
    IROperation operation;
    std::string left;
    std::string right;
    TensorType type;
};

struct IRTraining {
    std::string loss;
    std::size_t epochs;
    float learning_rate;
};

struct IRPrint {
    std::string name;
    std::string value;
};

struct IRProgram {
    std::vector<IRInput> inputs;
    std::vector<IRInstruction> instructions;
    std::optional<IRTraining> training;
    std::vector<IRPrint> prints;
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

    std::string next_temporary();

    const TypeChecker& checker_;
    std::unordered_map<std::string, std::string> values_;
    std::size_t temporary_count_ = 0;
};
