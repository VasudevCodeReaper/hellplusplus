#include "ir.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace {

IROperation lower_operation(Expression::Kind kind) {
    switch (kind) {
        case Expression::Kind::MatMul:
            return IROperation::MatMul;
        case Expression::Kind::Add:
            return IROperation::Add;
        case Expression::Kind::Tanh:
            return IROperation::Tanh;
        case Expression::Kind::Sum:
            return IROperation::Sum;
        case Expression::Kind::Mse:
            return IROperation::Mse;
        case Expression::Kind::Name:
            break;
    }

    throw std::logic_error("a tensor name does not produce an IR operation");
}

}

const char* operation_name(IROperation operation) {
    switch (operation) {
        case IROperation::MatMul:
            return "matmul";
        case IROperation::Add:
            return "add";
        case IROperation::Tanh:
            return "tanh";
        case IROperation::Sum:
            return "sum";
        case IROperation::Mse:
            return "mse";
    }

    throw std::logic_error("unknown IR operation");
}

IRGenerator::IRGenerator(const TypeChecker& checker)
    : checker_(checker) {
}

std::string IRGenerator::next_temporary() {
    const std::string temporary =
        "%" + std::to_string(temporary_count_);

    ++temporary_count_;

    return temporary;
}

std::string IRGenerator::lower_expression(
    const Expression& expression,
    IRProgram& program
) {
    if (expression.kind == Expression::Kind::Name) {
        return values_.at(expression.name);
    }

    const std::string left = lower_expression(*expression.left, program);
    std::string right;
    if (expression.right) {
        right = lower_expression(*expression.right, program);
    }

    const std::string result = next_temporary();

    program.instructions.push_back(
        IRInstruction{
            result,
            lower_operation(expression.kind),
            left,
            right,
            checker_.type_of(expression)
        }
    );

    return result;
}

IRProgram IRGenerator::generate(const Program& program) {
    values_.clear();
    temporary_count_ = 0;

    IRProgram ir;

    for (const TensorDeclaration& declaration : program.tensor_declarations) {
        const std::string name = "@" + declaration.name;
        values_.emplace(declaration.name, name);

        IRInput input{
            name, checker_.type_of(declaration.name), declaration.trainable,
            declaration.initializer, {}
        };

        for (const auto& row : declaration.values) {
            input.data.insert(input.data.end(), row.begin(), row.end());
        }

        ir.inputs.push_back(std::move(input));
    }

    for (const LetStatement& statement : program.let_statements) {
        const std::string value = lower_expression(
            *statement.value,
            ir
        );

        values_.emplace(statement.name, value);
    }

    if (program.training) {
        const TrainingStatement& training = *program.training;
        ir.training = IRTraining{
            values_.at(training.loss), training.epochs, training.learning_rate
        };
    }

    for (const PrintStatement& statement : program.prints) {
        ir.prints.push_back(IRPrint{statement.name, values_.at(statement.name)});
    }

    return ir;
}
