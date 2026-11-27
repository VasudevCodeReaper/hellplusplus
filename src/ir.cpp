#include "ir.hpp"

#include <stdexcept>
#include <string>

IRGenerator::IRGenerator(const TypeChecker& checker)
    : checker_(checker) {
}

std::string IRGenerator::next_temporary() {
    const std::string temporary =
        "%" + std::to_string(temporary_count_);

    ++temporary_count_;

    return temporary;
}

TensorType IRGenerator::expression_type(
    const Expression& expression
) const {
    if (expression.kind == Expression::Kind::Name) {
        return checker_.type_of(expression.name);
    }

    const TensorType left_type = expression_type(*expression.left);
    const TensorType right_type = expression_type(*expression.right);

    return TensorType{
        left_type.element_type,
        {left_type.shape[0], right_type.shape[1]}
    };
}

std::string IRGenerator::lower_expression(
    const Expression& expression,
    IRProgram& program
) {
    if (expression.kind == Expression::Kind::Name) {
        const auto found = values_.find(expression.name);

        if (found != values_.end()) {
            return found->second;
        }

        return "@" + expression.name;
    }

    const std::string left = lower_expression(*expression.left, program);
    const std::string right = lower_expression(*expression.right, program);

    const std::string result = next_temporary();

    program.instructions.push_back(
        IRInstruction{
            result,
            "matmul",
            left,
            right,
            expression_type(expression)
        }
    );

    return result;
}

IRProgram IRGenerator::generate(const Program& program) {
    values_.clear();
    temporary_count_ = 0;

    IRProgram ir;

    for (const LetStatement& statement : program.let_statements) {
        const std::string value = lower_expression(
            *statement.value,
            ir
        );

        values_.emplace(statement.name, value);
    }

    return ir;
}