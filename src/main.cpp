#include "checker.hpp"
#include "ir.hpp"
#include "parser.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void print_shape(const std::vector<std::size_t>& shape) {
    std::cout << "[";

    for (std::size_t index = 0; index < shape.size(); ++index) {
        if (index != 0) {
            std::cout << ", ";
        }

        std::cout << shape[index];
    }

    std::cout << "]";
}

void print_tensor_type(const TensorType& type) {
    std::cout << "tensor<"
              << type.element_type
              << ">";

    print_shape(type.shape);
}

void print_expression(const Expression& expression) {
    switch (expression.kind) {
        case Expression::Kind::Name:
            std::cout << expression.name;
            return;
        case Expression::Kind::MatMul:
        case Expression::Kind::Add:
            std::cout << "(";
            print_expression(*expression.left);
            std::cout << (expression.kind == Expression::Kind::MatMul ? " @ " : " + ");
            print_expression(*expression.right);
            std::cout << ")";
            return;
        case Expression::Kind::Tanh:
            std::cout << "tanh";
            break;
        case Expression::Kind::Sum:
            std::cout << "sum";
            break;
        case Expression::Kind::Mse:
            std::cout << "mse";
            break;
    }

    std::cout << "(";
    print_expression(*expression.left);
    if (expression.right) {
        std::cout << ", ";
        print_expression(*expression.right);
    }
    std::cout << ")";
}

void print_program(const Program& program) {
    std::cout << "Parsed program:\n";

    for (const TensorDeclaration& declaration : program.tensor_declarations) {
        std::cout << (declaration.trainable ? "  parameter " : "  tensor ")
                  << declaration.name
                  << ": "
                  << declaration.type.element_type;

        print_shape(declaration.type.shape);

        switch (declaration.initializer) {
            case TensorInitializer::Unbound:
                break;
            case TensorInitializer::Values:
                std::cout << " = matrix";
                break;
            case TensorInitializer::Zeros:
                std::cout << " = zeros";
                break;
            case TensorInitializer::Xavier:
                std::cout << " = xavier";
                break;
        }
        std::cout << "\n";
    }

    for (const LetStatement& statement : program.let_statements) {
        std::cout << "  let "
                  << statement.name
                  << " = ";

        print_expression(*statement.value);

        std::cout << "\n";
    }

    if (program.training) {
        const TrainingStatement& training = *program.training;
        std::cout << "  train " << training.loss << " epochs " << training.epochs
                  << " lr " << training.learning_rate << "\n";
    }

    for (const PrintStatement& statement : program.prints) {
        std::cout << "  print " << statement.name << "\n";
    }
}

void print_ir(const IRProgram& program) {
    std::cout << "IR:\n";

    for (const IRInstruction& instruction : program.instructions) {
        std::cout << "  "
                  << instruction.result
                  << " = "
                  << operation_name(instruction.operation)
                  << " "
                  << instruction.left;

        if (!instruction.right.empty()) {
            std::cout << ", " << instruction.right;
        }

        std::cout << " : ";
        print_tensor_type(instruction.type);

        std::cout << "\n";
    }
}

void print_tensor(const std::string& name, const Tensor& tensor) {
    std::cout << name << " ";
    print_shape(tensor.shape());
    std::cout << "\n";

    for (std::size_t row = 0; row < tensor.rows(); ++row) {
        std::cout << "  [";
        for (std::size_t column = 0; column < tensor.columns(); ++column) {
            if (column != 0) {
                std::cout << ", ";
            }
            std::cout << tensor.at(row, column);
        }
        std::cout << "]\n";
    }
}

float current_loss(const Runtime& runtime, const std::string& loss) {
    const float value = runtime.value(loss).at(0, 0);
    if (!std::isfinite(value)) {
        throw std::runtime_error("loss became non-finite; try a smaller learning rate");
    }
    return value;
}

void train(Runtime& runtime, const IRTraining& training) {
    const std::size_t interval = std::max(std::size_t{1}, training.epochs / 10);
    std::cout << "Initial loss: " << current_loss(runtime, training.loss) << "\n";

    for (std::size_t epoch = 0; epoch < training.epochs; ++epoch) {
        runtime.backward(training.loss);
        runtime.step(training.learning_rate);
        runtime.forward();

        const std::size_t completed = epoch + 1;
        if (completed % interval == 0 || completed == training.epochs) {
            const float loss = current_loss(runtime, training.loss);
            std::cout << "Epoch " << completed << "/" << training.epochs
                      << "  loss: " << loss << "\n";
        }
    }
}

void run_program(const IRProgram& ir) {
    Runtime runtime(ir);
    runtime.forward();

    std::cout << std::fixed << std::setprecision(6);
    if (ir.training) {
        train(runtime, *ir.training);
    }

    for (const IRPrint& output : ir.prints) {
        print_tensor(output.name, runtime.value(output.value));
    }
}

void print_usage(std::ostream& output) {
    output << "usage: hellc run <source-file>\n"
              "       hellc --ir <source-file>\n"
              "       hellc <source-file>\n";
}

}

int main(int argc, char* argv[]) {
    const std::string_view command = argc > 1 ? argv[1] : "";
    if (argc == 2 && command == "--help") {
        print_usage(std::cout);
        return 0;
    }

    const bool run_requested = argc == 3 && command == "run";
    const bool ir_only = argc == 3 && command == "--ir";
    const bool file_only = argc == 2 && command != "run" && command != "--ir";
    if (!run_requested && !ir_only && !file_only) {
        print_usage(std::cerr);
        return 1;
    }

    const std::string source_path = argv[file_only ? 1 : 2];
    std::ifstream input(source_path);

    if (!input) {
        std::cerr << "error: could not open '" << source_path << "'\n";
        return 1;
    }

    std::string source;
    std::string line;

    while (std::getline(input, line)) {
        source += line;
        source += '\n';
    }

    if (input.bad()) {
        std::cerr << "error: could not read '" << source_path << "'\n";
        return 1;
    }

    try {
        Parser parser(source);
        Program program = parser.parse_program();

        TypeChecker checker;
        checker.check(program);

        IRGenerator ir_generator(checker);
        IRProgram ir = ir_generator.generate(program);

        std::cout << "HELL++ v" << HELL_VERSION << "\n";
        if (run_requested || (file_only && (ir.training || !ir.prints.empty()))) {
            run_program(ir);
        } else {
            print_program(program);
            print_ir(ir);
        }
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
}
