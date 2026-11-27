#include "checker.hpp"
#include "ir.hpp"
#include "parser.hpp"

#include <cstddef>
#include <exception>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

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
    if (expression.kind == Expression::Kind::Name) {
        std::cout << expression.name;
        return;
    }

    std::cout << "(";
    print_expression(*expression.left);
    std::cout << " @ ";
    print_expression(*expression.right);
    std::cout << ")";
}

void print_program(const Program& program) {
    std::cout << "Parsed program:\n";

    for (const TensorDeclaration& declaration : program.tensor_declarations) {
        std::cout << "  tensor "
                  << declaration.name
                  << ": "
                  << declaration.type.element_type;

        print_shape(declaration.type.shape);

        std::cout << "\n";
    }

    for (const LetStatement& statement : program.let_statements) {
        std::cout << "  let "
                  << statement.name
                  << " = ";

        print_expression(*statement.value);

        std::cout << "\n";
    }
}

void print_ir(const IRProgram& program) {
    std::cout << "IR:\n";

    for (const IRInstruction& instruction : program.instructions) {
        std::cout << "  "
                  << instruction.result
                  << " = "
                  << instruction.operation
                  << " "
                  << instruction.left
                  << ", "
                  << instruction.right
                  << " : ";

        print_tensor_type(instruction.type);

        std::cout << "\n";
    }
}

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "usage: hellc <source-file>\n";
        return 1;
    }

    const std::string source_path = argv[1];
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

    try {
        Parser parser(source);
        Program program = parser.parse_program();

        TypeChecker checker;
        checker.check(program);

        IRGenerator ir_generator(checker);
        IRProgram ir = ir_generator.generate(program);

        std::cout << "HELL++ v0.1\n";
        print_program(program);
        print_ir(ir);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
}