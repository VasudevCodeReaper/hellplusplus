#include "checker.hpp"
#include "ir.hpp"
#include "parser.hpp"
#include "runtime.hpp"
#include "tensor.hpp"

#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

IRProgram compile(std::string_view source) {
    Parser parser(source);
    Program program = parser.parse_program();
    TypeChecker checker;
    checker.check(program);
    return IRGenerator(checker).generate(program);
}

void expect_near(float actual, float expected, float tolerance, const std::string& name) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(
            name + ": expected " + std::to_string(expected) +
            ", got " + std::to_string(actual)
        );
    }
}

Tensor test_matrix(std::size_t rows, std::size_t columns, std::size_t offset) {
    Tensor matrix = Tensor::zeros({rows, columns});
    for (std::size_t index = 0; index < matrix.size(); ++index) {
        matrix.data()[index] = static_cast<float>((index + offset) % 11) - 5.0f;
    }
    return matrix;
}

Tensor transpose(const Tensor& input) {
    Tensor result = Tensor::zeros({input.columns(), input.rows()});
    for (std::size_t row = 0; row < input.rows(); ++row) {
        for (std::size_t column = 0; column < input.columns(); ++column) {
            result.at(column, row) = input.at(row, column);
        }
    }
    return result;
}

void test_matmul() {
    // Rectangular sizes deliberately cross the 32-element tile boundary.
    const Tensor left = test_matrix(35, 37, 0);
    const Tensor right = test_matrix(37, 41, 3);
    const Tensor left_transposed = transpose(left);
    const Tensor right_transposed = transpose(right);

    const Tensor results[] = {
        matmul(left, right),
        matmul(left_transposed, right, true, false),
        matmul(left, right_transposed, false, true),
        matmul(left_transposed, right_transposed, true, true)
    };

    for (std::size_t row = 0; row < left.rows(); ++row) {
        for (std::size_t column = 0; column < right.columns(); ++column) {
            float reference = 0.0f;
            for (std::size_t shared = 0; shared < left.columns(); ++shared) {
                reference += left.at(row, shared) * right.at(shared, column);
            }
            for (const Tensor& result : results) {
                expect_near(result.at(row, column), reference, 0.0f, "matmul");
            }
        }
    }
}

float evaluate_loss(const IRProgram& program, const std::string& loss) {
    Runtime runtime(program);
    runtime.forward();
    return runtime.value(loss).at(0, 0);
}

void test_gradients_and_update() {
    const IRProgram program = compile(R"(
        tensor x: f32[3, 2] = [[1, -1], [0.5, 2], [-2, 0]]
        tensor target: f32[3, 2] = [[0, 1], [1, 0], [0.5, -0.25]]
        parameter w: f32[2, 2] = [[0.125, -0.25], [0.5, 0.25]]
        parameter b: f32[1, 2] = [[1e-1, -2e-1]]
        parameter unused: f32[1, 1] = [[7]]

        let hidden = tanh(x @ w + b)
        let prediction = hidden + hidden
        let loss = mse(prediction, target)
        train loss epochs 1 lr 0.05
    )");

    Runtime runtime(program);
    runtime.forward();
    const std::string& loss = program.training->loss;
    const float initial_loss = runtime.value(loss).at(0, 0);
    runtime.backward(loss);

    constexpr float epsilon = 0.001f;
    for (std::size_t input = 0; input < program.inputs.size(); ++input) {
        const IRInput& original = program.inputs[input];
        if (original.name == "@unused") {
            continue;
        }
        const Tensor& gradient = runtime.gradient(original.name);
        for (std::size_t index = 0; index < original.data.size(); ++index) {
            IRProgram perturbed = program;
            perturbed.inputs[input].data[index] += epsilon;
            const float above = evaluate_loss(perturbed, loss);
            perturbed.inputs[input].data[index] = original.data[index] - epsilon;
            const float below = evaluate_loss(perturbed, loss);
            const float numerical = (above - below) / (2.0f * epsilon);

            expect_near(gradient.data()[index], numerical, 0.001f, original.name);
        }
    }

    const float rate = program.training->learning_rate;
    const float expected_weight =
        runtime.value("@w").at(0, 0) - rate * runtime.gradient("@w").at(0, 0);
    const float initial_target = runtime.value("@target").at(0, 1);
    runtime.step(rate);
    expect_near(runtime.value("@w").at(0, 0), expected_weight, 0.000001f, "SGD weight");
    expect_near(runtime.value("@target").at(0, 1), initial_target, 0.0f, "constant target");
    expect_near(runtime.value("@unused").at(0, 0), 7.0f, 0.0f, "unused parameter");
    runtime.forward();
    if (!(runtime.value(loss).at(0, 0) < initial_loss)) {
        throw std::runtime_error("one SGD step should lower the loss");
    }
}

void test_sum_and_bias_gradient() {
    const IRProgram program = compile(R"(
        tensor x: f32[2, 2] = [[1, 2], [3, 4]]
        parameter b: f32[1, 2] = [[5, 6]]
        let y = b + x
        let loss = sum(y + y)
        print loss
    )");

    Runtime runtime(program);
    runtime.forward();
    const std::string& loss = program.prints.front().value;
    expect_near(runtime.value(loss).at(0, 0), 64.0f, 0.0f, "sum");
    runtime.backward(loss);
    expect_near(runtime.gradient("@x").at(1, 0), 2.0f, 0.0f, "reused value gradient");
    expect_near(runtime.gradient("@b").at(0, 1), 4.0f, 0.0f, "broadcast bias gradient");
}

}

int main() {
    try {
        test_matmul();
        test_gradients_and_update();
        test_sum_and_bias_gradient();
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
