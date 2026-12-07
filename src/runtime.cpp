#include "runtime.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

Tensor initialize_tensor(const IRInput& input, std::mt19937& random) {
    if (input.initializer == TensorInitializer::Values) {
        return Tensor(input.type.shape, input.data);
    }

    Tensor tensor = Tensor::zeros(input.type.shape);
    if (input.initializer == TensorInitializer::Xavier) {
        const float fan_in = static_cast<float>(tensor.rows());
        const float fan_out = static_cast<float>(tensor.columns());
        const float limit = std::sqrt(6.0f / (fan_in + fan_out));
        for (std::size_t index = 0; index < tensor.size(); ++index) {
            // Use the same 24 random bits on every standard-library implementation.
            constexpr float random_range = 16777216.0f;
            const float unit = static_cast<float>(random() >> 8) / random_range;
            tensor.data()[index] = (2.0f * unit - 1.0f) * limit;
        }
    }

    return tensor;
}

Tensor add(const Tensor& left, const Tensor& right) {
    const std::size_t rows = std::max(left.rows(), right.rows());
    const std::size_t columns = left.columns();
    Tensor result = Tensor::zeros({rows, columns});

    for (std::size_t row = 0; row < rows; ++row) {
        const std::size_t left_row = left.rows() == 1 ? 0 : row;
        const std::size_t right_row = right.rows() == 1 ? 0 : row;
        for (std::size_t column = 0; column < columns; ++column) {
            result.data()[row * columns + column] =
                left.data()[left_row * columns + column] +
                right.data()[right_row * columns + column];
        }
    }

    return result;
}

Tensor tanh_tensor(const Tensor& input) {
    Tensor result = Tensor::zeros(input.shape());
    for (std::size_t index = 0; index < input.size(); ++index) {
        result.data()[index] = std::tanh(input.data()[index]);
    }
    return result;
}

Tensor sum(const Tensor& input) {
    double total = 0.0;
    for (std::size_t index = 0; index < input.size(); ++index) {
        total += input.data()[index];
    }
    return Tensor({1, 1}, {static_cast<float>(total)});
}

Tensor mse(const Tensor& prediction, const Tensor& target) {
    double squared_error = 0.0;
    for (std::size_t index = 0; index < prediction.size(); ++index) {
        const double difference =
            static_cast<double>(prediction.data()[index]) - target.data()[index];
        squared_error += difference * difference;
    }
    const float mean = static_cast<float>(squared_error / prediction.size());
    return Tensor({1, 1}, {mean});
}

Tensor gradient_for_add(const Tensor& upstream, const Tensor& input) {
    if (upstream.rows() == input.rows()) {
        return upstream;
    }

    // A one-row bias was used once per example, so add its row contributions.
    Tensor result = Tensor::zeros(input.shape());
    for (std::size_t row = 0; row < upstream.rows(); ++row) {
        for (std::size_t column = 0; column < upstream.columns(); ++column) {
            result.data()[column] += upstream.data()[row * upstream.columns() + column];
        }
    }
    return result;
}

}

Runtime::Runtime(const IRProgram& program)
    : program_(program) {
    std::mt19937 random(42);
    for (const IRInput& input : program_.inputs) {
        if (input.initializer != TensorInitializer::Unbound) {
            inputs_.emplace(input.name, initialize_tensor(input, random));
        }
    }
}

const Tensor& Runtime::value(const std::string& name) const {
    if (!name.empty() && name.front() == '@') {
        const auto input = inputs_.find(name);
        if (input == inputs_.end()) {
            throw std::runtime_error(
                "tensor '" + name.substr(1) + "' has no values; add an initializer to run it"
            );
        }
        return input->second;
    }

    return results_.at(name);
}

const Tensor& Runtime::gradient(const std::string& name) const {
    return gradients_.at(name);
}

Tensor Runtime::execute(const IRInstruction& instruction) const {
    const Tensor& left = value(instruction.left);
    switch (instruction.operation) {
        case IROperation::MatMul:
            return matmul(left, value(instruction.right));
        case IROperation::Add:
            return add(left, value(instruction.right));
        case IROperation::Tanh:
            return tanh_tensor(left);
        case IROperation::Sum:
            return sum(left);
        case IROperation::Mse:
            return mse(left, value(instruction.right));
    }
    throw std::logic_error("unknown IR operation");
}

void Runtime::forward() {
    results_.clear();
    gradients_.clear();

    for (const IRInstruction& instruction : program_.instructions) {
        results_.emplace(instruction.result, execute(instruction));
    }
}

void Runtime::accumulate_gradient(const std::string& name, Tensor contribution) {
    const auto existing = gradients_.find(name);
    if (existing == gradients_.end()) {
        gradients_.emplace(name, std::move(contribution));
        return;
    }

    Tensor& total = existing->second;
    for (std::size_t index = 0; index < total.size(); ++index) {
        total.data()[index] += contribution.data()[index];
    }
}

void Runtime::backward_instruction(
    const IRInstruction& instruction,
    const Tensor& upstream
) {
    const Tensor& left = value(instruction.left);

    switch (instruction.operation) {
        case IROperation::MatMul: {
            const Tensor& right = value(instruction.right);
            // For Z = A @ B: dA = dZ @ B^T, and dB = A^T @ dZ.
            accumulate_gradient(instruction.left, matmul(upstream, right, false, true));
            accumulate_gradient(instruction.right, matmul(left, upstream, true, false));
            return;
        }
        case IROperation::Add: {
            const Tensor& right = value(instruction.right);
            accumulate_gradient(instruction.left, gradient_for_add(upstream, left));
            accumulate_gradient(instruction.right, gradient_for_add(upstream, right));
            return;
        }
        case IROperation::Tanh: {
            const Tensor& output = value(instruction.result);
            Tensor contribution = Tensor::zeros(left.shape());
            for (std::size_t index = 0; index < output.size(); ++index) {
                const float activated = output.data()[index];
                contribution.data()[index] = upstream.data()[index] *
                    (1.0f - activated * activated);
            }
            accumulate_gradient(instruction.left, std::move(contribution));
            return;
        }
        case IROperation::Sum: {
            std::vector<float> data(left.size(), upstream.at(0, 0));
            accumulate_gradient(instruction.left, Tensor(left.shape(), std::move(data)));
            return;
        }
        case IROperation::Mse: {
            const Tensor& right = value(instruction.right);
            const float scale = (2.0f / static_cast<float>(left.size())) * upstream.at(0, 0);
            Tensor left_gradient = Tensor::zeros(left.shape());
            Tensor right_gradient = Tensor::zeros(right.shape());
            for (std::size_t index = 0; index < left.size(); ++index) {
                const float contribution = scale * (left.data()[index] - right.data()[index]);
                left_gradient.data()[index] = contribution;
                right_gradient.data()[index] = -contribution;
            }
            accumulate_gradient(instruction.left, std::move(left_gradient));
            accumulate_gradient(instruction.right, std::move(right_gradient));
            return;
        }
    }
    throw std::logic_error("unknown IR operation");
}

void Runtime::backward(const std::string& loss) {
    gradients_.clear();

    const Tensor& loss_value = value(loss);
    if (loss_value.rows() != 1 || loss_value.columns() != 1) {
        throw std::invalid_argument("backward requires a scalar loss with shape [1, 1]");
    }

    if (!std::isfinite(loss_value.at(0, 0))) {
        throw std::runtime_error("loss became non-finite; try a smaller learning rate");
    }

    // The derivative of the loss with respect to itself is 1.
    gradients_.emplace(loss, Tensor({1, 1}, {1.0f}));

    for (auto instruction = program_.instructions.rbegin();
         instruction != program_.instructions.rend();
         ++instruction) {
        const auto upstream = gradients_.find(instruction->result);
        if (upstream != gradients_.end()) {
            backward_instruction(*instruction, upstream->second);
        }
    }
}

void Runtime::step(float learning_rate) {
    if (!std::isfinite(learning_rate) || learning_rate <= 0.0f) {
        throw std::invalid_argument("learning rate must be positive and finite");
    }

    std::vector<std::pair<Tensor*, Tensor>> updates;
    for (const IRInput& input : program_.inputs) {
        if (!input.trainable) {
            continue;
        }

        const auto found = gradients_.find(input.name);
        if (found == gradients_.end()) {
            continue;
        }

        Tensor& parameter = inputs_.at(input.name);
        const Tensor& gradient = found->second;
        Tensor next = Tensor::zeros(parameter.shape());
        for (std::size_t index = 0; index < parameter.size(); ++index) {
            next.data()[index] = parameter.data()[index] - learning_rate * gradient.data()[index];
            if (!std::isfinite(next.data()[index])) {
                throw std::runtime_error("parameter update became non-finite; try a smaller learning rate");
            }
        }
        updates.emplace_back(&parameter, std::move(next));
    }

    if (updates.empty()) {
        throw std::runtime_error("loss must depend on at least one trainable parameter");
    }

    // Apply the update only once every new parameter value has been checked.
    for (auto& update : updates) {
        *update.first = std::move(update.second);
    }

    results_.clear();
    gradients_.clear();
}
