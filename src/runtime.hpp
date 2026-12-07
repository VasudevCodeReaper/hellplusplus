#pragma once

#include "ir.hpp"
#include "tensor.hpp"

#include <string>
#include <unordered_map>

class Runtime {
public:
    explicit Runtime(const IRProgram& program);

    void forward();
    void backward(const std::string& loss);
    void step(float learning_rate);

    const Tensor& value(const std::string& name) const;
    const Tensor& gradient(const std::string& name) const;

private:
    Tensor execute(const IRInstruction& instruction) const;
    void backward_instruction(const IRInstruction& instruction, const Tensor& upstream);
    void accumulate_gradient(const std::string& name, Tensor contribution);

    const IRProgram& program_;
    std::unordered_map<std::string, Tensor> inputs_;
    std::unordered_map<std::string, Tensor> results_;
    std::unordered_map<std::string, Tensor> gradients_;
};
