#pragma once

#include <cstddef>
#include <vector>

class Tensor {
public:
    Tensor(
        std::vector<std::size_t> shape,
        std::vector<float> data
    );

    static Tensor zeros(std::vector<std::size_t> shape);

    const std::vector<std::size_t>& shape() const;

    std::size_t rows() const;
    std::size_t columns() const;
    std::size_t size() const;

    float* data();
    const float* data() const;

    float& at(std::size_t row, std::size_t column);

    float at(
        std::size_t row,
        std::size_t column
    ) const;

private:
    std::vector<std::size_t> shape_;
    std::vector<float> data_;
};

Tensor matmul(
    const Tensor& left,
    const Tensor& right,
    bool transpose_left = false,
    bool transpose_right = false
);
