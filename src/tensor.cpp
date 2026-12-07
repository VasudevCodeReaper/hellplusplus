#include "tensor.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

#ifdef HELL_USE_OPENBLAS
#include <cblas.h>
#endif

namespace {

std::size_t number_of_elements(
    const std::vector<std::size_t>& shape
) {
    if (shape.size() != 2) {
        throw std::invalid_argument(
            "Tensor currently requires exactly two dimensions"
        );
    }

    if (shape[0] == 0 || shape[1] == 0) {
        throw std::invalid_argument(
            "Tensor dimensions must be greater than zero"
        );
    }

    if (shape[0] > std::numeric_limits<std::size_t>::max() / shape[1]) {
        throw std::length_error("Tensor shape is too large");
    }

    return shape[0] * shape[1];
}

}

Tensor::Tensor(
    std::vector<std::size_t> shape,
    std::vector<float> data
)
    : shape_(std::move(shape)),
      data_(std::move(data)) {
    const std::size_t expected_size =
        number_of_elements(shape_);

    if (data_.size() != expected_size) {
        throw std::invalid_argument(
            "Tensor data size does not match its shape"
        );
    }
}

Tensor Tensor::zeros(std::vector<std::size_t> shape) {
    const std::size_t size = number_of_elements(shape);

    return Tensor(
        std::move(shape),
        std::vector<float>(size, 0.0f)
    );
}

const std::vector<std::size_t>& Tensor::shape() const {
    return shape_;
}

std::size_t Tensor::rows() const {
    return shape_[0];
}

std::size_t Tensor::columns() const {
    return shape_[1];
}

std::size_t Tensor::size() const {
    return data_.size();
}

float* Tensor::data() {
    return data_.data();
}

const float* Tensor::data() const {
    return data_.data();
}

float& Tensor::at(
    std::size_t row,
    std::size_t column
) {
    if (row >= rows() || column >= columns()) {
        throw std::out_of_range("Tensor index is out of bounds");
    }

    return data_[row * columns() + column];
}

float Tensor::at(
    std::size_t row,
    std::size_t column
) const {
    if (row >= rows() || column >= columns()) {
        throw std::out_of_range("Tensor index is out of bounds");
    }

    return data_[row * columns() + column];
}

Tensor matmul(
    const Tensor& left,
    const Tensor& right,
    bool transpose_left,
    bool transpose_right
) {
    const std::size_t rows = transpose_left ? left.columns() : left.rows();
    const std::size_t shared_size = transpose_left ? left.rows() : left.columns();
    const std::size_t right_shared = transpose_right ? right.columns() : right.rows();
    const std::size_t columns = transpose_right ? right.rows() : right.columns();

    if (shared_size != right_shared) {
        throw std::invalid_argument(
            "matmul requires left columns to equal right rows"
        );
    }

    Tensor result = Tensor::zeros({rows, columns});
    const std::size_t left_stride = left.columns();
    const std::size_t right_stride = right.columns();

#ifdef HELL_USE_OPENBLAS
    const auto limit = static_cast<std::size_t>(std::numeric_limits<blasint>::max());
    if (rows <= limit && columns <= limit && shared_size <= limit) {
        cblas_sgemm(
            CblasRowMajor,
            transpose_left ? CblasTrans : CblasNoTrans,
            transpose_right ? CblasTrans : CblasNoTrans,
            static_cast<blasint>(rows),
            static_cast<blasint>(columns),
            static_cast<blasint>(shared_size),
            1.0f, left.data(), static_cast<blasint>(left_stride),
            right.data(), static_cast<blasint>(right_stride),
            0.0f, result.data(), static_cast<blasint>(columns)
        );
        return result;
    }
#endif

    if (transpose_right) {
        // Each dot product reads one original row from the right matrix.
        const std::size_t left_row_step = transpose_left ? 1 : left_stride;
        const std::size_t left_shared_step = transpose_left ? left_stride : 1;
        for (std::size_t row = 0; row < rows; ++row) {
            const float* left_row = left.data() + row * left_row_step;
            for (std::size_t column = 0; column < columns; ++column) {
                const float* right_row = right.data() + column * right_stride;
                float sum = 0.0f;
                for (std::size_t shared = 0; shared < shared_size; ++shared) {
                    sum += left_row[shared * left_shared_step] * right_row[shared];
                }
                result.data()[row * columns + column] = sum;
            }
        }
        return result;
    }

    const std::size_t left_row_step = transpose_left ? 1 : left_stride;
    const std::size_t left_shared_step = transpose_left ? left_stride : 1;
    constexpr std::size_t tile = 32;

    // Reuse each small output block, with adjacent columns in the inner loop.
    for (std::size_t row_start = 0; row_start < rows; row_start += tile) {
        for (std::size_t column_start = 0; column_start < columns; column_start += tile) {
            for (std::size_t shared_start = 0; shared_start < shared_size; shared_start += tile) {
                const std::size_t row_end = std::min(row_start + tile, rows);
                const std::size_t column_end = std::min(column_start + tile, columns);
                const std::size_t shared_end = std::min(shared_start + tile, shared_size);

                for (std::size_t row = row_start; row < row_end; ++row) {
                    const float* left_row = left.data() + row * left_row_step;
                    float* output_row = result.data() + row * columns;
                    for (std::size_t shared = shared_start; shared < shared_end; ++shared) {
                        const float left_value = left_row[shared * left_shared_step];
                        const float* right_row = right.data() + shared * right_stride;
                        for (std::size_t column = column_start; column < column_end; ++column) {
                            output_row[column] += left_value * right_row[column];
                        }
                    }
                }
            }
        }
    }

    return result;
}
