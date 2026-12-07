#include "tensor.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    for (const std::size_t size : {std::size_t{128}, std::size_t{512}, std::size_t{1024}}) {
        Tensor left = Tensor::zeros({size, size});
        Tensor right = Tensor::zeros({size, size});
        for (std::size_t index = 0; index < left.size(); ++index) {
            left.data()[index] = (static_cast<float>(index % 113) - 56.0f) / 113.0f;
            right.data()[index] = (static_cast<float>(index % 89) - 44.0f) / 89.0f;
        }

        std::vector<double> samples;
        double checksum = 0.0;
        for (int run = 0; run < 9; ++run) {
            const auto start = std::chrono::steady_clock::now();
            const Tensor result = matmul(left, right);
            const auto end = std::chrono::steady_clock::now();
            if (run >= 2) {
                samples.push_back(std::chrono::duration<double, std::milli>(end - start).count());
            }
            checksum += result.at(size - 1, size - 1);
        }

        std::sort(samples.begin(), samples.end());
        std::cout << size << " x " << size << " median " << std::fixed
                  << std::setprecision(4) << samples[samples.size() / 2]
                  << " ms, checksum " << checksum << "\n";
    }
}
