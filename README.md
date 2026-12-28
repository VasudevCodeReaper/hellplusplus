# HELL++

A small language for writing neural networks. It checks every matrix shape before anything runs, works out the gradients by itself, and trains on your CPU. Written from scratch in 2,000 lines of C++17, using nothing but the standard library.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="https://raw.githubusercontent.com/VasudevCodeReaper/hellplusplus/main/docs/img/flame.png">
  <img src="docs/img/flame.webp" width="100%" alt="A HELL++ program of 14 statements next to the picture that its network draws. Over 40,000 rounds of training, a random glow turns into a flame.">
</picture>

<sub>A real run: [flame.hell](examples/flame.hell) trains a network of 697 numbers to draw a fire. It takes a minute on one CPU core.</sub>

**[Download for Windows or macOS](https://hellplusplus.vercel.app/#downloads)** · [Language docs](https://hellplusplus.vercel.app/docs) · [Walkthrough](docs/v0.3-walkthrough.md)

## Your first network

XOR: the answer is 1 when exactly one of the two inputs is 1.

```
tensor x: f32[4, 2] = [[0, 0], [0, 1], [1, 0], [1, 1]]
tensor target: f32[4, 1] = [[0], [1], [1], [0]]

parameter w1: f32[2, 4] = xavier
parameter b1: f32[1, 4] = zeros
parameter w2: f32[4, 1] = xavier
parameter b2: f32[1, 1] = zeros

let hidden = tanh(x @ w1 + b1)
let prediction = hidden @ w2 + b2
let loss = mse(prediction, target)

train loss epochs 2000 lr 0.1
print prediction
```

`@` multiplies matrices, a `parameter` is a matrix that may change, and `train` changes them until the loss is small:

```console
$ hellc run examples/xor_mlp.hell
Initial loss: 1.000128
Epoch 200/2000  loss: 0.004852
Epoch 400/2000  loss: 0.000001
...
prediction [4, 1]
  [0.000001]
  [0.999999]
  [0.999999]
  [0.000002]
```

## Wrong shapes never run

```console
$ hellc examples/bad_matmul.hell
error: cannot multiply tensor<f32>[2, 3] by tensor<f32>[5, 1]: inner dimensions 3 and 5 differ at line 4, column 11
```

## From text to gradients

The compiler reads the program, gives every expression a type, and lowers it to a short list of instructions. This is the whole XOR network:

```console
$ hellc --ir examples/xor_mlp.hell
  %0 = matmul @x, @w1 : tensor<f32>[4, 4]
  %1 = add %0, @b1 : tensor<f32>[4, 4]
  %2 = tanh %1 : tensor<f32>[4, 4]
  %3 = matmul %2, @w2 : tensor<f32>[4, 1]
  %4 = add %3, @b2 : tensor<f32>[4, 1]
  %5 = mse %4, @target : tensor<f32>[1, 1]
```

The runtime follows the list down to get the values, then back up to get the gradients. The [walkthrough](docs/v0.3-walkthrough.md) explains every step and every C++ file.

## Build it

You need CMake 3.20 and a C++17 compiler.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/hellc run examples/xor_mlp.hell
ctest --test-dir build
```

With GCC and Ninja on Windows, add `-G Ninja` to the first line and run `.\build\hellc.exe`. [More on building](docs/building.md): OpenBLAS for big matrices, and Mac binaries made on any computer.

There is also a [VS Code extension](https://hellplusplus.vercel.app/#downloads) with colours and a play button.

## Limits

Matrices are two-dimensional and hold `f32`. The operations are `@`, `+`, `tanh`, `sum` and `mse`. Training is plain gradient descent on all the data at once, and trained weights can be printed but not saved.

[MIT licence](LICENSE)
