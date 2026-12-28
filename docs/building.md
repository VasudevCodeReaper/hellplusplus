# Building HELL++

The [readme](../README.md#build-it) has the short version. This page has the rest.

## Windows

With GCC, Ninja, and CMake 3.20 or newer, in PowerShell:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
.\build\hellc.exe run .\examples\xor_mlp.hell
ctest --test-dir build -C Release --output-on-failure
```

To use `hellc` from any folder, follow the [Windows setup in the walkthrough](v0.3-walkthrough.md#run-from-any-folder-on-windows).

## macOS binaries from any computer

The archives on the [downloads page](https://hellplusplus.vercel.app/#downloads) target macOS 11 or newer. They are cross-built with Zig 0.15.2, which supplies libc++ for the build. In zsh or Bash, set `hell_target` to `aarch64-macos.11.0` for Apple silicon or `x86_64-macos.11.0` for Intel.

```sh
hell_target=aarch64-macos.11.0
zig c++ -target "$hell_target" -std=c++17 -O2 -DNDEBUG -ffp-contract=off \
  '-DHELL_VERSION="0.3.0"' \
  src/main.cpp src/lexer.cpp src/parser.cpp src/checker.cpp src/ir.cpp \
  src/tensor.cpp src/runtime.cpp -o hellc
```

## OpenBLAS

`-DHELL_USE_OPENBLAS=ON` hands matrix multiplication to OpenBLAS. On a Ryzen 7 7445HS that takes a 1024 × 1024 multiply from 163 ms to 19 ms. The [walkthrough](v0.3-walkthrough.md#6-matmul-performance-and-tests) has the setup, the other sizes, and the benchmark.

## VS Code

Install the VSIX with **Extensions: Install from VSIX**, open a `.hell` file in a trusted folder, and press the play button in the upper-right corner. The extension saves the file and runs `hellc run` in the terminal. If `hellc` isn't on your `PATH`, choose it once with **HELL++: Select Compiler**.

## Website

The static site and its Vercel configuration are in `website/`.

## What each version added

| Version | Feature |
| --- | --- |
| v0.1 | Tokenizer, parser, AST, shape checking for `@`, and typed IR |
| v0.2 | Real `f32` matrix values, CPU execution, and `print` |
| v0.3 | Trainable parameters, one-row bias addition, `tanh`, scalar losses, reverse-mode autodiff, and gradient descent |
