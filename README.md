# HELL++ v0.3

HELL++ is a small, statically typed language for differentiable tensor programs. It checks matrix shapes before execution, lowers expressions to typed IR, and runs forward and backward passes on the CPU. The default build uses C++17 and CMake with no ML framework dependency.

## Website and downloads

The static site and its Vercel configuration live in `website/`.

[Project website](https://hellplusplus.vercel.app/) · [Language reference](https://hellplusplus.vercel.app/docs) · [Downloads](https://hellplusplus.vercel.app/#downloads)

## Train the XOR MLP

From the project folder in PowerShell, with GCC, Ninja, and CMake 3.20 or newer, run the following.

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
.\build\hellc.exe run .\examples\xor_mlp.hell
```

The example trains a 2 → 4 → 1 network on the four XOR rows. The verified run started at a loss of 1.000128 and finished below 0.000001. The predictions round to 0, 1, 1, 0 in the same row order as the targets.

```powershell
# See the typed instructions and shapes.
.\build\hellc.exe --ir .\examples\xor_mlp.hell

# Run one matrix multiply. Expect 17 and 39.
.\build\hellc.exe run .\examples\matmul_cpu.hell

# Run the compiler, runtime, and gradient tests.
ctest --test-dir build -C Release --output-on-failure
```

On Linux and macOS, use `./build/hellc` and forward slashes for the example paths.

## Run on macOS

Choose Apple silicon or Intel on the [downloads page](https://hellplusplus.vercel.app/#downloads). Both archives target macOS 11 or newer. Extract the archive, open Terminal in the extracted folder, and run:

```sh
./hellc run examples/xor_mlp.hell
```

The archives are cross-built with Zig 0.15.2, which supplies libc++ for the build. From this repository, the same toolchain can build either binary. In zsh or Bash, set `hell_target` to `aarch64-macos.11.0` for Apple silicon or `x86_64-macos.11.0` for Intel.

```sh
hell_target=aarch64-macos.11.0
zig c++ -target "$hell_target" -std=c++17 -O2 -DNDEBUG -ffp-contract=off \
  '-DHELL_VERSION="0.3.0"' \
  src/main.cpp src/lexer.cpp src/parser.cpp src/checker.cpp src/ir.cpp \
  src/tensor.cpp src/runtime.cpp -o hellc
./hellc run examples/xor_mlp.hell
```

## Run a .hell file from any folder

Once `hellc` is on your Windows user `PATH`, open a new PowerShell window in the folder containing your program. You can run it without a CMake project.

```powershell
hellc run .\model.hell
hellc --ir .\model.hell
```

`run` reads, checks, and executes the file. `--ir` stops after showing the typed instructions. See the [Windows setup in the walkthrough](docs/v0.3-walkthrough.md#run-from-any-folder-on-windows) to install `hellc` on another computer or refresh it after changing the compiler.

## Run in VS Code

Install the HELL++ VSIX with **Extensions: Install from VSIX**. Open a `.hell` file in a trusted folder and use the play button in the upper-right corner of the editor. **HELL++: Run File** is also available in the Command Palette. The extension saves the file and runs `hellc run` in the integrated terminal.

Use **HELL++: Select Compiler** to choose `hellc.exe` on Windows or `hellc` on macOS after extracting the portable archive. If `hellc` is on your `PATH`, you can run without selecting it.

## What each version added

| Version | Feature |
| --- | --- |
| v0.1 | Tokenizer, parser, AST, shape checking for `@`, and typed IR |
| v0.2 | Real `f32` matrix values, CPU execution, and `print` |
| v0.3 | Trainable parameters, one-row bias addition, `tanh`, scalar losses, reverse-mode autodiff, and gradient descent |

[Read the v0.3 walkthrough](docs/v0.3-walkthrough.md) for the full language reference, the XOR code explained line by line, the C++ file map, and the OpenBLAS build option.
