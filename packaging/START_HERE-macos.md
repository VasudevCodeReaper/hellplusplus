# HELL++ 0.3.0 for macOS

Choose the Apple silicon archive if **About This Mac** lists an Apple chip. Choose the Intel archive if it lists an Intel processor. These builds target macOS 11 or newer.

Extract the archive and open Terminal in the extracted folder. Run the included examples.

```sh
./hellc run examples/matmul_cpu.hell
./hellc run examples/xor_mlp.hell
```

The first program prints `17` and `39`. The second trains a small neural network on the four XOR rows. To inspect the instructions and tensor shapes, run:

```sh
./hellc --ir examples/xor_mlp.hell
```

The archives preserve the executable bit when extracted with macOS Archive Utility or `tar -xzf`. The binaries were cross-compiled and inspected on Windows. They have no Apple Developer ID signature or notarization, so your Mac may show a security prompt.

For the VS Code play button, install the same HELL++ VSIX from the [downloads page](https://hellplusplus.vercel.app/#downloads). Run **HELL++: Select Compiler** from the Command Palette and choose the extracted `hellc`. Open a `.hell` file in a trusted folder and press the play button.

The project's MIT license is in `LICENSE.txt`. The cross-compiler's runtime notices are in `licenses/`.
