# HELL++ 0.3.0 for Windows x64

Extract the ZIP. Open PowerShell in the extracted folder and run the included examples.

```powershell
.\hellc.exe run .\examples\matmul_cpu.hell
.\hellc.exe run .\examples\xor_mlp.hell
```

The matrix example prints `17` and `39`. The XOR program trains a small neural network on four rows. Its final predictions are close to `0, 1, 1, 0`.

Edit the `.hell` files with any text editor and run the same commands to try your changes. To inspect the shape-checked intermediate representation, run:

```powershell
.\hellc.exe --ir .\examples\xor_mlp.hell
```

To use the VS Code play button, install the HELL++ VSIX from the download site using **Extensions: Install from VSIX**. In the Command Palette, run **HELL++: Select Compiler** and choose the extracted `hellc.exe`. Open a `.hell` file from a trusted folder and click the play button at the top right.

HELL++ uses the MIT license in `LICENSE.txt`. This portable binary was built with MinGW-w64 GCC 15.2.0. Third-party runtime notices are in `licenses/`.
