# HELL++ Language for VS Code

Open any `.hell` file to get HELL++ syntax highlighting and bracket matching. The extension contributes the HELL++ file icon, which appears with icon themes that support language icons.

Install the extension from VS Code's command palette using **Extensions: Install from VSIX**, then select `hellplusplus-0.3.0.vsix`. If the editor still shows Plain Text, reopen the file or select **HELL++** in the language picker.

With `hellc` installed, click the play button in the editor toolbar or run **HELL++: Run File** from the command palette. It saves the open `.hell` file and executes `hellc run` in VS Code's terminal. Running is available in a trusted workspace.

If you downloaded the portable compiler ZIP, extract it and use **HELL++: Select Compiler** to point to `hellc.exe`. If `hellc` is on your `PATH`, the extension can find it automatically.

The same program also runs from PowerShell.

```powershell
hellc run .\model.hell
```
