const { spawn } = require("node:child_process");
const { constants, promises: fs } = require("node:fs");
const path = require("node:path");
const vscode = require("vscode");

async function select_compiler() {
    const files = await vscode.window.showOpenDialog({
        title: "Select the HELL++ compiler",
        openLabel: "Use Compiler",
        canSelectFiles: true,
        canSelectMany: false,
        ...(process.platform === "win32" ? { filters: { Executables: ["exe"] } } : {})
    });

    if (files?.length) {
        await vscode.workspace.getConfiguration("hellplusplus").update(
            "compilerPath",
            files[0].fsPath,
            vscode.ConfigurationTarget.Global
        );
    }
}

async function find_compiler(setting) {
    if (path.isAbsolute(setting)) {
        return setting;
    }

    if (setting !== "hellc") {
        throw new Error("Use hellc on PATH or select the absolute path to the compiler.");
    }

    const filename = process.platform === "win32" ? "hellc.exe" : "hellc";
    for (const entry of (process.env.PATH ?? "").split(path.delimiter)) {
        const directory = entry.trim().replace(/^"(.*)"$/, "$1");
        if (!path.isAbsolute(directory)) {
            continue;
        }

        const candidate = path.join(directory, filename);
        try {
            if ((await fs.stat(candidate)).isFile()) {
                await fs.access(candidate, constants.X_OK);
                return candidate;
            }
        } catch {
            // Try the next PATH entry when this one has no runnable compiler.
        }
    }

    throw new Error("Could not find hellc on PATH.");
}

function run_in_terminal(compiler, file) {
    return new Promise((resolve, reject) => {
        const output = new vscode.EventEmitter();
        const write = text => output.fire(text.replace(/\r?\n/g, "\r\n"));
        let child;
        let closed = false;

        const terminal = vscode.window.createTerminal({
            name: "HELL++: " + path.basename(file),
            pty: {
                onDidWrite: output.event,
                open() {
                    write("hellc run " + JSON.stringify(path.basename(file)) + "\n\n");
                    // Pass the filename as one argument, with no shell interpolation.
                    try {
                        child = spawn(compiler, ["run", file], {
                            cwd: path.dirname(file),
                            windowsHide: true,
                            stdio: ["ignore", "pipe", "pipe"]
                        });
                    } catch (error) {
                        write(error.message + "\n");
                        reject(error);
                        return;
                    }

                    child.stdout.setEncoding("utf8").on("data", write);
                    child.stderr.setEncoding("utf8").on("data", write);
                    child.once("error", error => {
                        write(error.message + "\n");
                        reject(error);
                    });
                    child.once("close", (code, signal) => {
                        if (!closed) {
                            write(code === null
                                ? "\n[HELL++ stopped" + (signal ? ": " + signal : "") + "]\n"
                                : "\n[HELL++ exited with code " + code + "]\n");
                        }
                        resolve(code);
                    });
                },
                handleInput(text) {
                    if (text.includes("\x03")) {
                        child?.kill();
                    }
                },
                close() {
                    closed = true;
                    child?.kill();
                    output.dispose();
                    resolve(null);
                }
            }
        });
        terminal.show();
    });
}

async function run_file(uri) {
    if (!vscode.workspace.isTrusted) {
        await vscode.window.showWarningMessage("HELL++ can run files in trusted workspaces.");
        return;
    }

    const editor = vscode.window.activeTextEditor;
    const file_uri = uri instanceof vscode.Uri ? uri : editor?.document.uri;
    if (!file_uri || file_uri.scheme !== "file") {
        await vscode.window.showInformationMessage("Save and open a .hell file first.");
        return;
    }

    const document = await vscode.workspace.openTextDocument(file_uri);
    if (document.languageId !== "hellplusplus") {
        return;
    }

    if (document.isDirty && !(await document.save())) {
        await vscode.window.showErrorMessage("Save the .hell file before running it.");
        return;
    }

    try {
        const setting = vscode.workspace.getConfiguration("hellplusplus").get("compilerPath", "hellc");
        const compiler = await find_compiler(setting.trim());
        return await run_in_terminal(compiler, document.uri.fsPath);
    } catch (error) {
        const choice = await vscode.window.showErrorMessage(
            "HELL++ could not start the compiler. " + error.message,
            "Select Compiler"
        );
        if (choice) {
            await select_compiler();
        }
    }
}

function activate(context) {
    context.subscriptions.push(
        vscode.commands.registerCommand("hellplusplus.runFile", run_file),
        vscode.commands.registerCommand("hellplusplus.selectCompiler", select_compiler)
    );
}

module.exports = { activate };
