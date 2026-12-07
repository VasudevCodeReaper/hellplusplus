"use strict";

const syntax = /#[^\n]*|\b(?:tensor|parameter|let|train|print|epochs|lr)\b|\bf32\b|\b(?:zeros|xavier)\b|\b(?:tanh|mse|sum)(?=\s*\()|(?<![A-Za-z_0-9])-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?(?![A-Za-z_0-9])|[@+=]/g;

function syntax_class(token) {
    if (token.startsWith("#")) return "comment";
    if (token === "f32") return "type";
    if (["zeros", "xavier", "tanh", "sum", "mse"].includes(token)) return "builtin";
    if (/^-?\d/.test(token)) return "number";
    if (/^[@+=]$/.test(token)) return "operator";
    return "keyword";
}

for (const code of document.querySelectorAll('code[data-language="hell"]')) {
    const source = code.textContent;
    const fragment = document.createDocumentFragment();
    let offset = 0;
    for (const match of source.matchAll(syntax)) {
        fragment.append(source.slice(offset, match.index));
        const span = document.createElement("span");
        span.className = "syntax-" + syntax_class(match[0]);
        span.textContent = match[0];
        fragment.append(span);
        offset = match.index + match[0].length;
    }
    fragment.append(source.slice(offset));
    code.replaceChildren(fragment);
}

if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    for (const button of document.querySelectorAll("[data-copy]")) {
        const source = document.getElementById(button.dataset.copy);
        if (!source) continue;
        button.hidden = false;
        button.addEventListener("click", async () => {
            try {
                await navigator.clipboard.writeText(source.textContent);
                button.textContent = "Copied";
                document.getElementById("copy-status").textContent = "Copied to clipboard.";
            } catch {
                button.textContent = "Copy unavailable";
                document.getElementById("copy-status").textContent = "Select the text to copy it manually.";
            }
            window.setTimeout(() => { button.textContent = "Copy"; }, 1800);
        });
    }
}
