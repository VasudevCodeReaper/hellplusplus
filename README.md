# HELL++

A statically typed tensor language and compiler.

## v0.1

HELL++ v0.1 supports:

- Lexing HELL++ source into tokens
- Parsing tensor declarations and `let` statements
- AST construction
- Compile-time tensor-shape checking for matrix multiplication
- Typed intermediate representation generation

## Example

```hell
tensor x: f32[2, 3]
tensor w: f32[3, 1]

let y = x @ w