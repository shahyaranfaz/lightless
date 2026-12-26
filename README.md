# lightless

An NNUE trainer built for Radeon GPUs, without Torch or Lightning.

It trains `KB16x512-L` nets for the SHAYVERI chess engine. So far there is a CPU
reference of the whole training step: net files, integer evaluation, loss, gradients,
optimiser and learning rate. The GPU kernels come next and will be tested against it.
[docs/DESIGN.md](docs/DESIGN.md) has the design and the plan.

## Build

Needs GNU Make and a C++23 compiler: `g++` 14 or newer, or `clang++` 18 or newer. On
Windows, run it from WSL, or from Git Bash, where Make may be called `mingw32-make`.

If your default `g++` is older, as on Ubuntu 24.04, name another one with
`make CXX=g++-14`, or put `CXX := g++-14` in a file called `local.mk`.

```sh
make
build/lightless eval SHAYVERI3_0_7.nnue tests/data/positions.fen
```

## Test

```sh
make -j test                        # everything that needs only this repo
make -j test ENGINE=../SHAYVERI     # also compare with the real engine code
```

## Source

|        File        |                    What it does                     |
|--------------------|-----------------------------------------------------|
| `src/net`          | Reads and writes `.nnue` files                      |
| `src/position`     | Reads FENs, and turns pieces into feature indices   |
| `src/integer_eval` | Evaluates in integers, exactly like the engine      |
| `src/params`       | The trainable weights, and rounding them into a net |
| `src/loss.h`       | The loss of one position                            |
| `src/reference`    | Forward and backward pass over a batch              |
| `src/optimiser`    | RangerLite, gradient clipping and the learning rate |
