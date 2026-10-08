# Wren

Wren is a small chess neural network with 4.4M parameters, 8.8 MB on disk. I trained it from scratch in 170 minutes on a single RTX 4090. With a tree search that looks a few thousand positions ahead on each move, similar to AlphaZero, it plays level with Stockfish 19 limited to 3190, the highest setting Stockfish's strength limit supports. Full strength Stockfish is still much stronger and beat Wren in all 10 games they played. You can also [play Wren in your browser](https://adelekeogunsona.github.io/wren) on your own machine.

![Wren checkmating Stockfish 19 limited to 3190](assets/game.gif)

*Wren, playing White, checkmates Stockfish 19 limited to `UCI_Elo` 3190.*

## Results

All matches were played against Stockfish 19 using 1 thread at 120 s + 1 s per move, the time control Stockfish uses to calibrate its `UCI_Elo` levels. Turning on `UCI_LimitStrength` makes Stockfish weaken its play down to the chosen rating. Both sides played each opening, and error bars are 95%.

| Wren setup | Stockfish | Games | W-L-D | Score | Elo difference |
| --- | --- | --- | --- | --- | --- |
| Search on a desktop GPU, about 10,000 positions a second | 3190 | 200 | 33-28-139 | 51.3% | +9 ± 25 |
| Search on a desktop GPU, about 10,000 positions a second | 3000 | 60 | 25-6-29 | 65.8% | +114 ± 58 |
| Search, 20,000 positions a move (3 s in the browser on a laptop GPU) | 3190 | 100 | 12-21-67 | 45.5% | -31 ± 32 |
| Search, 2,600 positions a move (3 s in the browser on a laptop CPU) | 2800 | 100 | 39-17-44 | 61.0% | +78 ± 49 |
| Network alone, one position a move | 2000 | 60 | 21-27-12 | 45.0% | -35 ± 58 |
| Search on a laptop GPU, about 10,000 positions a second | Full strength | 10 | 0-10-0 | 0% | Too large to measure in 10 games |

I also tested Wren on DeepMind's 10,000 Lichess puzzles. To pass a puzzle, Wren has to find every move in the solution, though any checkmate also counts.

| Wren setup | All 10,000 puzzles | 9,700 puzzles unseen in training |
| --- | --- | --- |
| Network alone | 76.3% | 76.7% |
| Search, 400 positions a move | 95.9% | 96.1% |

300 of the puzzles contain a position from Wren's training data, so the last column leaves them out.

DeepMind's searchless transformer solves 85.5% of these puzzles using twice as many parameters and a much bigger training run on billions of positions with TPUs. Wren's network alone reaches 76.7% after 170 minutes on a single GPU, and adding a search of 400 positions per move brings it to 96.1%. Here is how the unseen puzzles break down by rating.

| Puzzle rating | 400-799 | 800-1199 | 1200-1599 | 1600-1999 | 2000-2399 | 2400-2799 |
| --- | --- | --- | --- | --- | --- | --- |
| Network alone | 98.9% | 94.8% | 86.0% | 66.6% | 39.6% | 18.7% |
| Search, 400 positions a move | 99.9% | 99.6% | 99.1% | 96.8% | 89.4% | 65.6% |

Stockfish's `UCI_Elo` is tied to an engine rating list rather than human players, so these results only place Wren on Stockfish's scale. Every game is in [`match/results`](match/results).

## How it works

**Network.** A small 8 layer transformer with width 256 that reads the 64 squares from the side to move's point of view. One head scores each legal move from its starting and ending squares, and the other predicts how likely the side to move is to win.

**Training.** 126.6M positions from the [Lichess evaluation database](https://database.lichess.org/#evals), each already scored by Stockfish. The move target is spread across Stockfish's top lines. Training ran for 170 minutes on a single RTX 4090.

**Search.** During a game, Wren runs a Monte Carlo tree search like Leela Chess Zero. The network suggests which moves to check first and judges the positions the search reaches.

**Browser.** In the browser, the network runs as hand written WebGPU shaders, or falls back to CPU workers with ONNX Runtime Web when WebGPU is missing. It checks about 8,000 positions a second on a laptop GPU, and about 1,000 a second on an iPhone or Mac.

## Running it

Play Wren in your browser.

```bash
cd docs && python3 -m http.server 8000
```

Score the puzzles.

```bash
curl -L -o puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv
cd train && uv run python -m wren.puzzles ../puzzles.csv --model ../model/wren.pt
```

Train and export the model.

```bash
cd train && uv run python -m wren.prepare <lichess_db_eval.jsonl.zst> <shard dir>
cd train && uv run python -m wren.train <shard dir> <run dir> <minutes>
cd train && uv run python -m wren.export ../model/wren.pt <model.onnx> --fp16
cd train && uv run python -m wren.export_web ../model/wren.pt ../docs/weights.bin
```

To play a match with the Rust engine, unpack [Stockfish 19](https://github.com/official-stockfish/Stockfish/releases), [fastchess](https://github.com/Disservin/fastchess/releases) and the [`8moves_v3.pgn`](https://github.com/official-stockfish/books) book into `tools/` at the paths in `run_match.sh`, then build and run.

```bash
cd engine && cargo build --release
match/run_match.sh <UCI_Elo> <games> <tc> <concurrency> <model.onnx> [nodes]
```

| Path | What it holds |
| --- | --- |
| `train/` | Python package `wren` for encoding, data prep, model, training, exports and puzzle scoring |
| `model/` | The trained model |
| `engine/` | Rust UCI engine with the tree search |
| `match/` | Match script and every game |
| `docs/` | The browser page, plain HTML and JavaScript with no build step |
