"""Score DeepMind's 10,000 Lichess puzzles with the network alone or with the engine's search.

Usage:
  python -m wren.puzzles <puzzles.csv> --model <model.pt>
  python -m wren.puzzles <puzzles.csv> --engine <wren engine> --onnx <model.onnx> --nodes N
Add --exclude <file> to leave out the puzzle IDs listed in it, one per line.

The scoring follows DeepMind's protocol. The first move of each line is the opponent's, the solver
plays every second move and must match the whole line, except that any checkmating move also counts.
"""

import argparse
import csv
from collections.abc import Callable

import chess
import chess.engine
import torch

from wren.encode import encode_board, move_index
from wren.model import load

BANDS = [(0, 800), (800, 1200), (1200, 1600), (1600, 2000), (2000, 2400), (2400, 2800), (2800, 3600)]

Player = Callable[[chess.Board], chess.Move]


def network_player(path: str) -> Player:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(path, device)

    @torch.inference_mode()
    def play(board: chess.Board) -> chess.Move:
        pieces, castling, ep = encode_board(board)
        meta = torch.tensor([[castling, ep]], device=device)
        policy, _ = model(torch.from_numpy(pieces)[None].to(device), meta)
        moves = list(board.legal_moves)
        scores = policy[0, [move_index(m, board.turn) for m in moves]]
        return moves[int(scores.argmax())]

    return play


def engine_player(engine: chess.engine.SimpleEngine, nodes: int) -> Player:
    def play(board: chess.Board) -> chess.Move:
        return engine.play(board, chess.engine.Limit(nodes=nodes)).move

    return play


def solved(fen: str, line: list[str], play: Player) -> bool:
    board = chess.Board(fen)
    for i, uci in enumerate(line):
        if i % 2 == 1:
            move = play(board)
            if move.uci() != uci:
                board.push(move)
                return board.is_checkmate()
        board.push_uci(uci)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("puzzles")
    parser.add_argument("--model")
    parser.add_argument("--engine")
    parser.add_argument("--onnx")
    parser.add_argument("--nodes", type=int, default=400)
    parser.add_argument("--exclude")
    opts = parser.parse_args()

    with open(opts.puzzles) as f:
        puzzles = list(csv.DictReader(f))
    if opts.exclude:
        with open(opts.exclude) as f:
            excluded = set(f.read().split())
        puzzles = [p for p in puzzles if p["PuzzleId"] not in excluded]
    engine = None
    if opts.engine:
        engine = chess.engine.SimpleEngine.popen_uci([opts.engine, "--model", opts.onnx])
        play = engine_player(engine, opts.nodes)
    else:
        play = network_player(opts.model)

    results = []
    for n, p in enumerate(puzzles, 1):
        results.append((int(p["Rating"]), solved(p["FEN"], p["Moves"].split(), play)))
        if n % 1000 == 0 and n < len(puzzles):
            print(f"{n} puzzles, {sum(ok for _, ok in results) / n:.1%} solved", flush=True)
    if engine:
        engine.quit()

    total = sum(ok for _, ok in results)
    print(f"solved {total} of {len(results)}: {total / len(results):.1%}")
    for low, high in BANDS:
        band = [ok for rating, ok in results if low <= rating < high]
        if band:
            print(f"{low}-{high - 1}: {sum(band) / len(band):.1%} of {len(band)}")


if __name__ == "__main__":
    main()
