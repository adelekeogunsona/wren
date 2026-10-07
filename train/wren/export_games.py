"""Collect the engine's wins against Stockfish from match PGNs into one JSON file for the page's replays.

Usage: python -m wren.export_games <match/results> <games.json>
Each match folder is named sf<UCI_Elo>-<setup> and holds games.pgn.
"""

import json
import re
import sys
from pathlib import Path

import chess.pgn

ENGINE = "Wren"
SCORE = re.compile(r"^([+-]?\d+\.\d+|[+-]?M\d+)/")

# Which matches each Stockfish level replays, with the setup described for the page.
MATCHES = {
    "sf3190-rtx4090": "Desktop GPU, about 10,000 positions a second",
    "sf3190-rtx4060": "Laptop GPU, about 10,000 positions a second",
    "sf3190-20000-nodes": "20,000 positions a move, what a laptop GPU reaches in the browser in 3 s",
    "sf3000-rtx4090": "Desktop GPU, about 10,000 positions a second",
    "sf2800-2600-nodes": "2,600 positions a move, what a laptop CPU reaches in the browser in 3 s",
    "sf2800-1600-nodes": "1,600 positions a move",
    "sf2200-network-alone": "Network alone, one position a move",
    "sf2000-network-alone": "Network alone, one position a move",
}


def white_score(comment: str, white_moved: bool) -> float | None:
    """The comment's evaluation, which is for the side that moved, in pawns for White. Mates count as 100 pawns."""
    match = SCORE.match(comment.strip())
    if match is None:
        return None
    text = match.group(1)
    sign = -1 if text.startswith("-") else 1
    pawns = sign * 100.0 if "M" in text else float(text)
    return pawns if white_moved else -pawns


def ending(game: chess.pgn.Game, board: chess.Board) -> str:
    if board.is_checkmate():
        return "Checkmate"
    return "Stockfish resigned"


def read_match(path: Path) -> dict:
    wins, losses, draws, games = 0, 0, 0, []
    with open(path / "games.pgn") as f:
        while (game := chess.pgn.read_game(f)) is not None:
            engine_white = game.headers["White"] == ENGINE
            result = game.headers["Result"]
            if result == "1/2-1/2":
                draws += 1
                continue
            if (result == "1-0") != engine_white:
                losses += 1
                continue
            wins += 1
            board = game.board()
            moves, evals = [], []
            for node in game.mainline():
                white_to_move = board.turn == chess.WHITE
                moves.append(board.san(node.move))
                board.push(node.move)
                evals.append(white_score(" ".join(node.comments), white_to_move))
            games.append({"engineWhite": engine_white, "opening": game.headers.get("Opening", ""), "moves": moves, "evals": evals, "ending": ending(game, board)})
    return {"record": {"wins": wins, "losses": losses, "draws": draws}, "games": games}


def main() -> None:
    root, out = Path(sys.argv[1]), sys.argv[2]
    matches = []
    for name, setup in MATCHES.items():
        level = int(name.split("-")[0][2:])
        matches.append({"id": name, "level": level, "setup": setup, **read_match(root / name)})
    with open(out, "w") as f:
        json.dump({"matches": matches}, f, separators=(",", ":"))
    for m in matches:
        print(m["id"], m["record"], len(m["games"]))


if __name__ == "__main__":
    main()
