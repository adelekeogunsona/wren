"""Turn Lichess evaluation lines into training shards.

Usage: python -m wren.prepare <input.jsonl.zst> <output dir> [max positions]
"""

import io
import os
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np
import zstandard

from wren.encode import encode_board, expected_score, move_index

TOP_K = 8
POLICY_TEMPERATURE = 0.03
SHARD_SIZE = 1_000_000
CHUNK_LINES = 20_000


def best_eval(evals: list[dict]) -> dict:
    return max(evals, key=lambda e: (e.get("depth", 0), e.get("knodes", 0)))


def encode_line(line: str):
    record = json.loads(line)
    board = chess.Board(record["fen"])
    if board.is_game_over() or not board.is_valid():
        return None
    scored: dict[int, float] = {}
    for pv in best_eval(record["evals"])["pvs"]:
        first = pv.get("line", "").split(" ", 1)[0]
        try:
            move = board.parse_uci(first)
        except ValueError:
            continue
        white_score = expected_score(pv.get("cp"), pv.get("mate"))
        score = white_score if board.turn == chess.WHITE else 1.0 - white_score
        idx = move_index(move, board.turn)
        scored[idx] = max(score, scored.get(idx, 0.0))
    if not scored:
        return None
    ranked = sorted(scored.items(), key=lambda kv: -kv[1])[:TOP_K]
    best = ranked[0][1]
    weights = [math.exp((s - best) / POLICY_TEMPERATURE) for _, s in ranked]
    total = sum(weights)
    pieces, castling, ep = encode_board(board)
    return pieces, castling, ep, best, [i for i, _ in ranked], [w / total for w in weights]


def encode_chunk(lines: list[str]):
    rows = [r for r in map(encode_line, lines) if r is not None]
    n = len(rows)
    pieces = np.zeros((n, 64), np.uint8)
    meta = np.zeros((n, 2), np.uint8)
    value = np.zeros(n, np.float16)
    pol_idx = np.full((n, TOP_K), -1, np.int16)
    pol_p = np.zeros((n, TOP_K), np.float16)
    for i, (pc, castling, ep, v, idxs, probs) in enumerate(rows):
        pieces[i] = pc
        meta[i] = (castling, ep)
        value[i] = v
        pol_idx[i, : len(idxs)] = idxs
        pol_p[i, : len(probs)] = probs
    return pieces, meta, value, pol_idx, pol_p


def read_chunks(path: Path, max_positions: int):
    seen = 0
    chunk: list[str] = []
    with open(path, "rb") as fh:
        reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
        try:
            for line in reader:
                if not line.endswith("\n"):
                    break
                chunk.append(line)
                seen += 1
                if len(chunk) == CHUNK_LINES:
                    yield chunk
                    chunk = []
                if seen >= max_positions:
                    break
        except zstandard.ZstdError:
            pass
    if chunk:
        yield chunk


def write_shard(out: Path, index: int, parts: list[tuple]) -> int:
    arrays = [np.concatenate([p[k] for p in parts]) for k in range(5)]
    np.savez(out / f"shard_{index:04d}.npz", pieces=arrays[0], meta=arrays[1],
             value=arrays[2], pol_idx=arrays[3], pol_p=arrays[4])
    return len(arrays[0])


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    max_positions = int(sys.argv[3]) if len(sys.argv) > 3 else 10**12
    out.mkdir(parents=True, exist_ok=True)
    pending: list[tuple] = []
    pending_rows = shard = total = 0
    with Pool(max(1, (os.cpu_count() or 4) - 2)) as pool:
        for part in pool.imap(encode_chunk, read_chunks(src, max_positions), chunksize=1):
            pending.append(part)
            pending_rows += len(part[0])
            if pending_rows >= SHARD_SIZE:
                total += write_shard(out, shard, pending)
                print(f"shard {shard} written, {total} positions", flush=True)
                shard += 1
                pending, pending_rows = [], 0
    if pending:
        total += write_shard(out, shard, pending)
    print(f"done, {total} positions in {shard + 1} shards", flush=True)


if __name__ == "__main__":
    main()
