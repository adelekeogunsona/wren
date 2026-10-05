"""Board and move encoding shared by data preparation, training and the engine.

The board is always seen from the side to move: when Black is to move, the
position is mirrored so the mover's pieces sit on ranks 1 and 2.
"""

import math

import chess
import numpy as np

NO_EP = 64
NUM_MOVES = 64 * 64 + 8 * 3 * 3

# 0 empty, 1-6 mover's pawn..king, 7-12 opponent's pawn..king
PIECE_INDEX = {
    (chess.WHITE, t): t for t in range(1, 7)
} | {(chess.BLACK, t): t + 6 for t in range(1, 7)}

UNDERPROMO = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}
UNDERPROMO_PIECES = (chess.KNIGHT, chess.BISHOP, chess.ROOK)

# Lichess conversion from centipawns to expected score
CP_SCALE = 0.00368208


def oriented(board: chess.Board) -> chess.Board:
    return board if board.turn == chess.WHITE else board.mirror()


def encode_board(board: chess.Board) -> tuple[np.ndarray, int, int]:
    """Return (64 piece ids, castling bits, en passant square or NO_EP)."""
    b = oriented(board)
    pieces = np.zeros(64, dtype=np.uint8)
    for sq, piece in b.piece_map().items():
        pieces[sq] = PIECE_INDEX[(piece.color, piece.piece_type)]
    castling = (
        int(b.has_kingside_castling_rights(chess.WHITE))
        | int(b.has_queenside_castling_rights(chess.WHITE)) << 1
        | int(b.has_kingside_castling_rights(chess.BLACK)) << 2
        | int(b.has_queenside_castling_rights(chess.BLACK)) << 3
    )
    ep = b.ep_square if b.has_legal_en_passant() else None
    return pieces, castling, NO_EP if ep is None else ep


def move_index(move: chess.Move, turn: chess.Color) -> int:
    """Index of a move in the policy output, in the mover's orientation."""
    f, t = move.from_square, move.to_square
    if turn == chess.BLACK:
        f, t = chess.square_mirror(f), chess.square_mirror(t)
    if move.promotion in UNDERPROMO:
        ff, tf = chess.square_file(f), chess.square_file(t)
        return 4096 + (ff * 3 + (tf - ff + 1)) * 3 + UNDERPROMO[move.promotion]
    return f * 64 + t


def expected_score(cp: float | None, mate: int | None) -> float:
    """Expected score for White from a Lichess cp or mate value."""
    if mate is not None:
        return 1.0 if mate > 0 else 0.0
    return 1.0 / (1.0 + math.exp(-CP_SCALE * cp))
