//! Board and move encoding. The board is seen from the side to move: when Black
//! is to move, ranks are flipped and colors swapped, so square `s` becomes `s ^ 56`.

use shakmaty::uci::UciMove;
use shakmaty::{CastlingSide, Chess, Color, EnPassantMode, Move, Position, Role};

pub const NO_EP: i64 = 64;
pub const NUM_MOVES: usize = 64 * 64 + 8 * 3 * 3;

pub struct Encoded {
    pub pieces: [i64; 64],
    pub castling: i64,
    pub ep: i64,
}

fn orient(square: usize, turn: Color) -> usize {
    if turn == Color::White { square } else { square ^ 56 }
}

pub fn encode_board(pos: &Chess) -> Encoded {
    let turn = pos.turn();
    let mut pieces = [0i64; 64];
    for (square, piece) in pos.board().iter() {
        let own = if piece.color == turn { 0 } else { 6 };
        pieces[orient(square as usize, turn)] = own + piece.role as i64;
    }
    let castles = pos.castles();
    let rights = |color: Color, side: CastlingSide| i64::from(castles.has(color, side));
    let castling = rights(turn, CastlingSide::KingSide)
        | rights(turn, CastlingSide::QueenSide) << 1
        | rights(!turn, CastlingSide::KingSide) << 2
        | rights(!turn, CastlingSide::QueenSide) << 3;
    let ep = pos
        .ep_square(EnPassantMode::Legal)
        .map_or(NO_EP, |square| orient(square as usize, turn) as i64);
    Encoded { pieces, castling, ep }
}

/// Index of a move in the policy output, in the mover's orientation.
pub fn move_index(mv: &Move, turn: Color) -> usize {
    let UciMove::Normal { from, to, promotion } = UciMove::from_standard(*mv) else {
        unreachable!("standard chess has no drops or null moves");
    };
    let (from, to) = (orient(from as usize, turn), orient(to as usize, turn));
    let underpromotion = match promotion {
        Some(Role::Knight) => Some(0),
        Some(Role::Bishop) => Some(1),
        Some(Role::Rook) => Some(2),
        _ => None,
    };
    match underpromotion {
        Some(piece) => {
            let (from_file, to_file) = (from % 8, to % 8);
            4096 + (from_file * 3 + (to_file + 1 - from_file)) * 3 + piece
        }
        None => from * 64 + to,
    }
}

pub fn uci_string(mv: &Move) -> String {
    UciMove::from_standard(*mv).to_string()
}
