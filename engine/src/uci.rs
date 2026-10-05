//! UCI loop, time management and info output around the search.

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, Write};
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::time::{Duration, Instant};

use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::zobrist::Zobrist64;
use shakmaty::{CastlingMode, Chess, Color, EnPassantMode, Move, Position};

use crate::search::{Edge, Limits, Search, legal_priors, value_from_logit, value_to_cp};
use crate::encode::uci_string;

const NAME: &str = "Wren";
const MOVE_OVERHEAD: f64 = 0.05;
const DEFAULT_MOVES_TO_GO: i64 = 30;
const DEFAULT_NODES: u64 = 800;
/// Bounds the tree memory of a search that runs until `stop`.
const INFINITE_NODES: u64 = 1_000_000;
const PV_LIMIT: usize = 12;

fn send(line: &str) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

pub fn parse_fen(fen: &str) -> Option<Chess> {
    let position = fen.parse::<Fen>().ok()?.into_position::<Chess>(CastlingMode::Standard);
    match position {
        Ok(pos) => Some(pos),
        Err(err) => err.ignore_invalid_castling_rights().ok(),
    }
}

fn zobrist(pos: &Chess) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

fn think_time(turn: Color, args: &HashMap<&str, i64>) -> Option<f64> {
    if let Some(&movetime) = args.get("movetime") {
        return Some(movetime as f64 / 1000.0 - MOVE_OVERHEAD);
    }
    let (time_key, inc_key) = if turn == Color::White { ("wtime", "winc") } else { ("btime", "binc") };
    let remaining = *args.get(time_key)? as f64 / 1000.0;
    let inc = args.get(inc_key).copied().unwrap_or(0) as f64 / 1000.0;
    let moves_to_go = args.get("movestogo").copied().unwrap_or(DEFAULT_MOVES_TO_GO).max(1);
    let budget = remaining / moves_to_go as f64 + 0.8 * inc;
    Some(0.02_f64.max(budget.min(remaining * 0.2) - MOVE_OVERHEAD))
}

fn mate_in_one(pos: &Chess) -> Option<Move> {
    pos.legal_moves().into_iter().find(|mv| {
        let mut next = pos.clone();
        next.play_unchecked(*mv);
        next.is_checkmate()
    })
}

/// Commands read from stdin by a dedicated thread, so `stop` is seen during a search.
struct Inbox {
    rx: Receiver<String>,
    /// Commands that arrived during a search, handled in order afterwards.
    pending: VecDeque<String>,
    stopped: bool,
}

impl Inbox {
    fn spawn() -> Inbox {
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            for line in std::io::stdin().lock().lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    return;
                }
            }
            let _ = tx.send("quit".to_string());
        });
        Inbox { rx, pending: VecDeque::new(), stopped: false }
    }

    fn next(&mut self) -> Option<String> {
        self.pending.pop_front().or_else(|| self.rx.recv().ok())
    }

    /// Handles commands that arrive during a search. Returns true when the search must end.
    /// A bounded search ends by itself, so `quit` waits in the queue until it is done.
    fn interrupted(&mut self, bounded: bool) -> bool {
        loop {
            match self.rx.try_recv() {
                Ok(line) => match line.trim() {
                    "stop" => {
                        self.stopped = true;
                        return true;
                    }
                    "isready" => send("readyok"),
                    "quit" => {
                        self.pending.push_back(line);
                        if !bounded {
                            self.stopped = true;
                            return true;
                        }
                    }
                    _ => self.pending.push_back(line),
                },
                Err(TryRecvError::Empty) => return false,
                Err(TryRecvError::Disconnected) => return !bounded,
            }
        }
    }

    fn wait_for_stop(&mut self) {
        loop {
            match self.rx.recv() {
                Ok(line) => match line.trim() {
                    "stop" => return,
                    "isready" => send("readyok"),
                    "quit" => {
                        self.pending.push_back(line);
                        return;
                    }
                    _ => self.pending.push_back(line),
                },
                Err(_) => {
                    self.pending.push_back("quit".to_string());
                    return;
                }
            }
        }
    }
}

pub struct Engine {
    search: Search,
    fixed_nodes: u64,
    inbox: Inbox,
    pos: Chess,
    /// Zobrist hashes of the game positions before `pos`.
    history: Vec<u64>,
    start_fen: String,
    moves: Vec<Move>,
}

impl Engine {
    pub fn new(search: Search, fixed_nodes: u64) -> Engine {
        let pos = Chess::default();
        Engine {
            search,
            fixed_nodes,
            inbox: Inbox::spawn(),
            start_fen: Fen::from_position(&pos, EnPassantMode::Always).to_string(),
            pos,
            history: Vec::new(),
            moves: Vec::new(),
        }
    }

    pub fn run(&mut self) -> ort::Result<()> {
        while let Some(line) = self.inbox.next() {
            let tokens: Vec<&str> = line.split_whitespace().collect();
            match tokens.first().copied() {
                Some("uci") => {
                    send(&format!("id name {NAME}"));
                    send("id author Adeleke");
                    send("uciok");
                }
                Some("isready") => send("readyok"),
                Some("ucinewgame") => {
                    self.search.reset();
                    self.set_start(Chess::default());
                }
                Some("position") => self.set_position(&tokens[1..]),
                Some("go") => self.go(&tokens[1..])?,
                Some("quit") => break,
                _ => {}
            }
        }
        Ok(())
    }

    fn set_start(&mut self, pos: Chess) {
        self.start_fen = Fen::from_position(&pos, EnPassantMode::Always).to_string();
        self.pos = pos;
        self.history.clear();
        self.moves.clear();
    }

    fn set_position(&mut self, tokens: &[&str]) {
        let end = tokens.iter().position(|t| *t == "moves").unwrap_or(tokens.len());
        let start = match tokens.first() {
            Some(&"startpos") => Some(Chess::default()),
            Some(&"fen") => parse_fen(&tokens[1..end].join(" ")),
            _ => None,
        };
        let Some(start) = start else {
            eprintln!("invalid position command: {}", tokens.join(" "));
            return;
        };
        let start_fen = Fen::from_position(&start, EnPassantMode::Always).to_string();
        let mut pos = start;
        let mut history = Vec::new();
        let mut moves = Vec::new();
        for text in tokens.iter().skip(end + 1) {
            let parsed = UciMove::from_ascii(text.as_bytes()).ok().and_then(|uci| uci.to_move(&pos).ok());
            let Some(mv) = parsed else {
                eprintln!("illegal move {text}");
                break;
            };
            history.push(zobrist(&pos));
            pos.play_unchecked(mv);
            moves.push(mv);
        }
        if start_fen == self.start_fen && moves.starts_with(&self.moves) {
            self.search.advance(&moves[self.moves.len()..]);
        } else {
            self.search.reset();
        }
        self.start_fen = start_fen;
        self.pos = pos;
        self.history = history;
        self.moves = moves;
    }

    fn go(&mut self, tokens: &[&str]) -> ort::Result<()> {
        let mut args: HashMap<&str, i64> = HashMap::new();
        for pair in tokens.windows(2) {
            if let Ok(value) = pair[1].parse() {
                args.insert(pair[0], value);
            }
        }
        let infinite = tokens.contains(&"infinite");
        if let Some(mv) = mate_in_one(&self.pos) {
            send(&format!("info depth 1 score mate 1 nodes 1 pv {}", uci_string(&mv)));
            send(&format!("bestmove {}", uci_string(&mv)));
            return Ok(());
        }
        if self.fixed_nodes == 1 && !args.contains_key("nodes") && !infinite {
            return self.play_policy_move();
        }
        let nodes_given = args.contains_key("nodes");
        let mut max_nodes = match args.get("nodes") {
            Some(&n) => n.max(1) as u64,
            None if self.fixed_nodes > 1 => self.fixed_nodes,
            None => u64::MAX,
        };
        let seconds = if nodes_given || infinite { None } else { think_time(self.pos.turn(), &args) };
        let deadline = seconds.map(|s| Instant::now() + Duration::try_from_secs_f64(s.max(0.0)).unwrap_or_default());
        if infinite {
            max_nodes = max_nodes.min(INFINITE_NODES);
        } else if deadline.is_none() && max_nodes == u64::MAX {
            max_nodes = DEFAULT_NODES;
        }
        let Engine { search, inbox, pos, history, .. } = self;
        let limits = Limits { max_nodes, deadline };
        inbox.stopped = false;
        search.run(pos, history, &limits, &mut || inbox.interrupted(!infinite), &mut report)?;
        if infinite && !inbox.stopped {
            inbox.wait_for_stop();
        }
        match search.best_edge() {
            Some(edge) => send(&format!("bestmove {}", uci_string(&edge.mv))),
            None => send("bestmove 0000"),
        }
        Ok(())
    }

    /// Plays the network's top policy move without search.
    fn play_policy_move(&mut self) -> ort::Result<()> {
        let pos = &self.pos;
        let mut edges: Vec<Edge> = Vec::new();
        let mut value = 0.0;
        self.search.network.evaluate(std::slice::from_ref(pos), &mut |_, policy, logit| {
            legal_priors(pos, policy, 1.0, &mut edges);
            value = value_from_logit(logit);
        })?;
        let mut best: Option<&Edge> = None;
        for edge in &edges {
            if best.is_none_or(|b| edge.prior > b.prior) {
                best = Some(edge);
            }
        }
        match best {
            Some(edge) => {
                let mv = uci_string(&edge.mv);
                send(&format!("info depth 1 score cp {} nodes 1 pv {mv}", value_to_cp(value)));
                send(&format!("bestmove {mv}"));
            }
            None => send("bestmove 0000"),
        }
        Ok(())
    }
}

fn report(search: &Search, elapsed: Duration) {
    let mut pv = search.principal_variation(PV_LIMIT);
    if pv.is_empty() {
        pv.extend(search.best_edge().map(|e| uci_string(&e.mv)));
    }
    let nps = (search.nodes as f64 / elapsed.as_secs_f64().max(1e-3)) as u64;
    send(&format!(
        "info depth {} score cp {} nodes {} nps {nps} time {} pv {}",
        pv.len(),
        value_to_cp(search.best_value()),
        search.nodes,
        elapsed.as_millis(),
        pv.join(" ")
    ));
}
