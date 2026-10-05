//! Batched PUCT tree search driven by the network, in the style of Leela Chess Zero.
//!
//! Values are from the point of view of the side to move at each node, in [-1, 1].
//! Nodes live in one arena and the edges of a node are a contiguous slice of a second arena.

use std::time::{Duration, Instant};

use shakmaty::zobrist::Zobrist64;
use shakmaty::{Chess, EnPassantMode, Move, Position};

use crate::encode::{move_index, uci_string};
use crate::network::Network;

pub struct Params {
    pub cpuct: f64,
    pub cpuct_base: f64,
    pub cpuct_factor: f64,
    pub fpu_reduction: f64,
    pub policy_temperature: f64,
    pub batch: usize,
    pub virtual_loss: u32,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            cpuct: 1.75,
            cpuct_base: 38739.0,
            cpuct_factor: 3.894,
            fpu_reduction: 0.33,
            policy_temperature: 1.4,
            batch: 16,
            virtual_loss: 3,
        }
    }
}

pub struct Limits {
    pub max_nodes: u64,
    pub deadline: Option<Instant>,
}

const NO_CHILD: u32 = u32::MAX;
const ROOT: u32 = 0;
const INFO_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Clone, Copy)]
pub struct Edge {
    pub mv: Move,
    pub prior: f32,
    w: f32,
    n: u32,
    child: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Terminal {
    Open,
    Draw,
    Loss,
}

impl Terminal {
    fn value(self) -> f64 {
        if self == Terminal::Loss { -1.0 } else { 0.0 }
    }
}

#[derive(Clone, Copy)]
struct Node {
    first_edge: u32,
    num_edges: u16,
    expanded: bool,
    terminal: Terminal,
    /// 1-based position in the current batch's leaf list, 0 when not queued.
    leaf_slot: u16,
    visits: u32,
    virtual_loss: u32,
    value_sum: f64,
}

impl Node {
    fn new() -> Node {
        Node {
            first_edge: 0,
            num_edges: 0,
            expanded: false,
            terminal: Terminal::Open,
            leaf_slot: 0,
            visits: 0,
            virtual_loss: 0,
            value_sum: 0.0,
        }
    }

    fn q(&self) -> f64 {
        if self.visits > 0 { self.value_sum / f64::from(self.visits) } else { 0.0 }
    }
}

#[derive(Clone, Copy)]
struct Simulation {
    path_start: usize,
    path_end: usize,
    leaf: u32,
}

/// Buffers reused by every batch.
#[derive(Default)]
struct Scratch {
    stack: Vec<Chess>,
    path: Vec<u32>,
    simulations: Vec<Simulation>,
    leaves: Vec<u32>,
    leaf_positions: Vec<Chess>,
    leaf_values: Vec<f64>,
}

struct Tree {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
}

pub fn value_from_logit(logit: f32) -> f64 {
    2.0 / (1.0 + (-f64::from(logit)).exp()) - 1.0
}

pub fn value_to_cp(q: f64) -> i64 {
    let p = ((q + 1.0) / 2.0).clamp(1e-4, 1.0 - 1e-4);
    ((p / (1.0 - p)).ln() / 0.00368208).round_ties_even() as i64
}

/// Appends one edge per legal move with priors from a softmax over the policy logits.
pub fn legal_priors(pos: &Chess, policy: &[f32], temperature: f64, out: &mut Vec<Edge>) {
    let start = out.len();
    let turn = pos.turn();
    let mut max = f64::NEG_INFINITY;
    for mv in pos.legal_moves() {
        let logit = f64::from(policy[move_index(&mv, turn)]) / temperature;
        max = max.max(logit);
        out.push(Edge { mv, prior: logit as f32, w: 0.0, n: 0, child: NO_CHILD });
    }
    let mut sum = 0.0;
    for edge in &mut out[start..] {
        let p = (f64::from(edge.prior) - max).exp();
        edge.prior = p as f32;
        sum += p;
    }
    for edge in &mut out[start..] {
        edge.prior = (f64::from(edge.prior) / sum) as f32;
    }
}

fn zobrist(pos: &Chess) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

impl Tree {
    fn new() -> Tree {
        Tree { nodes: vec![Node::new()], edges: Vec::new() }
    }

    fn edges_of(&self, node: u32) -> &[Edge] {
        let n = &self.nodes[node as usize];
        &self.edges[n.first_edge as usize..n.first_edge as usize + n.num_edges as usize]
    }

    fn expand(&mut self, node: u32, pos: &Chess, policy: &[f32], temperature: f64) {
        let first = self.edges.len();
        legal_priors(pos, policy, temperature, &mut self.edges);
        let n = &mut self.nodes[node as usize];
        n.first_edge = first as u32;
        n.num_edges = (self.edges.len() - first) as u16;
        n.expanded = true;
    }

    fn select(&self, node: u32, p: &Params) -> usize {
        let n = &self.nodes[node as usize];
        let parent_n = f64::from(n.visits + n.virtual_loss);
        let cpuct = p.cpuct + p.cpuct_factor * ((parent_n + p.cpuct_base) / p.cpuct_base).ln();
        let edges = self.edges_of(node);
        let visited_prior: f64 = edges.iter().filter(|e| e.n > 0).map(|e| f64::from(e.prior)).sum();
        let fpu = n.q() - p.fpu_reduction * visited_prior.sqrt();
        let scale = cpuct * parent_n.max(1.0).sqrt();
        let mut best = 0;
        let mut best_score = f64::NEG_INFINITY;
        for (i, e) in edges.iter().enumerate() {
            let visits = f64::from(e.n);
            let q = if e.n > 0 { f64::from(e.w) / visits } else { fpu };
            let score = q + scale * f64::from(e.prior) / (1.0 + visits);
            if score > best_score {
                best_score = score;
                best = i;
            }
        }
        best
    }

    /// Picks up to `batch` leaves, applying virtual loss along each path.
    fn gather(&mut self, scratch: &mut Scratch, params: &Params, root_pos: &Chess, history: &[u64]) {
        let vl = params.virtual_loss;
        scratch.path.clear();
        scratch.simulations.clear();
        scratch.leaves.clear();
        scratch.leaf_positions.clear();
        for _ in 0..params.batch {
            scratch.stack.clear();
            scratch.stack.push(root_pos.clone());
            let path_start = scratch.path.len();
            let mut node = ROOT;
            loop {
                let n = &self.nodes[node as usize];
                if !n.expanded || n.terminal != Terminal::Open || n.num_edges == 0 {
                    break;
                }
                let first_edge = n.first_edge;
                let i = self.select(node, params);
                let edge_index = first_edge + i as u32;
                self.nodes[node as usize].virtual_loss += vl;
                let edge = &mut self.edges[edge_index as usize];
                edge.n += vl;
                edge.w -= vl as f32;
                let mut next = scratch.stack.last().expect("stack holds the root").clone();
                next.play_unchecked(edge.mv);
                scratch.stack.push(next);
                scratch.path.push(node);
                scratch.path.push(edge_index);
                if edge.child == NO_CHILD {
                    edge.child = self.nodes.len() as u32;
                    self.nodes.push(Node::new());
                }
                node = edge.child;
            }
            let depth = (scratch.path.len() - path_start) / 2;
            let n = &self.nodes[node as usize];
            if n.terminal == Terminal::Open && !n.expanded && depth > 0 {
                self.nodes[node as usize].terminal = terminal_value(&scratch.stack, history);
            }
            let n = &mut self.nodes[node as usize];
            if n.terminal == Terminal::Open && !n.expanded && n.leaf_slot == 0 {
                scratch.leaves.push(node);
                scratch.leaf_positions.push(scratch.stack.last().expect("stack holds the root").clone());
                n.leaf_slot = scratch.leaves.len() as u16;
            }
            scratch.simulations.push(Simulation { path_start, path_end: scratch.path.len(), leaf: node });
        }
    }

    fn backup(&mut self, path: &[u32], mut value: f64, vl: u32) {
        for step in path.chunks_exact(2).rev() {
            value = -value;
            let edge = &mut self.edges[step[1] as usize];
            edge.n = edge.n - vl + 1;
            edge.w += (value + f64::from(vl)) as f32;
            let node = &mut self.nodes[step[0] as usize];
            node.virtual_loss -= vl;
            node.visits += 1;
            node.value_sum += value;
        }
    }

    /// Node reached from the root by the given moves.
    fn descend(&self, moves: &[Move]) -> Option<u32> {
        let mut node = ROOT;
        for mv in moves {
            if !self.nodes[node as usize].expanded {
                return None;
            }
            let edge = self.edges_of(node).iter().find(|e| e.mv == *mv)?;
            if edge.child == NO_CHILD {
                return None;
            }
            node = edge.child;
        }
        Some(node)
    }

    /// Rebuilds the arenas so that `root` and its descendants become the whole tree.
    fn retain_subtree(&mut self, root: u32) {
        let mut nodes = Vec::with_capacity(self.nodes.len() / 4 + 1);
        let mut edges = Vec::with_capacity(self.edges.len() / 4 + 1);
        nodes.push(self.nodes[root as usize]);
        let mut pending = vec![(root, 0u32)];
        while let Some((old, new)) = pending.pop() {
            let first = edges.len();
            for edge in self.edges_of(old) {
                let mut edge = *edge;
                if edge.child != NO_CHILD {
                    let new_child = nodes.len() as u32;
                    nodes.push(self.nodes[edge.child as usize]);
                    pending.push((edge.child, new_child));
                    edge.child = new_child;
                }
                edges.push(edge);
            }
            nodes[new as usize].first_edge = first as u32;
        }
        self.nodes = nodes;
        self.edges = edges;
    }
}

/// Value for the side to move if the game is over at the last position of `stack`.
fn terminal_value(stack: &[Chess], history: &[u64]) -> Terminal {
    let pos = stack.last().expect("stack holds the root");
    let halfmoves = pos.halfmoves();
    if halfmoves >= 100 || pos.is_insufficient_material() {
        return Terminal::Draw;
    }
    if halfmoves >= 4 && is_repetition(stack, history, halfmoves as usize) {
        return Terminal::Draw;
    }
    if pos.legal_moves().is_empty() {
        return if pos.is_check() { Terminal::Loss } else { Terminal::Draw };
    }
    Terminal::Open
}

/// True when the last position of `stack` already occurred within the last `halfmoves` plies.
fn is_repetition(stack: &[Chess], history: &[u64], halfmoves: usize) -> bool {
    let depth = stack.len() - 1;
    let key = zobrist(&stack[depth]);
    (2..=halfmoves).step_by(2).any(|back| {
        if back <= depth {
            zobrist(&stack[depth - back]) == key
        } else {
            history.len().checked_sub(back - depth).is_some_and(|i| history[i] == key)
        }
    })
}

pub struct Search {
    pub network: Network,
    pub params: Params,
    tree: Tree,
    scratch: Scratch,
    pub nodes: u64,
}

impl Search {
    pub fn new(network: Network, params: Params) -> Search {
        Search { network, params, tree: Tree::new(), scratch: Scratch::default(), nodes: 0 }
    }

    pub fn reset(&mut self) {
        self.tree = Tree::new();
    }

    /// Keeps the subtree after the given moves, or starts fresh.
    pub fn advance(&mut self, played: &[Move]) {
        match self.tree.descend(played) {
            Some(ROOT) => {}
            Some(node) => self.tree.retain_subtree(node),
            None => self.reset(),
        }
    }

    /// Searches from `pos`. `history` holds the Zobrist hashes of the game positions before `pos`.
    /// `stop` is polled before every batch and `info` runs about once per second and at the end.
    pub fn run(
        &mut self,
        pos: &Chess,
        history: &[u64],
        limits: &Limits,
        stop: &mut dyn FnMut() -> bool,
        info: &mut dyn FnMut(&Search, Duration),
    ) -> ort::Result<()> {
        self.tree.nodes[ROOT as usize].terminal = Terminal::Open;
        if !self.tree.nodes[ROOT as usize].expanded {
            let tree = &mut self.tree;
            let temperature = self.params.policy_temperature;
            self.network.evaluate(std::slice::from_ref(pos), &mut |_, policy, logit| {
                tree.expand(ROOT, pos, policy, temperature);
                let root = &mut tree.nodes[ROOT as usize];
                root.visits = 1;
                root.value_sum = value_from_logit(logit);
            })?;
        }
        self.nodes = 0;
        let start = Instant::now();
        let mut last_info = start;
        while self.nodes < limits.max_nodes && self.tree.nodes[ROOT as usize].num_edges > 1 {
            if limits.deadline.is_some_and(|d| Instant::now() >= d) || stop() {
                break;
            }
            self.run_batch(pos, history)?;
            if last_info.elapsed() > INFO_INTERVAL {
                info(self, start.elapsed());
                last_info = Instant::now();
            }
        }
        info(self, start.elapsed());
        Ok(())
    }

    fn run_batch(&mut self, pos: &Chess, history: &[u64]) -> ort::Result<()> {
        let Search { network, params, tree, scratch, nodes } = self;
        tree.gather(scratch, params, pos, history);
        scratch.leaf_values.clear();
        scratch.leaf_values.resize(scratch.leaves.len(), 0.0);
        if !scratch.leaves.is_empty() {
            let temperature = params.policy_temperature;
            network.evaluate(&scratch.leaf_positions, &mut |i, policy, logit| {
                tree.expand(scratch.leaves[i], &scratch.leaf_positions[i], policy, temperature);
                scratch.leaf_values[i] = value_from_logit(logit);
            })?;
        }
        for sim in &scratch.simulations {
            let leaf = &mut tree.nodes[sim.leaf as usize];
            let slot = usize::from(leaf.leaf_slot);
            let value = if leaf.terminal != Terminal::Open {
                leaf.terminal.value()
            } else if slot != 0 {
                scratch.leaf_values[slot - 1]
            } else {
                leaf.q()
            };
            if slot != 0 && leaf.visits == 0 {
                leaf.visits = 1;
                leaf.value_sum = value;
            } else if leaf.terminal != Terminal::Open || slot == 0 {
                leaf.visits += 1;
                leaf.value_sum += value;
            }
            tree.backup(&scratch.path[sim.path_start..sim.path_end], value, params.virtual_loss);
        }
        for &leaf in &scratch.leaves {
            tree.nodes[leaf as usize].leaf_slot = 0;
        }
        *nodes += scratch.simulations.len() as u64;
        Ok(())
    }

    fn root_edges(&self) -> &[Edge] {
        self.tree.edges_of(ROOT)
    }

    /// The root edge with the most visits, ties broken by prior.
    pub fn best_edge(&self) -> Option<&Edge> {
        let score = |e: &Edge| f64::from(e.n) + f64::from(e.prior) * 1e-6;
        let mut best: Option<&Edge> = None;
        for edge in self.root_edges() {
            if best.is_none_or(|b| score(edge) > score(b)) {
                best = Some(edge);
            }
        }
        best
    }

    /// Mean value of the best edge from the root player's point of view.
    pub fn best_value(&self) -> f64 {
        self.best_edge().map_or(0.0, |e| f64::from(e.w) / f64::from(e.n.max(1)))
    }

    pub fn principal_variation(&self, limit: usize) -> Vec<String> {
        let mut pv = Vec::new();
        let mut node = Some(ROOT);
        while let Some(id) = node {
            if pv.len() >= limit {
                break;
            }
            let mut best: Option<&Edge> = None;
            for edge in self.tree.edges_of(id) {
                if edge.n > 0 && best.is_none_or(|b| edge.n > b.n) {
                    best = Some(edge);
                }
            }
            let Some(edge) = best else { break };
            pv.push(uci_string(&edge.mv));
            node = (edge.child != NO_CHILD).then_some(edge.child);
        }
        pv
    }
}
