// Wren engine, run as a module Web Worker by index.html: board encoding, the network on
// ONNX Runtime Web (WebGPU or WASM) and the PUCT search.
import { Chess } from 'https://cdn.jsdelivr.net/npm/chess.js@1.4.0/dist/esm/chess.js';
import { createGpuNetwork } from './gpu.js';

const NO_EP = 64;
const NUM_MOVES = 64 * 64 + 8 * 3 * 3;
const PIECE_TYPE = { p: 1, n: 2, b: 3, r: 4, q: 5, k: 6 };
const UNDERPROMOTION = { n: 0, b: 1, r: 2 };
/** Index of a move in the policy output, in the mover's orientation. */
function moveIndex(from, to, promotion, turn) {
  const flip = turn === 'b' ? 56 : 0;
  const f = from ^ flip;
  const t = to ^ flip;
  const underpromotion = promotion === undefined ? undefined : UNDERPROMOTION[promotion];
  if (underpromotion !== undefined) {
    const fromFile = f & 7;
    const toFile = t & 7;
    return 4096 + (fromFile * 3 + (toFile - fromFile + 1)) * 3 + underpromotion;
  }
  return f * 64 + t;
}
/** Encodes the position as the network sees it: from the side to move, with Black mirrored. */
function encodeBoard(position) {
  const { chess, turn } = position;
  const flip = turn === 'b' ? 56 : 0;
  const pieces = new Uint8Array(64);
  chess.board().forEach((rank, row) => {
    rank.forEach((piece, file) => {
      if (piece === null)
        return;
      const square = ((7 - row) * 8 + file) ^ flip;
      pieces[square] = PIECE_TYPE[piece.type] + (piece.color === turn ? 0 : 6);
    });
  });
  const mover = chess.getCastlingRights(turn);
  const opponent = chess.getCastlingRights(turn === 'w' ? 'b' : 'w');
  const castling = Number(mover.k) | (Number(mover.q) << 1) | (Number(opponent.k) << 2) | (Number(opponent.q) << 3);
  const enPassant = position.legalEnPassantSquare();
  const ep = enPassant === null ? NO_EP : enPassant ^ flip;
  return { pieces, castling, ep };
}

const EP_CAPTURE_FLAG = 8;
const CAPTURE_FLAG = 2;
const FILES = 'abcdefgh';
function squareName(square) {
  return FILES[square & 7] + String((square >> 3) + 1);
}
function parseSquare(name) {
  return FILES.indexOf(name[0]) + 8 * (Number(name[1]) - 1);
}
function moveUci(move) {
  return squareName(move.from) + squareName(move.to) + (move.promotion ?? '');
}
function fromIndex0x88(square) {
  return (7 - (square >> 4)) * 8 + (square & 7);
}
/** A chess.js game with a stack of positions that supports make, unmake and repetition checks. */
class Position {
  chess;
  internals;
  frames;
  constructor(fen) {
    this.chess = fen === undefined ? new Chess() : new Chess(fen);
    this.internals = this.chess;
    const halfmoveClock = Number(this.chess.fen().split(' ')[4]);
    this.frames = [{ hash: this.chess.hash(), halfmoveClock, moves: null }];
  }
  static fromUci(moves) {
    const position = new Position();
    for (const uci of moves) {
      const move = position.findMove(uci);
      if (move === undefined)
        throw new Error(`Illegal move ${uci}`);
      position.push(move);
    }
    return position;
  }
  get turn() {
    return this.chess.turn();
  }
  get top() {
    return this.frames[this.frames.length - 1];
  }
  legalMoves() {
    const frame = this.top;
    if (frame.moves === null) {
      const turn = this.turn;
      frame.moves = this.internals._moves({ legal: true }).map((internal) => {
        const from = fromIndex0x88(internal.from);
        const to = fromIndex0x88(internal.to);
        const promotion = internal.promotion;
        return { from, to, promotion, index: moveIndex(from, to, promotion, turn), internal };
      });
    }
    return frame.moves;
  }
  findMove(uci) {
    return this.legalMoves().find((move) => moveUci(move) === uci);
  }
  push(move) {
    const { internal } = move;
    const zeroing = internal.piece === 'p' || (internal.flags & (CAPTURE_FLAG | EP_CAPTURE_FLAG)) !== 0;
    const halfmoveClock = zeroing ? 0 : this.top.halfmoveClock + 1;
    this.internals._makeMove(internal);
    this.frames.push({ hash: this.chess.hash(), halfmoveClock, moves: null });
  }
  pop() {
    this.internals._undoMove();
    this.frames.pop();
  }
  /** Target square of a legal en passant capture, or null when there is none. */
  legalEnPassantSquare() {
    const capture = this.legalMoves().find((move) => (move.internal.flags & EP_CAPTURE_FLAG) !== 0);
    return capture === undefined ? null : capture.to;
  }
  /** SAN for every legal move, keyed by UCI. */
  sanByUci() {
    const san = new Map();
    for (const move of this.chess.moves({ verbose: true })) {
      san.set(move.lan, move.san);
    }
    return san;
  }
  /** The current position occurred earlier since the last capture or pawn move. */
  isRepetition() {
    const frames = this.frames;
    const last = frames.length - 1;
    const hash = frames[last].hash;
    const oldest = Math.max(0, last - frames[last].halfmoveClock);
    for (let i = last - 2; i >= oldest; i -= 2) {
      if (frames[i].hash === hash)
        return true;
    }
    return false;
  }
  /** Value for the side to move if the game is over here, else null. */
  terminalValue() {
    const { halfmoveClock } = this.top;
    if (halfmoveClock >= 100 || this.chess.isInsufficientMaterial())
      return 0;
    if (halfmoveClock >= 4 && this.isRepetition())
      return 0;
    if (this.legalMoves().length === 0)
      return this.chess.isCheck() ? -1 : 0;
    return null;
  }
}

/** One cpu.js worker reached through its port; `run` resolves with that worker's share of a batch. */
function connectCpuWorker(port, model) {
  const pending = new Map();
  let nextId = 1;
  port.onmessage = ({ data }) => {
    const request = pending.get(data.id);
    pending.delete(data.id);
    if (data.error === undefined)
      request.resolve(data);
    else
      request.reject(new Error(data.error));
  };
  const call = (message, transfer = []) => new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    port.postMessage({ ...message, id }, transfer);
  });
  return {
    ready: call({ type: 'init', model }),
    run(boards) {
      const count = boards.length;
      const pieces = new BigInt64Array(count * 64);
      const meta = new BigInt64Array(count * 2);
      boards.forEach((board, i) => {
        for (let sq = 0; sq < 64; sq++)
          pieces[i * 64 + sq] = BigInt(board.pieces[sq]);
        meta[i * 2] = BigInt(board.castling);
        meta[i * 2 + 1] = BigInt(board.ep);
      });
      return call({ type: 'run', count, pieces, meta }, [pieces.buffer, meta.buffer]);
    },
  };
}
/** Splits each batch evenly between several single-thread CPU workers, one per core. */
async function createCpuNetwork(model, ports) {
  const pool = ports.map((port) => connectCpuWorker(port, model));
  await Promise.all(pool.map((worker) => worker.ready));
  return {
    async run(boards) {
      const share = Math.ceil(boards.length / pool.length);
      const parts = await Promise.all(pool
        .map((worker, i) => boards.slice(i * share, (i + 1) * share))
        .filter((chunk) => chunk.length > 0)
        .map((chunk, i) => pool[i].run(chunk)));
      const policy = new Float32Array(boards.length * NUM_MOVES);
      const value = new Float32Array(boards.length);
      let offset = 0;
      for (const part of parts) {
        policy.set(part.policy, offset * NUM_MOVES);
        value.set(part.value, offset);
        offset += part.value.length;
      }
      return { policy, value };
    },
  };
}
class Evaluator {
  backend;
  constructor(backend) {
    this.backend = backend;
  }
  async evaluate(requests, temperature) {
    const output = await this.backend.run(requests.map((request) => request.board));
    return requests.map((request, i) => {
      const offset = i * NUM_MOVES;
      const logits = request.moves.map((move) => output.policy[offset + move.index] / temperature);
      const max = Math.max(...logits);
      const priors = new Float64Array(logits.length);
      let sum = 0;
      logits.forEach((logit, j) => {
        priors[j] = Math.exp(logit - max);
        sum += priors[j];
      });
      for (let j = 0; j < priors.length; j++)
        priors[j] = priors[j] / sum;
      return { priors, value: 2 / (1 + Math.exp(-output.value[i])) - 1 };
    });
  }
}

const SEARCH_PARAMS = {
  cpuct: 1.75,
  cpuctBase: 38739,
  cpuctFactor: 3.894,
  fpuReduction: 0.33,
  policyTemperature: 1.4,
  batch: 8,
  virtualLoss: 3,
};
const INFO_INTERVAL_MS = 200;
const TOP_MOVES = 5;
const TIE_BREAK = 1e-6;
class Node {
  moves = null;
  priors = new Float64Array(0);
  children = [];
  n = new Float64Array(0);
  w = new Float64Array(0);
  visits = 0;
  valueSum = 0;
  terminal = null;
  virtual = 0;
  /** True while the node waits in a network call. */
  inFlight = false;
  expand(moves, priors) {
    this.moves = moves;
    this.priors = priors;
    this.children = new Array(moves.length).fill(null);
    this.n = new Float64Array(moves.length);
    this.w = new Float64Array(moves.length);
  }
  get q() {
    return this.visits > 0 ? this.valueSum / this.visits : 0;
  }
}
/** Batched PUCT tree search. Values are in [-1, 1] from the point of view of the side to move at each node. */
class Search {
  root = null;
  nodes = 0;
  evaluator;
  params;
  constructor(evaluator, params = SEARCH_PARAMS) {
    this.evaluator = evaluator;
    this.params = params;
  }
  select(node) {
    const p = this.params;
    const parentVisits = node.visits + node.virtual;
    const cpuct = p.cpuct + p.cpuctFactor * Math.log((parentVisits + p.cpuctBase) / p.cpuctBase);
    const { n, w, priors } = node;
    let visitedPrior = 0;
    for (let i = 0; i < n.length; i++) {
      if (n[i] > 0)
        visitedPrior += priors[i];
    }
    const fpu = node.q - p.fpuReduction * Math.sqrt(visitedPrior);
    const explore = cpuct * Math.sqrt(Math.max(parentVisits, 1));
    let best = 0;
    let bestScore = -Infinity;
    for (let i = 0; i < n.length; i++) {
      const visits = n[i];
      const q = visits > 0 ? w[i] / Math.max(visits, 1) : fpu;
      const score = q + (explore * priors[i]) / (1 + visits);
      if (score > bestScore) {
        bestScore = score;
        best = i;
      }
    }
    return best;
  }
  /** Picks up to one batch of leaves, applying virtual loss along each path. */
  gather(position, root) {
    const loss = this.params.virtualLoss;
    const paths = [];
    const pending = [];
    for (let b = 0; b < this.params.batch; b++) {
      let node = root;
      const path = [];
      while (node.moves !== null && node.terminal === null) {
        if (node.moves.length === 0)
          break;
        const index = this.select(node);
        path.push({ node, index });
        node.n[index] += loss;
        node.w[index] -= loss;
        node.virtual += loss;
        position.push(node.moves[index]);
        let child = node.children[index] ?? null;
        if (child === null) {
          child = new Node();
          node.children[index] = child;
        }
        node = child;
      }
      if (node.terminal === null && node.moves === null) {
        node.terminal = path.length > 0 ? position.terminalValue() : null;
      }
      if (node.terminal === null && node.moves === null && !node.inFlight) {
        node.inFlight = true;
        pending.push({ node, moves: position.legalMoves(), board: encodeBoard(position) });
      }
      paths.push({ path, leaf: node });
      for (let d = 0; d < path.length; d++)
        position.pop();
    }
    return { paths, pending };
  }
  backup(path, leafValue) {
    const loss = this.params.virtualLoss;
    let value = leafValue;
    for (let k = path.length - 1; k >= 0; k--) {
      const { node, index } = path[k];
      value = -value;
      node.n[index] += 1 - loss;
      node.w[index] += value + loss;
      node.virtual -= loss;
      node.visits += 1;
      node.valueSum += value;
    }
  }
  /** Searches from the position until the deadline or until the stop callback returns true. */
  async run(position, options) {
    const root = this.root ?? new Node();
    this.root = root;
    if (root.moves === null) {
      const moves = position.legalMoves();
      const [evaluation] = await this.evaluator.evaluate([{ moves, board: encodeBoard(position) }], this.params.policyTemperature);
      root.expand(moves, evaluation.priors);
      root.visits = 1;
      root.valueSum = evaluation.value;
    }
    this.nodes = 0;
    const sans = position.sanByUci();
    const start = performance.now();
    let lastInfo = start;
    const report = (now) => {
      lastInfo = now;
      options.onInfo(this.snapshot(root, sans, now - start));
    };
    report(start);
    // Two batches stay in flight: the next one is gathered and sent before the previous one is backed up,
    // so the network never waits for the search.
    let inFlight = null;
    for (;;) {
      const searching = root.moves.length > 1 && !options.shouldStop() && performance.now() < options.deadline;
      const next = searching ? this.launch(position, root) : null;
      if (inFlight !== null)
        await this.finish(inFlight);
      if (next === null)
        break;
      inFlight = next;
      const now = performance.now();
      if (now - lastInfo >= INFO_INTERVAL_MS)
        report(now);
    }
    report(performance.now());
  }
  launch(position, root) {
    const batch = this.gather(position, root);
    batch.evaluations = batch.pending.length > 0 ? this.evaluator.evaluate(batch.pending, this.params.policyTemperature) : null;
    batch.evaluations?.catch(() => undefined);
    return batch;
  }
  async finish({ paths, pending, evaluations }) {
    const fresh = new Map();
    if (evaluations !== null) {
      const results = await evaluations;
      pending.forEach(({ node, moves }, i) => {
        node.inFlight = false;
        node.expand(moves, results[i].priors);
        fresh.set(node, results[i].value);
      });
    }
    for (const { path, leaf } of paths) {
      const value = leaf.terminal ?? fresh.get(leaf) ?? leaf.q;
      if (fresh.has(leaf) && leaf.visits === 0) {
        leaf.visits = 1;
        leaf.valueSum = value;
      }
      else if (leaf.terminal !== null || !fresh.has(leaf)) {
        leaf.visits += 1;
        leaf.valueSum += value;
      }
      this.backup(path, value);
    }
    this.nodes += paths.length;
  }
  bestIndex() {
    const { n, priors } = this.root;
    let best = 0;
    let bestScore = -Infinity;
    for (let i = 0; i < n.length; i++) {
      const score = n[i] + priors[i] * TIE_BREAK;
      if (score > bestScore) {
        bestScore = score;
        best = i;
      }
    }
    return best;
  }
  /** Keeps the subtree reached by the given UCI moves, or starts fresh when the tree does not contain them. */
  advance(played) {
    let node = this.root;
    for (const uci of played) {
      if (node === null || node.moves === null) {
        node = null;
        break;
      }
      const index = node.moves.findIndex((move) => moveUci(move) === uci);
      node = index < 0 ? null : (node.children[index] ?? null);
    }
    this.root = node;
  }
  snapshot(root, sans, elapsedMs) {
    const moves = root.moves;
    const order = moves.map((_, i) => i).sort((a, b) => root.n[b] - root.n[a] || root.priors[b] - root.priors[a]);
    const best = this.bestIndex();
    const bestVisits = root.n[best];
    const q = bestVisits > 0 ? root.w[best] / bestVisits : root.q;
    return {
      nodes: this.nodes,
      elapsedMs,
      nodesPerSecond: this.nodes / Math.max(elapsedMs / 1000, 1e-3),
      score: (q + 1) / 2,
      moves: order.slice(0, TOP_MOVES).map((i) => {
        const uci = moveUci(moves[i]);
        const visits = root.n[i];
        return {
          uci,
          san: sans.get(uci) ?? uci,
          visits,
          prior: root.priors[i],
          score: visits > 0 ? (root.w[i] / visits + 1) / 2 : null,
        };
      }),
    };
  }
}

const INSTINCT_TEMPERATURE = 1;
/** Picks moves for the side to move, keeping the search tree between consecutive moves of one game. */
class ChessEngine {
  evaluator;
  search;
  treeHistory = [];
  /** `batch` is the number of leaves sent to the network in one call. */
  constructor(backend, batch) {
    this.evaluator = new Evaluator(backend);
    this.search = new Search(this.evaluator, { ...SEARCH_PARAMS, batch });
  }
  reset() {
    this.search.root = null;
    this.treeHistory = [];
  }
  async think(history, mode, hooks) {
    const position = Position.fromUci(history);
    if (position.legalMoves().length === 0)
      throw new Error('The game is over.');
    return mode.kind === 'instinct' ? this.instinct(position, hooks) : this.deliberate(position, history, mode.ms, hooks);
  }
  async deliberate(position, history, ms, hooks) {
    this.syncTree(history);
    const latest = { info: null };
    await this.search.run(position, {
      deadline: performance.now() + ms,
      shouldStop: hooks.shouldStop,
      onInfo: (info) => {
        latest.info = info;
        hooks.onInfo(info);
      },
    });
    const best = this.search.root.moves[this.search.bestIndex()];
    const uci = moveUci(best);
    return { uci, san: position.sanByUci().get(uci) ?? uci, score: latest.info?.score ?? 0.5 };
  }
  syncTree(history) {
    const known = this.treeHistory;
    const extendsTree = history.length >= known.length && known.every((uci, i) => history[i] === uci);
    if (extendsTree) {
      this.search.advance(history.slice(known.length));
    }
    else {
      this.search.root = null;
    }
    this.treeHistory = history.slice();
  }
  /** Plays the network's top policy move without search. */
  async instinct(position, hooks) {
    const start = performance.now();
    const moves = position.legalMoves();
    const sans = position.sanByUci();
    const [root] = await this.evaluator.evaluate([{ moves, board: encodeBoard(position) }], INSTINCT_TEMPERATURE);
    let best = 0;
    root.priors.forEach((prior, i) => {
      if (prior > root.priors[best])
        best = i;
    });
    const move = moves[best];
    position.push(move);
    let reply = position.terminalValue();
    if (reply === null) {
      const [child] = await this.evaluator.evaluate([{ moves: position.legalMoves(), board: encodeBoard(position) }], INSTINCT_TEMPERATURE);
      reply = child.value;
    }
    const score = (1 - reply) / 2;
    const top = moves
      .map((m, i) => ({ uci: moveUci(m), san: sans.get(moveUci(m)) ?? moveUci(m), visits: 0, prior: root.priors[i], score: null }))
      .sort((a, b) => b.prior - a.prior)
      .slice(0, TOP_MOVES);
    const elapsedMs = performance.now() - start;
    hooks.onInfo({ nodes: 1, elapsedMs, nodesPerSecond: 1 / Math.max(elapsedMs / 1000, 1e-3), score, moves: top });
    const uci = moveUci(move);
    return { uci, san: sans.get(uci) ?? uci, score };
  }
}

// The GPU network is fastest with large batches (about 6,200 evaluations a second at 64 on an RTX 4060 Laptop).
const WEBGPU_BATCH = 64;
// Each CPU worker takes this many boards of a batch.
const CPU_SHARE = 8;
// One core each for the page and the search. Each worker holds its own copy of the model, so 16 bounds memory use.
const CPU_WORKERS = Math.max(1, Math.min(16, (navigator.hardwareConcurrency || 2) - 2));
// Both models clearly prefer Nxe4 here (logit lead above 2.5), so a wrong top move means the backend computes wrong numbers.
const CHECK_FEN = 'r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4';
const CHECK_MOVE = 'f6e4';
async function downloadModel(url, onProgress) {
  const response = await fetch(url);
  if (!response.ok || response.body === null)
    throw new Error(`The model file could not be downloaded (HTTP ${response.status}).`);
  const total = Number(response.headers.get('content-length')) || 0;
  const chunks = [];
  let loaded = 0;
  const reader = response.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done)
      break;
    chunks.push(value);
    loaded += value.length;
    onProgress(loaded, total);
  }
  const model = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    model.set(chunk, offset);
    offset += chunk.length;
  }
  return model;
}
/** Runs the reference position at the search's batch size and rejects any wrong answer. */
async function verify(backend, batch) {
  const position = new Position(CHECK_FEN);
  const board = encodeBoard(position);
  const moves = position.legalMoves();
  const { policy, value } = await backend.run(Array.from({ length: batch }, () => board));
  for (let row = 0; row < batch; row++) {
    const logits = moves.map((move) => policy[row * NUM_MOVES + move.index]);
    const best = moves[logits.indexOf(Math.max(...logits))];
    if (moveUci(best) !== CHECK_MOVE || !(Math.abs(value[row]) < 1))
      throw new Error('The network gave a wrong answer on the reference position.');
  }
}
async function loadWebGpu(models, listener) {
  try {
    if (!navigator.gpu || (await navigator.gpu.requestAdapter()) === null)
      return null;
    const weights = await downloadModel(models.webgpu, listener.onProgress);
    listener.onPreparing();
    const backend = await createGpuNetwork(weights, WEBGPU_BATCH, { half: true });
    await verify(backend, WEBGPU_BATCH);
    return { backend, info: { provider: 'webgpu' }, batch: WEBGPU_BATCH };
  }
  catch (error) {
    console.warn('WebGPU failed, using WASM.', error);
    return null;
  }
}
/** The WebGPU network when the browser has it and it answers correctly, else the int8 model on a pool of CPU workers. */
async function loadNetwork(models, listener) {
  const gpu = await loadWebGpu(models, listener);
  if (gpu !== null)
    return gpu;
  const model = await downloadModel(models.wasm, listener.onProgress);
  listener.onPreparing();
  const backend = await createCpuNetwork(model, await requestCpuPorts(CPU_WORKERS));
  const batch = CPU_WORKERS * CPU_SHARE;
  await verify(backend, batch);
  return { backend, info: { provider: 'wasm', workers: CPU_WORKERS }, batch };
}

let receivePorts = null;
/** Asks the page to start the CPU workers and resolves with one port to each. */
function requestCpuPorts(count) {
  return new Promise((resolve) => {
    receivePorts = resolve;
    post({ type: 'cpu-workers', count });
  });
}

let engine = null;
let active = null;
let queue = Promise.resolve();
function post(message) {
  self.postMessage(message);
}
function stopActive() {
  if (active !== null)
    active.stopped = true;
}
async function init(models) {
  try {
    const { backend, info, batch } = await loadNetwork(models, {
      onProgress: (loaded, total) => post({ type: 'progress', loaded, total }),
      onPreparing: () => post({ type: 'preparing' }),
    });
    engine = new ChessEngine(backend, batch);
    post({ type: 'ready', backend: info });
  }
  catch (error) {
    post({ type: 'error', message: error instanceof Error ? error.message : String(error) });
  }
}
async function think(request, message) {
  try {
    const result = await engine.think(message.moves, message.mode, {
      shouldStop: () => request.stopped,
      onInfo: (info) => post({ type: 'info', id: request.id, info }),
    });
    post({ type: 'result', id: request.id, result });
  }
  catch (error) {
    post({ type: 'failure', id: request.id, message: error instanceof Error ? error.message : String(error) });
  }
}
self.onmessage = (event) => {
  const message = event.data;
  switch (message.type) {
    case 'cpu-ports':
      receivePorts?.(message.ports);
      receivePorts = null;
      break;
    case 'init':
      void init(message.models);
      break;
    case 'think': {
      stopActive();
      const request = { id: message.id, stopped: false };
      active = request;
      queue = queue.then(() => think(request, message));
      break;
    }
    case 'stop':
      stopActive();
      break;
    case 'reset':
      stopActive();
      queue = queue.then(() => engine?.reset());
      break;
  }
};
