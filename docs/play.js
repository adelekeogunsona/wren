// A game against Wren, which searches on this device while it thinks.

import { Chess } from 'https://cdn.jsdelivr.net/npm/chess.js@1.4.0/dist/esm/chess.js';
import { EngineClient } from './client.js';
import { el, button, boardView, field, icon, MoveList, percent, PRIMARY, Segmented, SECONDARY } from './ui.js';

const MODELS = { webgpu: new URL('weights.bin', document.baseURI).href, wasm: new URL('model-int8.onnx', document.baseURI).href };
const THINK_TIMES = [
  { id: 1000, label: '1 s' },
  { id: 3000, label: '3 s' },
  { id: 10000, label: '10 s' },
];
const CANDIDATES = 3;

function gameResult(chess, human) {
  if (chess.isCheckmate()) {
    const loser = chess.turn();
    return { text: loser === human ? 'Checkmate. Wren wins.' : 'Checkmate. You win.', whiteScore: loser === 'w' ? 0 : 1 };
  }
  if (chess.isStalemate())
    return { text: 'Draw by stalemate.', whiteScore: 0.5 };
  if (chess.isInsufficientMaterial())
    return { text: 'Draw by insufficient material.', whiteScore: 0.5 };
  if (chess.isThreefoldRepetition())
    return { text: 'Draw by repetition.', whiteScore: 0.5 };
  if (chess.isDrawByFiftyMoves())
    return { text: 'Draw by the 50-move rule.', whiteScore: 0.5 };
  return null;
}

function deviceLabel({ provider, workers }) {
  return provider === 'webgpu' ? 'Wren runs on your GPU.' : `Wren runs on ${workers} CPU ${workers === 1 ? 'core' : 'cores'} of your device.`;
}

function stat(label) {
  const value = el('dd', 'mt-1 text-lg font-semibold tabular-nums text-zinc-100', '–');
  return { element: el('div', '', el('dt', 'text-xs text-zinc-500', label), value), value };
}

export class Play {
  chess = new Chess();
  played = [];
  human = 'w';
  thinkMs = 3000;
  ready = false;
  thinking = false;
  error = null;
  info = null;
  whiteScore = 0.5;
  whiteScores = new Map();
  visible = false;
  engine = new EngineClient();

  constructor(stage) {
    this.stage = stage;
    this.color = new Segmented('Your color', [{ id: 'w', label: 'White' }, { id: 'b', label: 'Black' }], (color) => this.newGame(color));
    this.thinkTime = new Segmented('Think time', THINK_TIMES, (ms) => (this.thinkMs = ms));
    this.color.set('w');
    this.thinkTime.set(this.thinkMs);
    this.device = el('p', 'mt-2 text-xs text-zinc-500');
    this.chances = stat('Its chances');
    this.searched = stat('Searched');
    this.speed = stat('Per second');
    this.candidates = Array.from({ length: CANDIDATES }, () => ({
      move: el('span', 'font-medium text-zinc-200'),
      bar: el('div', 'h-full rounded-full bg-accent transition-[width] duration-200 motion-reduce:transition-none'),
      share: el('span', 'text-right text-zinc-500 tabular-nums'),
    }));
    this.moves = new MoveList();
    this.undoButton = button(SECONDARY, el('span', 'contents', icon('undo'), 'Undo'), () => this.undo());
    this.result = el('p', 'min-h-5 text-sm font-medium text-accent');
    this.loading = el('div', '');
    const candidates = el(
      'div',
      'mt-4 flex flex-col gap-2',
      ...this.candidates.map((row) => el('div', 'grid grid-cols-[3.5rem_minmax(0,1fr)_2.5rem] items-center gap-3 text-sm', row.move, el('div', 'h-1.5 overflow-hidden rounded-full bg-zinc-800', row.bar), row.share)),
    );
    const search = el('div', 'rounded-lg bg-zinc-900/60 p-4 ring-1 ring-zinc-800', el('dl', 'grid grid-cols-3 gap-3', this.chances.element, this.searched.element, this.speed.element), candidates);
    this.game = el(
      'div',
      'flex flex-col gap-5',
      el('div', 'grid grid-cols-2 gap-4', field('You play', this.color.element), field('Wren thinks', this.thinkTime.element)),
      search,
      el('div', '', this.moves.element, el('div', 'mt-3 flex items-center gap-2', this.undoButton, button(SECONDARY, 'New game', () => this.newGame(this.human)))),
      this.result,
    );
    this.panel = el('div', 'flex flex-col gap-5', this.loading, this.game, this.device);
    this.showProgress(0, 0);
  }

  async start() {
    try {
      const backend = await this.engine.start(MODELS, {
        onProgress: (loaded, total) => this.showProgress(loaded, total),
        onPreparing: () => this.loading.replaceChildren(el('p', 'text-sm text-zinc-400', 'Preparing the model…')),
      });
      this.device.textContent = deviceLabel(backend);
      this.loading.replaceChildren();
      this.ready = true;
      this.newGame(this.human);
    } catch (error) {
      this.loading.replaceChildren(
        el('div', 'rounded-lg bg-zinc-900 p-4 ring-1 ring-zinc-800', el('p', 'text-sm font-medium text-zinc-100', 'The model could not be loaded'), el('p', 'mt-1 text-sm text-zinc-400', error instanceof Error ? error.message : String(error)), button(`${PRIMARY} mt-4`, 'Reload the page', () => location.reload())),
      );
    }
  }

  showProgress(loaded, total) {
    const bar = el('div', 'h-full rounded-full bg-accent transition-[width] duration-200');
    bar.style.width = total > 0 ? percent(loaded / total) : '100%';
    if (total === 0)
      bar.classList.add('animate-pulse');
    const size = total > 0 ? `${(loaded / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB` : '';
    this.loading.replaceChildren(el('div', '', el('div', 'flex justify-between text-sm', el('span', 'text-zinc-300', 'Downloading the model'), el('span', 'text-zinc-500 tabular-nums', size)), el('div', 'mt-2 h-1.5 overflow-hidden rounded-full bg-zinc-800', bar)));
  }

  show() {
    this.visible = true;
    this.render(false);
  }

  hide() {
    this.visible = false;
  }

  newGame(color) {
    this.engine.reset();
    this.chess.reset();
    this.played = [];
    this.human = color;
    this.color.set(color);
    this.thinking = false;
    this.error = null;
    this.info = null;
    this.whiteScore = 0.5;
    this.whiteScores.clear();
    this.render(false);
    this.continueGame();
  }

  canUndo() {
    return this.played.some((move) => move.color === this.human);
  }

  undo() {
    if (!this.canUndo())
      return;
    this.engine.cancel();
    this.thinking = false;
    this.error = null;
    for (;;) {
      const move = this.chess.undo();
      this.played.pop();
      if (move?.color === this.human)
        break;
    }
    const ply = this.played.length;
    for (const key of this.whiteScores.keys())
      if (key > ply)
        this.whiteScores.delete(key);
    this.whiteScore = this.whiteScores.get(ply) ?? 0.5;
    this.info = null;
    this.render(false);
  }

  playHuman(from, to, promotion) {
    this.played.push(this.chess.move({ from, to, promotion }));
    this.render(true);
    this.continueGame();
  }

  continueGame() {
    if (this.ready && gameResult(this.chess, this.human) === null && this.chess.turn() !== this.human)
      void this.engineMove();
  }

  async engineMove() {
    const rootPly = this.played.length;
    const engineColor = this.chess.turn();
    this.thinking = true;
    this.render(false);
    try {
      const result = await this.engine.think(this.played.map((move) => move.lan), { kind: 'search', ms: this.thinkMs }, (info) => {
        this.info = info;
        this.whiteScore = engineColor === 'w' ? info.score : 1 - info.score;
        this.whiteScores.set(rootPly, this.whiteScore);
        this.renderSearch();
      });
      if (result === null)
        return;
      this.thinking = false;
      this.played.push(this.chess.move({ from: result.uci.slice(0, 2), to: result.uci.slice(2, 4), promotion: result.uci.slice(4) || undefined }));
      this.whiteScore = engineColor === 'w' ? result.score : 1 - result.score;
      this.whiteScores.set(this.played.length, this.whiteScore);
      this.render(true);
    } catch (error) {
      this.thinking = false;
      this.error = error instanceof Error ? error.message : String(error);
      this.render(false);
    }
  }

  renderSearch() {
    const info = this.info;
    const engineScore = this.human === 'w' ? 1 - this.whiteScore : this.whiteScore;
    this.chances.value.textContent = info === null && this.played.length === 0 ? '–' : percent(engineScore);
    this.searched.value.textContent = info === null ? '–' : info.nodes.toLocaleString('en-US');
    this.speed.value.textContent = info === null ? '–' : Math.round(info.nodesPerSecond).toLocaleString('en-US');
    const moves = info?.moves ?? [];
    const total = moves.reduce((sum, move) => sum + move.visits, 0);
    this.candidates.forEach((row, i) => {
      const move = moves[i];
      const share = move === undefined || total === 0 ? 0 : move.visits / total;
      row.move.textContent = move?.san ?? '';
      row.share.textContent = move === undefined ? '' : percent(share);
      row.bar.style.width = percent(share);
    });
    if (this.visible)
      this.stage.evalBar.update(gameResult(this.chess, this.human)?.whiteScore ?? this.whiteScore, this.human);
  }

  render(animate) {
    const result = gameResult(this.chess, this.human);
    this.color.setDisabled(!this.ready);
    this.thinkTime.setDisabled(!this.ready);
    this.undoButton.disabled = !this.ready || !this.canUndo();
    this.game.classList.toggle('opacity-50', !this.ready);
    this.game.inert = !this.ready;
    this.moves.update(this.played.map((move) => move.san));
    this.result.textContent = this.error ?? result?.text ?? '';
    this.renderSearch();
    if (!this.visible)
      return;
    const last = this.played[this.played.length - 1];
    const humanTurn = this.chess.turn() === this.human;
    this.stage.board.setView({
      ...boardView(this.chess),
      orientation: this.human,
      humanColor: this.human,
      movable: this.ready && result === null && !this.thinking && this.error === null && humanTurn,
      lastMove: last === undefined ? null : { from: last.from, to: last.to },
      animate,
    });
    this.stage.top.update('Wren', '4.4M parameters', this.thinking);
    this.stage.bottom.update('You', '', false, this.ready && result === null && humanTurn ? 'Your move' : '');
  }
}
