// A game against Wren, which searches on this device while it thinks.

import { Chess } from 'https://cdn.jsdelivr.net/npm/chess.js@1.4.0/dist/esm/chess.js';
import { EngineClient } from './client.js';
import {
  bindStepKeys,
  boardView,
  button,
  el,
  errorMessage,
  FOCUS,
  GHOST,
  materialLabel,
  MoveList,
  percent,
  PRIMARY,
  SECONDARY,
  Segmented,
  sectionTitle,
} from './ui.js';

const MODELS = { webgpu: new URL('weights.bin', document.baseURI).href, wasm: new URL('model-int8.onnx', document.baseURI).href };
const THINK_MODES = [
  { id: 'instant', label: 'Instant', mode: { kind: 'instinct' } },
  { id: '1000', label: '1 s', mode: { kind: 'search', ms: 1000 } },
  { id: '3000', label: '3 s', mode: { kind: 'search', ms: 3000 } },
  { id: '10000', label: '10 s', mode: { kind: 'search', ms: 10000 } },
];
const DEFAULT_THINK = '3000';
const CANDIDATES = 3;

function gameResult(chess, human) {
  if (chess.isCheckmate()) {
    const loser = chess.turn();
    return {
      text: loser === human ? 'Checkmate. Wren wins.' : 'Checkmate. You win.',
      whiteScore: loser === 'w' ? 0 : 1,
      winner: loser === 'w' ? 'b' : 'w',
    };
  }
  if (chess.isStalemate())
    return { text: 'Draw by stalemate.', whiteScore: 0.5, winner: null };
  if (chess.isInsufficientMaterial())
    return { text: 'Draw by insufficient material.', whiteScore: 0.5, winner: null };
  if (chess.isThreefoldRepetition())
    return { text: 'Draw by repetition.', whiteScore: 0.5, winner: null };
  if (chess.isDrawByFiftyMoves())
    return { text: 'Draw by the 50-move rule.', whiteScore: 0.5, winner: null };
  return null;
}

function deviceLabel(backend) {
  if (backend === null)
    return '';
  const { provider, workers } = backend;
  return provider === 'webgpu' ? ' on your GPU' : ` on ${workers} CPU ${workers === 1 ? 'core' : 'cores'}`;
}

function rate(perSecond) {
  return perSecond >= 1000 ? `${(perSecond / 1000).toFixed(1)}k pos/s` : `${Math.round(perSecond)} pos/s`;
}

function positionAt(played, ply) {
  const chess = new Chess();
  for (let i = 0; i < ply; i++)
    chess.move(played[i].san);
  const last = ply > 0 ? played[ply - 1] : undefined;
  return { ...boardView(chess), lastMove: last === undefined ? null : { from: last.from, to: last.to } };
}

function sideChoice(color, label, onClick) {
  const king = el('img', 'size-10');
  king.src = `pieces/${color}K.svg`;
  king.alt = '';
  const choice = button(
    `flex flex-col items-center gap-2 rounded-lg border border-line bg-ground p-3.5 text-sm font-medium text-ink transition-[background-color,border-color,transform] hover:bg-subtle active:scale-[0.97] ${FOCUS}`,
    '',
    onClick,
  );
  choice.append(king, el('span', '', label));
  return choice;
}

export class Play {
  chess = new Chess();
  played = [];
  reviewPly = null;
  human = 'w';
  think = THINK_MODES.find((mode) => mode.id === DEFAULT_THINK);
  engineState = 'loading';
  progress = { loaded: 0, total: 0, preparing: false };
  backend = null;
  loadError = null;
  thinking = false;
  searchProgress = 0;
  error = null;
  info = null;
  searchShown = false;
  whiteScore = 0.5;
  whiteScores = new Map();
  visible = false;
  engine = new EngineClient();

  constructor(stage) {
    this.stage = stage;
    this.thinkTime = new Segmented('Thinking time', THINK_MODES, DEFAULT_THINK, (id) => this.setThink(id), { fill: true });
    this.undoButton = button(SECONDARY, 'Take back', () => this.undo());
    this.newGameButton = button(PRIMARY, 'New game', () => this.openNewGame());
    this.sheetNotice = el('p', 'mt-1 text-sm text-muted', 'This ends the current game.');
    this.newGameSheet = el(
      'div',
      'animate-sheet w-full max-w-xs rounded-xl bg-surface p-6 ring-1 ring-line',
      el('p', 'text-lg font-medium', 'New game'),
      this.sheetNotice,
      el('div', 'mt-5 grid grid-cols-2 gap-3', sideChoice('w', 'Play White', () => this.startFromSheet('w')), sideChoice('b', 'Play Black', () => this.startFromSheet('b'))),
      el('div', 'mt-4 flex justify-end', button(GHOST, 'Cancel', () => this.stage.closeSheet())),
    );
    this.buildStatus();
    this.buildSearch();
    this.buildHistory();
    const thinkBlock = el('div', 'flex shrink-0 flex-col gap-3', sectionTitle('Thinking time'), this.thinkTime.element);
    const actions = el('div', 'grid shrink-0 grid-cols-2 gap-3', this.undoButton, this.newGameButton);
    this.panel = el(
      'div',
      'flex min-h-0 flex-1 flex-col gap-6 lg:gap-8 short:gap-5',
      this.statusSection,
      this.searchSection,
      this.historySection,
      thinkBlock,
      actions,
    );
    bindStepKeys(() => this.visible && this.played.length > 0, {
      current: () => this.reviewPly ?? this.played.length,
      last: () => this.played.length,
      seek: (ply) => this.selectPly(ply),
    });
    this.render(false);
  }

  buildStatus() {
    this.statusTitle = el('p', 'truncate text-lg font-medium');
    this.statusTitle.role = 'status';
    this.statusDetail = el('p', 'hidden text-sm text-muted');
    this.statusRecovery = el('div', 'flex empty:hidden');
    this.progressFill = el('div', 'h-full bg-accent transition-[width] duration-150 ease-linear');
    this.statusSection = el(
      'div',
      'flex shrink-0 flex-col gap-3',
      this.statusTitle,
      this.statusDetail,
      el('div', 'h-0.5 w-full overflow-hidden bg-line', this.progressFill),
      this.statusRecovery,
    );
  }

  buildSearch() {
    this.speed = el('span', 'text-sm tabular-nums text-muted');
    this.speed.title = 'Positions Wren evaluates each second';
    this.candidates = Array.from({ length: CANDIDATES }, () => {
      const move = el('span', 'font-mono text-sm font-medium text-ink');
      const share = el('span', 'text-right text-sm tabular-nums text-muted');
      const bar = el('div', 'h-full bg-muted transition-[width] duration-150');
      const item = el('div', 'col-span-3 grid min-h-5 grid-cols-subgrid items-center', move, el('div', 'h-0.5 w-full overflow-hidden bg-line', bar), share);
      return { item, move, share, bar };
    });
    this.searchSection = el(
      'div',
      'hidden shrink-0 flex-col gap-3',
      el('div', 'flex min-h-5 items-baseline justify-between gap-2', sectionTitle('Top moves'), this.speed),
      el('div', 'grid grid-cols-[auto_minmax(0,1fr)_auto] gap-x-3 gap-y-2.5', ...this.candidates.map((candidate) => candidate.item)),
    );
  }

  buildHistory() {
    this.reviewLabel = el('span', 'text-sm font-medium text-muted');
    this.reviewBanner = el(
      'div',
      'hidden items-center justify-between gap-2 rounded-lg bg-subtle px-3 py-2',
      this.reviewLabel,
      button(`h-6 text-sm font-medium text-accent hover:underline ${FOCUS}`, 'Back to game', () => this.selectPly(this.played.length)),
    );
    this.moveList = new MoveList((ply) => this.selectPly(ply));
    this.movesTitle = sectionTitle('Moves');
    this.intro = el(
      'p',
      'text-sm leading-relaxed text-muted',
      el('span', 'font-medium text-ink', 'Wren is a 9 MB chess network. '),
      'Run natively on a desktop GPU, it plays level with Stockfish limited to 3190. In this page, with 3 seconds a move on a laptop GPU, it scores 45% against that level. Everything runs on this device, so no moves leave your browser.',
    );
    this.historySection = el('div', 'flex min-h-0 flex-1 flex-col gap-3', this.movesTitle, this.reviewBanner, this.intro, this.moveList.element);
  }

  selectPly(ply) {
    const clamped = Math.max(0, Math.min(ply, this.played.length));
    this.reviewPly = clamped === this.played.length ? null : clamped;
    this.render(false);
  }

  async start() {
    try {
      this.backend = await this.engine.start(MODELS, {
        onProgress: (loaded, total) => {
          this.progress = { loaded, total, preparing: false };
          this.renderStatus();
        },
        onPreparing: () => {
          this.progress = { ...this.progress, preparing: true };
          this.renderStatus();
        },
      });
      this.engineState = 'ready';
      this.render(false);
      this.continueGame();
    }
    catch (error) {
      this.engineState = 'failed';
      this.loadError = errorMessage(error);
      this.render(false);
    }
  }

  show() {
    this.visible = true;
    this.render(false);
  }

  hide() {
    this.visible = false;
    this.stage.closeSheet();
  }

  setThink(id) {
    this.think = THINK_MODES.find((mode) => mode.id === id);
  }

  openNewGame() {
    const inProgress = this.played.length > 0 && gameResult(this.chess, this.human) === null;
    this.sheetNotice.classList.toggle('hidden', !inProgress);
    this.stage.openSheet(this.newGameSheet);
  }

  startFromSheet(color) {
    this.stage.closeSheet();
    this.newGame(color);
  }

  newGame(color) {
    this.engine.reset();
    this.chess.reset();
    this.played = [];
    this.reviewPly = null;
    this.human = color;
    this.thinking = false;
    this.error = null;
    this.info = null;
    this.searchShown = false;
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
    this.reviewPly = null;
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
    this.reviewPly = null;
    this.played.push(this.chess.move({ from, to, promotion }));
    this.render(true);
    this.continueGame();
  }

  continueGame() {
    if (this.engineState === 'ready' && !this.thinking && gameResult(this.chess, this.human) === null && this.chess.turn() !== this.human)
      void this.engineMove();
  }

  async engineMove() {
    const rootPly = this.played.length;
    const engineColor = this.chess.turn();
    const { mode } = this.think;
    this.thinking = true;
    this.searchProgress = 0;
    this.error = null;
    this.render(false);
    try {
      const result = await this.engine.think(this.played.map((move) => move.lan), mode, (info) => {
        this.info = info;
        this.searchProgress = mode.kind === 'search' ? Math.min(info.elapsedMs / mode.ms, 1) : 0;
        this.whiteScore = engineColor === 'w' ? info.score : 1 - info.score;
        this.whiteScores.set(rootPly, this.whiteScore);
        this.renderSearch();
      });
      if (result === null)
        return;
      this.thinking = false;
      this.reviewPly = null;
      this.played.push(this.chess.move({ from: result.uci.slice(0, 2), to: result.uci.slice(2, 4), promotion: result.uci.slice(4) || undefined }));
      this.whiteScore = engineColor === 'w' ? result.score : 1 - result.score;
      this.whiteScores.set(this.played.length, this.whiteScore);
      this.render(true);
    }
    catch (error) {
      this.thinking = false;
      this.error = errorMessage(error);
      this.render(false);
    }
  }

  loadingDetail() {
    const { loaded, total, preparing } = this.progress;
    if (preparing)
      return { text: 'Preparing Wren', ratio: 1 };
    return total > 0
      ? { text: `Loading Wren, ${percent(loaded / total)}`, ratio: loaded / total }
      : { text: 'Loading Wren', ratio: 0 };
  }

  status(result) {
    if (this.loadError !== null)
      return { title: 'Wren could not load', detail: this.loadError, recovery: button(PRIMARY, 'Reload', () => location.reload()) };
    if (result !== null)
      return { title: result.text };
    if (this.error !== null)
      return { title: 'Wren could not move', detail: this.error, recovery: button(PRIMARY, 'Try again', () => void this.engineMove()) };
    if (this.thinking)
      return { title: 'Wren is thinking', progress: this.searchProgress };
    if (this.engineState === 'loading') {
      const loading = this.loadingDetail();
      return { title: this.chess.turn() === this.human ? 'Your move' : 'Wren is getting ready', detail: loading.text, progress: loading.ratio };
    }
    return { title: 'Your move' };
  }

  renderStatus() {
    const state = this.status(gameResult(this.chess, this.human));
    this.statusTitle.textContent = state.title;
    this.statusDetail.textContent = state.detail ?? '';
    this.statusDetail.classList.toggle('hidden', !state.detail);
    this.progressFill.style.width = percent(state.progress ?? 0);
    this.statusRecovery.replaceChildren(...(state.recovery === undefined ? [] : [state.recovery]));
    this.newGameButton.className = state.recovery === undefined ? PRIMARY : SECONDARY;
  }

  /** Once Wren has searched in a game, the section keeps its place, empty after a take back, so the panel holds its height. */
  renderSearch() {
    const info = this.info;
    this.searchShown ||= info !== null;
    const showSearch = this.searchShown && this.loadError === null && this.error === null;
    this.searchSection.classList.toggle('hidden', !showSearch);
    this.searchSection.classList.toggle('flex', showSearch);
    if (showSearch) {
      const moves = info?.moves ?? [];
      const total = moves.reduce((sum, move) => sum + move.visits, 0);
      this.candidates.forEach((candidate, i) => {
        const move = moves[i];
        const share = move === undefined ? 0 : total === 0 ? move.prior : move.visits / total;
        candidate.item.classList.toggle('invisible', move === undefined);
        candidate.move.textContent = move?.san ?? '';
        candidate.share.textContent = move === undefined ? '' : percent(share);
        candidate.bar.style.width = percent(share);
      });
      this.speed.textContent = info === null ? '' : info.nodes > 1 ? `${rate(info.nodesPerSecond)}${deviceLabel(this.backend)}` : 'Instinct';
    }
    this.renderStatus();
    this.renderBars();
  }

  renderBars(material) {
    if (!this.visible)
      return;
    const result = gameResult(this.chess, this.human);
    const viewingPly = this.reviewPly ?? this.played.length;
    const reviewing = this.reviewPly !== null;
    const resolvedMaterial = material ?? (reviewing ? positionAt(this.played, viewingPly).material : boardView(this.chess).material);
    const humanTurn = this.chess.turn() === this.human;
    const wren = this.human === 'w' ? 'b' : 'w';
    const over = result !== null;
    const score = this.whiteScores.get(viewingPly) ?? (over && !reviewing ? result.whiteScore : this.whiteScore);
    const wrenNote = over && !reviewing
      ? (result.winner === wren ? 'Won' : result.winner === this.human ? 'Lost' : 'Draw')
      : this.info === null ? '' : `${percent(wren === 'w' ? score : 1 - score)} winning chances`;
    const humanNote = over && !reviewing
      ? (result.winner === this.human ? 'Won' : result.winner === wren ? 'Lost' : 'Draw')
      : '';
    this.stage.evalBar.update(score, this.human);
    this.stage.top.update({
      name: 'Wren',
      color: wren,
      state: reviewing ? 'idle' : this.thinking ? 'thinking' : !over && !humanTurn ? 'turn' : 'idle',
      material: materialLabel(resolvedMaterial, wren),
      note: wrenNote,
    });
    this.stage.bottom.update({
      name: 'You',
      color: this.human,
      state: !reviewing && !over && humanTurn ? 'turn' : 'idle',
      material: materialLabel(resolvedMaterial, this.human),
      note: humanNote,
    });
  }

  render(animate) {
    const result = gameResult(this.chess, this.human);
    const viewingPly = this.reviewPly ?? this.played.length;
    const reviewing = this.reviewPly !== null;
    this.undoButton.disabled = !this.canUndo();
    this.moveList.setMoves(this.played.map((move) => move.san), viewingPly);
    this.intro.classList.toggle('hidden', this.played.length > 0);
    this.movesTitle.classList.toggle('hidden', this.played.length === 0);
    this.moveList.element.classList.toggle('hidden', this.played.length === 0);
    this.reviewBanner.classList.toggle('hidden', !reviewing);
    this.reviewBanner.classList.toggle('flex', reviewing);
    if (reviewing)
      this.reviewLabel.textContent = viewingPly === 0 ? 'Starting position' : `Viewing move ${Math.ceil(viewingPly / 2)}`;

    const position = reviewing
      ? positionAt(this.played, viewingPly)
      : {
          ...boardView(this.chess),
          lastMove: this.played.length === 0 ? null : { from: this.played[this.played.length - 1].from, to: this.played[this.played.length - 1].to },
        };
    this.renderSearch();
    if (!this.visible)
      return;
    this.stage.board.setView({
      ...position,
      orientation: this.human,
      humanColor: this.human,
      movable: !reviewing && this.engineState !== 'failed' && result === null && !this.thinking && this.error === null && this.chess.turn() === this.human,
      animate: animate && !reviewing,
    });
  }
}
