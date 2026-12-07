// Replays Wren's wins from its matches against Stockfish 19, one move at a time.

import { Chess } from 'https://cdn.jsdelivr.net/npm/chess.js@1.4.0/dist/esm/chess.js';
import { recordSummary } from './record.js';
import {
  bindStepKeys,
  boardView,
  button,
  el,
  errorMessage,
  ICON_PRIMARY,
  ICON_QUIET,
  icon,
  iconButton,
  materialLabel,
  MoveList,
  pawnsToScore,
  percent,
  PRIMARY,
  SECONDARY,
  SECTION_TITLE,
  Segmented,
  sectionTitle,
} from './ui.js';

const DEFAULT_LEVEL = 3000;
const BOOK_MS = 350;
const MOVE_MS = 1050;

function sideNote(color, outcome) {
  const side = color === 'w' ? 'White' : 'Black';
  return outcome === '' ? side : `${side}, ${outcome}`;
}

/** Positions after each move of a game, from the starting position on. */
function replay(game) {
  const chess = new Chess();
  const positions = [{ ...boardView(chess), lastMove: null, whiteScore: 0.5 }];
  let whiteScore = 0.5;
  game.moves.forEach((san, i) => {
    const move = chess.move(san);
    if (game.evals[i] !== null)
      whiteScore = pawnsToScore(game.evals[i]);
    positions.push({ ...boardView(chess), lastMove: { from: move.from, to: move.to }, whiteScore });
  });
  return positions;
}

export class Watch {
  visible = false;
  playing = false;
  timer = null;
  matches = [];
  levelMatches = [];
  match = null;
  gameIndex = 0;
  game = null;
  positions = [];
  ply = 0;
  state = 'loading';
  loadError = null;

  constructor(stage, loadMatches) {
    this.stage = stage;
    this.loadMatches = loadMatches;
    this.panel = el('div', 'flex min-h-0 flex-1 flex-col gap-6 lg:gap-8 short:gap-5');
    this.renderPlaceholder('Loading match games...');
    bindStepKeys(() => this.visible && this.state === 'ready', {
      current: () => this.ply,
      last: () => this.positions.length - 1,
      seek: (ply) => this.seek(ply),
      toggle: () => this.togglePlayback(),
    });
    void this.fetchMatches();
  }

  async fetchMatches() {
    this.state = 'loading';
    this.loadError = null;
    this.renderPlaceholder('Loading match games...');
    try {
      const data = await this.loadMatches();
      this.matches = data.matches;
      this.state = 'ready';
      this.buildUi();
      this.selectLevel(DEFAULT_LEVEL);
    }
    catch (error) {
      this.state = 'failed';
      this.loadError = errorMessage(error);
      this.renderError();
    }
  }

  renderPlaceholder(text) {
    this.panel.replaceChildren(el('div', 'flex flex-1 items-center justify-center py-8 text-sm text-muted', text));
  }

  renderError() {
    this.panel.replaceChildren(
      el(
        'div',
        'flex flex-1 flex-col items-center justify-center gap-3 py-8 text-center',
        el('p', 'text-lg font-medium', 'Could not load match games'),
        el('p', 'text-sm text-muted', this.loadError ?? 'Check your connection and try again.'),
        button(PRIMARY, 'Try again', () => void this.fetchMatches()),
      ),
    );
  }

  buildUi() {
    this.levels = [...new Set(this.matches.map((match) => match.level))].sort((a, b) => b - a);
    this.level = new Segmented(
      'Stockfish strength limit',
      this.levels.map((level) => ({ id: level, label: String(level) })),
      DEFAULT_LEVEL,
      (level) => this.selectLevel(level),
      { fill: true },
    );
    this.setupSlot = el('div');
    this.setupNote = el('p', 'text-sm text-muted');
    this.recordSlot = el('div');

    this.opening = el('p', `${SECTION_TITLE} empty:hidden`);
    this.gameTitle = el('p', 'min-w-0 truncate text-lg font-medium tabular-nums');
    this.nextWinButton = button(SECONDARY, 'Next', () => this.nextGame());
    this.nextWinButton.ariaLabel = 'Next win';

    this.moveList = new MoveList((ply) => this.seek(ply));
    this.movesToggle = button(
      `flex h-11 w-full items-center justify-between ${SECTION_TITLE} transition-colors hover:text-ink lg:hidden`,
      '',
      () => this.setMovesOpen(!this.movesOpen),
    );
    this.movesToggle.setAttribute('aria-controls', 'watch-moves');
    this.moveList.element.id = 'watch-moves';

    this.scrubber = el('input', 'scrubber');
    this.scrubber.type = 'range';
    this.scrubber.min = '0';
    this.scrubber.max = '0';
    this.scrubber.value = '0';
    this.scrubber.ariaLabel = 'Move progress';
    this.scrubber.addEventListener('input', () => this.seek(Number(this.scrubber.value)));

    this.startBtn = iconButton('start', 'First move', () => this.seek(0), ICON_QUIET);
    this.backBtn = iconButton('back', 'Previous move', () => this.seek(this.ply - 1), ICON_QUIET);
    this.toggle = iconButton('play', 'Play', () => this.togglePlayback(), ICON_PRIMARY);
    this.forwardBtn = iconButton('forward', 'Next move', () => this.seek(this.ply + 1), ICON_QUIET);
    this.endBtn = iconButton('end', 'Last move', () => this.seek(this.positions.length - 1), ICON_QUIET);

    const matchSection = el(
      'div',
      'order-4 flex shrink-0 flex-col gap-3 lg:order-1',
      sectionTitle('Stockfish 19 limited to'),
      this.level.element,
      this.setupSlot,
      this.setupNote,
    );

    const gameSection = el(
      'div',
      'order-2 flex shrink-0 flex-col gap-3',
      this.opening,
      el('div', 'flex items-center justify-between gap-3', this.gameTitle, this.nextWinButton),
      this.recordSlot,
    );

    const movesSection = el(
      'div',
      'order-3 flex min-h-0 flex-col gap-3 lg:flex-1',
      el('p', `hidden lg:block ${SECTION_TITLE}`, 'Moves'),
      this.movesToggle,
      this.moveList.element,
    );

    const transportSection = el(
      'div',
      'order-1 flex shrink-0 flex-col gap-5 lg:order-4',
      this.scrubber,
      el('div', 'flex items-center justify-center gap-4', this.startBtn, this.backBtn, this.toggle, this.forwardBtn, this.endBtn),
    );

    this.panel.replaceChildren(matchSection, gameSection, movesSection, transportSection);
    this.setMovesOpen(false);
  }

  setMovesOpen(open) {
    this.movesOpen = open;
    this.movesToggle.ariaExpanded = String(open);
    this.movesToggle.replaceChildren(el('span', '', 'Moves'), icon(open ? 'chevronUp' : 'chevronDown'));
    this.moveList.element.classList.toggle('max-lg:hidden', !open);
  }

  togglePlayback() {
    if (this.playing)
      this.pause();
    else
      this.play();
  }

  selectLevel(level) {
    this.level.set(level);
    this.levelMatches = this.matches.filter((match) => match.level === level);
    if (this.levelMatches.length > 1) {
      const setup = new Segmented(
        'Wren setup',
        this.levelMatches.map((match) => ({ id: match.id, label: match.label })),
        this.levelMatches[0].id,
        (id) => this.selectMatch(this.levelMatches.find((match) => match.id === id)),
        { fill: true, compact: true },
      );
      this.setupSlot.replaceChildren(setup.element);
    }
    else {
      this.setupSlot.replaceChildren();
    }
    this.selectMatch(this.levelMatches[0]);
  }

  selectMatch(match) {
    this.match = match;
    this.setupNote.textContent = match.setup;
    this.recordSlot.replaceChildren(recordSummary(match.record));
    const randomIndex = Math.floor(Math.random() * match.games.length);
    this.loadGame(randomIndex);
  }

  nextGame() {
    if (this.match === null)
      return;
    this.loadGame((this.gameIndex + 1) % this.match.games.length);
  }

  loadGame(index) {
    this.gameIndex = index;
    this.game = this.match.games[index];
    this.positions = replay(this.game);
    this.ply = 0;
    this.scrubber.max = String(this.positions.length - 1);
    this.moveList.setMoves(this.game.moves, 0);
    this.render(false);
    if (this.visible)
      this.play();
  }

  show() {
    this.visible = true;
    if (this.state !== 'ready')
      return;
    this.render(false);
    this.play();
  }

  hide() {
    this.visible = false;
    this.pause();
  }

  play() {
    if (this.state !== 'ready')
      return;
    if (this.ply >= this.positions.length - 1)
      this.ply = 0;
    this.playing = true;
    this.render(false);
    this.schedule();
  }

  pause() {
    this.playing = false;
    clearTimeout(this.timer);
    if (this.state === 'ready')
      this.render(false);
  }

  schedule() {
    clearTimeout(this.timer);
    if (!this.playing)
      return;
    const book = this.game.evals[this.ply] === null;
    this.timer = setTimeout(() => {
      this.ply += 1;
      if (this.ply >= this.positions.length - 1)
        this.playing = false;
      this.render(true);
      this.schedule();
    }, book ? BOOK_MS : MOVE_MS);
  }

  seek(ply) {
    if (this.state !== 'ready')
      return;
    const clamped = Math.max(0, Math.min(ply, this.positions.length - 1));
    if (clamped === this.ply && !this.playing)
      return;
    const animate = clamped === this.ply + 1;
    this.ply = clamped;
    this.playing = false;
    clearTimeout(this.timer);
    this.render(animate);
  }

  render(animate) {
    if (this.state !== 'ready')
      return;
    const lastPly = this.positions.length - 1;
    const position = this.positions[this.ply];
    const wren = this.game.engineWhite ? 'w' : 'b';
    const stockfish = wren === 'w' ? 'b' : 'w';
    const over = this.ply === lastPly;
    const turn = this.ply % 2 === 0 ? 'w' : 'b';
    const thinking = this.playing && !over;
    const state = (side) => (thinking && turn === side ? 'thinking' : 'idle');

    const countText = `Win ${this.gameIndex + 1} of ${this.match.games.length}`;
    this.opening.textContent = this.game.opening;
    this.gameTitle.textContent = over && this.game.ending ? `${countText} · ${this.game.ending}` : countText;
    this.scrubber.value = String(this.ply);
    this.scrubber.style.setProperty('--fill', percent(this.ply / lastPly));
    this.startBtn.disabled = this.ply === 0;
    this.backBtn.disabled = this.ply === 0;
    this.forwardBtn.disabled = over;
    this.endBtn.disabled = over;
    this.moveList.setActive(this.ply);

    this.toggle.replaceChildren(icon(this.playing ? 'pause' : 'play'));
    this.toggle.ariaLabel = this.playing ? 'Pause' : 'Play';
    this.toggle.title = this.toggle.ariaLabel;

    if (!this.visible)
      return;
    this.stage.board.setView({ ...position, orientation: wren, humanColor: wren, movable: false, animate });
    this.stage.evalBar.update(position.whiteScore, wren);
    this.stage.top.update({
      name: `Stockfish ${this.match.level}`,
      color: stockfish,
      state: state(stockfish),
      material: materialLabel(position.material, stockfish),
      note: sideNote(stockfish, over ? 'lost' : ''),
    });
    this.stage.bottom.update({
      name: 'Wren',
      color: wren,
      state: state(wren),
      material: materialLabel(position.material, wren),
      note: sideNote(wren, over ? 'won' : ''),
    });
  }
}
