// Replays Wren's wins from its matches against Stockfish 19, one move at a time.

import { Chess } from 'https://cdn.jsdelivr.net/npm/chess.js@1.4.0/dist/esm/chess.js';
import { el, button, boardView, field, icon, iconButton, MoveList, pawnsToScore, Segmented, SECONDARY } from './ui.js';

const LEVELS = [3190, 3000, 2800, 2200, 2000];
const BOOK_MS = 350;
const MOVE_MS = 1100;

function pick(items) {
  return items[Math.floor(Math.random() * items.length)];
}

function describe(match) {
  const { wins, draws, losses } = match.record;
  const total = wins + draws + losses;
  return `${match.setup}. One of ${wins} wins in a ${total} game match, with ${draws} draws and ${losses} losses.`;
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
  match = null;
  game = null;
  positions = [];
  ply = 0;

  constructor(stage, matches) {
    this.stage = stage;
    this.matches = matches;
    this.level = new Segmented('Stockfish strength limit', LEVELS.map((level) => ({ id: level, label: String(level) })), (level) => this.load(level));
    this.context = el('p', 'mt-3 text-sm leading-relaxed text-zinc-400');
    this.opening = el('p', 'mb-2 truncate text-xs text-zinc-500');
    this.moves = new MoveList((ply) => this.seek(ply));
    this.toggle = iconButton('play', 'Play', () => (this.playing ? this.pause() : this.play()));
    this.result = el('p', 'text-sm font-medium text-accent');
    const controls = el(
      'div',
      '-ml-2 flex items-center gap-1',
      iconButton('start', 'First move', () => this.seek(0)),
      iconButton('back', 'Previous move', () => this.seek(this.ply - 1)),
      this.toggle,
      iconButton('forward', 'Next move', () => this.seek(this.ply + 1)),
      iconButton('end', 'Last move', () => this.seek(this.positions.length - 1)),
      el('div', 'flex-1'),
      button(SECONDARY, 'Another game', () => this.load(this.match.level)),
    );
    this.panel = el('div', 'flex flex-col gap-5', field('Stockfish strength limit', this.level.element, this.context), el('div', '', controls, el('div', 'mt-2 mb-3 min-h-5', this.result), this.opening, this.moves.element));
    document.addEventListener('keydown', (event) => {
      if (!this.visible || event.target instanceof HTMLInputElement)
        return;
      if (event.key === 'ArrowLeft')
        this.seek(this.ply - 1);
      if (event.key === 'ArrowRight')
        this.seek(this.ply + 1);
    });
    this.load(LEVELS[0]);
  }

  load(level) {
    const matches = this.matches.filter((match) => match.level === level);
    const games = matches.flatMap((match) => match.games.map((game) => ({ match, game })));
    const { match, game } = pick(games);
    this.match = match;
    this.game = game;
    this.positions = replay(game);
    this.ply = 0;
    this.level.set(level);
    this.context.textContent = describe(match);
    this.opening.textContent = game.opening;
    this.render(false);
    if (this.visible)
      this.play();
  }

  show() {
    this.visible = true;
    this.render(false);
    this.play();
  }

  hide() {
    this.visible = false;
    this.pause();
  }

  play() {
    if (this.ply >= this.positions.length - 1)
      this.ply = 0;
    this.playing = true;
    this.render(false);
    this.schedule();
  }

  pause() {
    this.playing = false;
    clearTimeout(this.timer);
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
    if (ply < 0 || ply >= this.positions.length)
      return;
    const animate = ply === this.ply + 1;
    this.ply = ply;
    this.playing = false;
    clearTimeout(this.timer);
    this.render(animate);
  }

  render(animate) {
    if (!this.visible)
      return;
    const position = this.positions[this.ply];
    const engine = this.game.engineWhite ? 'w' : 'b';
    const over = this.ply === this.positions.length - 1;
    const turn = this.ply % 2 === 0 ? 'w' : 'b';
    const thinking = this.playing && !over;
    this.stage.board.setView({ ...position, orientation: engine, humanColor: engine, movable: false, animate });
    this.stage.evalBar.update(position.whiteScore, engine);
    this.stage.top.update('Stockfish 19', `limited to ${this.match.level}`, thinking && turn !== engine, over ? 'Lost' : undefined);
    this.stage.bottom.update('Wren', '4.4M parameters', thinking && turn === engine, over ? 'Won' : undefined);
    this.moves.update(this.game.moves, this.ply);
    this.result.textContent = over ? `${this.game.ending}. Wren wins.` : '';
    this.toggle.replaceChildren(icon(this.playing ? 'pause' : 'play'));
    this.toggle.ariaLabel = this.playing ? 'Pause' : 'Play';
    this.toggle.title = this.toggle.ariaLabel;
  }
}
