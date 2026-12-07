// The chessboard: renders a position, animates the last move, and takes moves by click or drag.

import { el, FOCUS } from './ui.js';

const FILES = 'abcdefgh';
const DRAG_THRESHOLD = 4;
const SLIDE_MS = 180;
const PROMOTIONS = [
  { piece: 'q', label: 'Queen' },
  { piece: 'r', label: 'Rook' },
  { piece: 'b', label: 'Bishop' },
  { piece: 'n', label: 'Knight' },
];

function pieceUrl(color, type) {
  return `pieces/${color}${type.toUpperCase()}.svg`;
}

/** Decodes every piece image once, so a piece appearing on a square for the first time draws without a blank frame. */
function preloadPieces() {
  for (const color of 'wb') {
    for (const type of 'pnbrqk') {
      const image = new Image();
      image.src = pieceUrl(color, type);
      void image.decode().catch(() => undefined);
    }
  }
}

/**
 * One square. Its layers are created once and toggled on each render, so a piece image stays the same
 * element while it slides and the board never redraws a piece it already shows.
 */
class Cell {
  element = el('div', 'relative');
  lastMove = el('div', 'pointer-events-none absolute inset-0 hidden bg-accent/40');
  selected = el('div', 'pointer-events-none absolute inset-0 hidden bg-accent/60');
  check = el('div', 'pointer-events-none absolute inset-0 hidden bg-[radial-gradient(circle,rgb(220_53_53/0.88)_0%,rgb(220_53_53/0)_74%)]');
  fileLabel = el('span');
  rankLabel = el('span');
  piece = el('img');
  marker = el('div');
  square = '';
  pieceKey = null;

  constructor() {
    this.piece.alt = '';
    this.piece.draggable = false;
    this.element.append(this.lastMove, this.selected, this.check, this.fileLabel, this.rankLabel, this.piece, this.marker);
  }

  update({ square, dark, fileLabel, rankLabel, piece, lastMove, selected, check, target, canGrab }) {
    this.square = square;
    const cursor = canGrab ? 'cursor-grab' : target !== undefined ? 'cursor-pointer' : '';
    this.element.className = `relative ${dark ? 'bg-board-dark' : 'bg-board-light'} ${cursor}`;
    this.lastMove.classList.toggle('hidden', !lastMove);
    this.selected.classList.toggle('hidden', !selected);
    this.check.classList.toggle('hidden', !check);
    const coordinate = `pointer-events-none absolute text-xs leading-none font-semibold ${dark ? 'text-board-light/90' : 'text-board-dark/90'}`;
    this.fileLabel.className = `${coordinate} right-[6%] bottom-[4%] ${fileLabel === '' ? 'hidden' : ''}`;
    this.fileLabel.textContent = fileLabel;
    this.rankLabel.className = `${coordinate} top-[5%] left-[6%] ${rankLabel === '' ? 'hidden' : ''}`;
    this.rankLabel.textContent = rankLabel;
    if (piece !== null && piece !== this.pieceKey)
      this.piece.src = pieceUrl(piece[0], piece[1]);
    this.pieceKey = piece;
    this.piece.className = `pointer-events-none absolute inset-0 z-10 size-full ${piece === null ? 'hidden' : ''}`;
    this.marker.className = target === undefined
      ? 'hidden'
      : target.capture
        ? 'pointer-events-none absolute inset-[5%] z-20 rounded-full border-[0.3rem] border-black/25'
        : 'pointer-events-none absolute top-1/2 left-1/2 z-20 size-[28%] -translate-x-1/2 -translate-y-1/2 rounded-full bg-black/25';
  }
}

export class Board {
  element = el('div', 'relative aspect-square w-full');
  grid = el('div', 'grid size-full select-none grid-cols-8 grid-rows-8 overflow-hidden rounded-xs ring-1 ring-line');
  cells = [];
  handlers;
  view = null;
  selected = null;
  targets = new Map();
  drag = null;
  promotion = null;
  skipAnimation = false;
  sliding = null;

  constructor(handlers) {
    this.handlers = handlers;
    for (let i = 0; i < 64; i++) {
      const cell = new Cell();
      this.cells.push(cell);
      this.grid.append(cell.element);
    }
    preloadPieces();
    this.element.append(this.grid);
    this.grid.addEventListener('pointerdown', (event) => this.onPointerDown(event));
    this.grid.addEventListener('pointermove', (event) => this.onPointerMove(event));
    this.grid.addEventListener('pointerup', (event) => this.onPointerUp(event));
    this.grid.addEventListener('pointercancel', () => this.cancelDrag());
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && this.promotion !== null) {
        this.promotion = null;
        this.render();
      }
    });
  }

  setView(view) {
    this.cancelDrag(false);
    if (this.sliding !== null && (view.lastMove?.from !== this.sliding.from || view.lastMove?.to !== this.sliding.to)) {
      this.sliding.animation.cancel();
      this.sliding = null;
    }
    this.view = view;
    this.selected = null;
    this.targets.clear();
    this.promotion = null;
    const animate = view.animate && !this.skipAnimation;
    this.skipAnimation = false;
    this.grid.classList.toggle('touch-none', view.movable);
    this.render();
    if (animate && view.lastMove !== null)
      this.slide(view.lastMove.from, view.lastMove.to);
  }

  squareAt(index) {
    const white = this.view.orientation === 'w';
    const row = index >> 3;
    const col = index & 7;
    const file = white ? col : 7 - col;
    const rank = white ? 7 - row : row;
    return `${FILES[file]}${rank + 1}`;
  }

  cellOf(square) {
    return this.cells.find((cell) => cell.square === square);
  }

  squareFromPoint(x, y) {
    const rect = this.grid.getBoundingClientRect();
    if (x < rect.left || x >= rect.right || y < rect.top || y >= rect.bottom)
      return null;
    const col = Math.floor(((x - rect.left) / rect.width) * 8);
    const row = Math.floor(((y - rect.top) / rect.height) * 8);
    return this.squareAt(row * 8 + col);
  }

  render() {
    const view = this.view;
    if (view === null)
      return;
    this.cells.forEach((cell, index) => {
      const square = this.squareAt(index);
      const piece = view.pieces.get(square);
      cell.update({
        square,
        dark: (FILES.indexOf(square[0]) + Number(square[1]) - 1) % 2 === 0,
        fileLabel: index >> 3 === 7 ? square[0] : '',
        rankLabel: (index & 7) === 0 ? square[1] : '',
        piece: piece === undefined ? null : `${piece.color}${piece.type}`,
        lastMove: view.lastMove !== null && (square === view.lastMove.from || square === view.lastMove.to),
        selected: square === this.selected,
        check: square === view.checkSquare,
        target: this.targets.get(square),
        canGrab: view.movable && piece?.color === view.humanColor,
      });
    });
    this.renderPromotion();
  }

  renderPromotion() {
    this.element.querySelector('[data-promotion]')?.remove();
    if (this.promotion === null || this.view === null)
      return;
    const color = this.view.humanColor;
    const choices = PROMOTIONS.map(({ piece, label }) => {
      const choice = el('button', `size-16 rounded-lg bg-subtle p-1.5 ring-1 ring-line transition-[background-color,transform] hover:bg-accent/25 active:scale-[0.96] sm:size-18 ${FOCUS}`);
      choice.type = 'button';
      choice.ariaLabel = label;
      const image = el('img', 'size-full');
      image.src = pieceUrl(color, piece);
      image.alt = '';
      choice.append(image);
      choice.addEventListener('click', () => {
        const { from, to } = this.promotion;
        this.promotion = null;
        this.handlers.onMove(from, to, piece);
      });
      return choice;
    });
    const panel = el('div', 'animate-sheet rounded-xl bg-surface p-4 ring-1 ring-line', el('p', 'mb-3 text-sm font-medium text-muted', 'Promote pawn'), el('div', 'flex gap-2', ...choices));
    const overlay = el('div', 'absolute inset-0 z-30 flex items-center justify-center rounded-xs bg-black/45 p-4', panel);
    overlay.dataset['promotion'] = '';
    overlay.addEventListener('pointerdown', (event) => {
      if (event.target !== overlay)
        return;
      this.promotion = null;
      this.render();
    });
    this.element.append(overlay);
    choices[0]?.focus();
  }

  select(square) {
    this.selected = square;
    this.targets = new Map(this.handlers.legalMoves(square).map((move) => [move.to, { capture: move.captured !== undefined, promotion: move.promotion !== undefined }]));
    this.render();
  }

  clearSelection() {
    this.selected = null;
    this.targets.clear();
  }

  commit(from, to) {
    if (this.targets.get(to).promotion) {
      this.promotion = { from, to };
      this.clearSelection();
      this.render();
      return;
    }
    this.clearSelection();
    this.handlers.onMove(from, to);
  }

  onPointerDown(event) {
    const view = this.view;
    if (view === null || !view.movable || this.promotion !== null || event.button !== 0)
      return;
    const square = this.squareFromPoint(event.clientX, event.clientY);
    if (square === null)
      return;
    if (view.pieces.get(square)?.color === view.humanColor) {
      const wasSelected = this.selected === square;
      this.drag = { from: square, pointerId: event.pointerId, startX: event.clientX, startY: event.clientY, wasSelected, ghost: null };
      this.grid.setPointerCapture(event.pointerId);
      if (!wasSelected)
        this.select(square);
    }
    else if (this.selected !== null && this.targets.has(square)) {
      this.commit(this.selected, square);
    }
    else if (this.selected !== null) {
      this.clearSelection();
      this.render();
    }
  }

  onPointerMove(event) {
    const drag = this.drag;
    if (drag === null || event.pointerId !== drag.pointerId)
      return;
    if (drag.ghost === null) {
      if (Math.hypot(event.clientX - drag.startX, event.clientY - drag.startY) < DRAG_THRESHOLD)
        return;
      drag.ghost = this.createGhost(drag.from);
      this.grid.classList.add('cursor-grabbing');
      this.cellOf(drag.from).piece.classList.add('opacity-30');
    }
    drag.ghost.style.transform = `translate(${event.clientX - drag.ghost.width / 2}px, ${event.clientY - drag.ghost.height / 2}px)`;
  }

  onPointerUp(event) {
    const drag = this.drag;
    if (drag === null || event.pointerId !== drag.pointerId)
      return;
    const dragged = drag.ghost !== null;
    const target = this.squareFromPoint(event.clientX, event.clientY);
    this.cancelDrag(false);
    if (!dragged) {
      if (drag.wasSelected)
        this.clearSelection();
      this.render();
    }
    else if (target !== null && target !== drag.from && this.targets.has(target)) {
      this.skipAnimation = true;
      this.commit(drag.from, target);
    }
    else {
      if (target !== drag.from)
        this.clearSelection();
      this.render();
    }
  }

  createGhost(from) {
    const piece = this.view.pieces.get(from);
    const size = this.grid.getBoundingClientRect().width / 8;
    const ghost = el('img', 'pointer-events-none fixed top-0 left-0 z-50');
    ghost.src = pieceUrl(piece.color, piece.type);
    ghost.alt = '';
    ghost.width = size;
    ghost.height = size;
    document.body.append(ghost);
    return ghost;
  }

  cancelDrag(render = true) {
    const drag = this.drag;
    if (drag === null)
      return;
    drag.ghost?.remove();
    this.grid.classList.remove('cursor-grabbing');
    if (this.grid.hasPointerCapture(drag.pointerId))
      this.grid.releasePointerCapture(drag.pointerId);
    this.drag = null;
    if (render)
      this.render();
  }

  slide(from, to) {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches)
      return;
    const image = this.cellOf(to).piece;
    if (image.classList.contains('hidden'))
      return;
    const origin = this.cellOf(from).element.getBoundingClientRect();
    const destination = this.cellOf(to).element.getBoundingClientRect();
    this.sliding?.animation.cancel();
    image.style.zIndex = '25';
    const animation = image.animate([{ transform: `translate(${origin.left - destination.left}px, ${origin.top - destination.top}px)` }, { transform: 'none' }], { duration: SLIDE_MS, easing: 'ease-out' });
    const sliding = { animation, from, to };
    this.sliding = sliding;
    const settle = () => {
      image.style.zIndex = '';
      if (this.sliding === sliding)
        this.sliding = null;
    };
    animation.finished.then(settle, settle);
  }
}
