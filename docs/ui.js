// Small DOM helpers and the parts shared by the watch and play views.

export function el(tag, className = '', ...children) {
  const element = document.createElement(tag);
  element.className = className;
  element.append(...children);
  return element;
}

export function button(className, label, onClick) {
  const element = el('button', className, label);
  element.type = 'button';
  element.addEventListener('click', onClick);
  return element;
}

export function percent(score) {
  return `${Math.round(Math.min(Math.max(score, 0), 1) * 100)}%`;
}

const FOCUS = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent';
export const PRIMARY = `inline-flex h-10 items-center justify-center rounded-lg bg-accent px-4 text-sm font-medium text-zinc-950 transition-[background-color,transform] hover:bg-accent-bright active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-40 ${FOCUS}`;
export const SECONDARY = `inline-flex h-10 shrink-0 items-center whitespace-nowrap justify-center gap-2 rounded-lg border border-zinc-800 px-4 text-sm font-medium text-zinc-200 transition-[background-color,transform] hover:bg-zinc-800/70 active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-40 ${FOCUS}`;
export const ICON = `inline-flex size-10 items-center justify-center rounded-lg text-zinc-300 transition-[background-color,transform] hover:bg-zinc-800/70 active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-30 ${FOCUS}`;

const SEGMENT_ON = 'bg-zinc-700 text-white shadow-sm';
const SEGMENT_OFF = 'text-zinc-400 hover:text-zinc-100';

/** A row of mutually exclusive options, such as Stockfish levels or think times. */
export class Segmented {
  options = new Map();
  constructor(label, items, onChange) {
    this.element = el('div', 'flex gap-1 rounded-lg bg-zinc-900 p-1 ring-1 ring-zinc-800');
    this.element.role = 'radiogroup';
    this.element.ariaLabel = label;
    for (const item of items) {
      const option = button('', item.label, () => {
        this.set(item.id);
        onChange(item.id);
      });
      option.role = 'radio';
      this.options.set(item.id, option);
      this.element.append(option);
    }
  }
  set(id) {
    this.options.forEach((option, key) => {
      const on = key === id;
      option.ariaChecked = String(on);
      option.className = `h-8 flex-1 rounded-md px-2 text-sm font-medium tabular-nums transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${FOCUS} ${on ? SEGMENT_ON : SEGMENT_OFF}`;
    });
  }
  setDisabled(disabled) {
    this.options.forEach((option) => (option.disabled = disabled));
  }
}

export function field(label, control, note = null) {
  return el('div', '', el('p', 'mb-2 text-sm font-medium text-zinc-300', label), control, ...(note === null ? [] : [note]));
}

/** Vertical bar with White's share filled in, beside the board. */
export class EvalBar {
  element = el('div', 'relative w-2.5 shrink-0 overflow-hidden rounded-full bg-zinc-800 sm:w-3');
  fill = el('div', 'absolute inset-x-0 bg-zinc-100 transition-[height] duration-500 ease-out motion-reduce:transition-none');
  constructor() {
    this.element.role = 'img';
    this.element.append(this.fill);
  }
  update(whiteScore, orientation) {
    const label = `White's winning chances ${percent(whiteScore)}`;
    this.element.ariaLabel = label;
    this.element.title = label;
    this.fill.style.height = percent(whiteScore);
    this.fill.classList.toggle('bottom-0', orientation === 'w');
    this.fill.classList.toggle('top-0', orientation === 'b');
  }
}

/** Name above or below the board, with a pulsing dot while that side thinks. */
export class PlayerBar {
  name = el('span', 'font-medium text-zinc-100');
  detail = el('span', 'text-zinc-500 tabular-nums');
  dot = el('span', 'size-2 rounded-full bg-accent opacity-0 transition-opacity');
  status = el('span', 'text-zinc-400');
  element = el('div', 'flex h-9 items-center justify-between gap-3 text-sm');
  constructor() {
    this.element.append(el('div', 'flex min-w-0 items-baseline gap-2 truncate', this.name, this.detail), el('div', 'flex items-center gap-2', this.status, this.dot));
  }
  update(name, detail, thinking, status = thinking ? 'Thinking' : '') {
    this.name.textContent = name;
    this.detail.textContent = detail;
    this.status.textContent = status;
    this.dot.classList.toggle('opacity-0', !thinking);
    this.dot.classList.toggle('animate-pulse', thinking);
  }
}

/** Numbered move list. With `onSelect`, each move is a button that jumps to it. */
export class MoveList {
  list = el('ol', 'grid grid-cols-[2.25rem_1fr_1fr] gap-x-1 gap-y-0.5 text-sm tabular-nums');
  element = el('div', 'relative max-h-56 min-h-24 overflow-y-auto rounded-lg bg-zinc-900/60 p-2 ring-1 ring-zinc-800', this.list);
  constructor(onSelect = null) {
    this.onSelect = onSelect;
  }
  update(sans, current = sans.length) {
    const cells = sans.map((san, i) => {
      const on = i === current - 1;
      const className = `rounded px-1.5 py-0.5 text-left font-medium ${on ? 'bg-zinc-700 text-white' : 'text-zinc-300'}`;
      return this.onSelect === null ? el('span', className, san) : button(`${className} hover:bg-zinc-800`, san, () => this.onSelect(i + 1));
    });
    const rows = Array.from({ length: Math.ceil(sans.length / 2) }, (_, i) => el('li', 'contents', el('span', 'py-0.5 text-zinc-600', `${i + 1}.`), cells[i * 2], cells[i * 2 + 1] ?? el('span')));
    this.list.replaceChildren(...rows);
    const active = cells[current - 1];
    if (active === undefined) {
      this.element.scrollTop = 0;
      return;
    }
    const top = active.offsetTop;
    if (top < this.element.scrollTop || top + active.offsetHeight > this.element.scrollTop + this.element.clientHeight)
      this.element.scrollTop = top - this.element.clientHeight / 2;
  }
}

/** Expected score for White from an evaluation in pawns, on the Lichess scale. */
export function pawnsToScore(pawns) {
  return 1 / (1 + Math.exp(-0.368208 * pawns));
}

const ICONS = {
  play: '<path d="M6 4.5v15l13-7.5z"/>',
  pause: '<rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/>',
  back: '<path d="m15 18-6-6 6-6"/>',
  forward: '<path d="m9 18 6-6-6-6"/>',
  start: '<path d="m11 17-5-5 5-5"/><path d="m18 17-5-5 5-5"/>',
  end: '<path d="m6 17 5-5-5-5"/><path d="m13 17 5-5-5-5"/>',
  undo: '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/>',
};

/** A 20 px stroke icon. */
export function icon(name) {
  const span = el('span', 'size-5');
  span.ariaHidden = 'true';
  span.innerHTML = `<svg viewBox="0 0 24 24" class="size-5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${ICONS[name]}</svg>`;
  return span;
}

export function iconButton(name, label, onClick) {
  const element = button(ICON, icon(name), onClick);
  element.ariaLabel = label;
  element.title = label;
  return element;
}

/** Pieces by square and the checked king's square, for the board. */
export function boardView(chess) {
  const pieces = new Map(chess.board().flat().flatMap((piece) => (piece === null ? [] : [[piece.square, piece]])));
  const turn = chess.turn();
  const king = chess.isCheck() ? [...pieces.values()].find((piece) => piece.type === 'k' && piece.color === turn) : undefined;
  return { pieces, checkSquare: king?.square ?? null };
}
