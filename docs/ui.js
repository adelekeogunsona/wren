// DOM helpers, button styles, shared controls and chess display formatters.

const PIECE_VALUES = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };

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

export const SECTION_TITLE = 'text-xs font-semibold uppercase tracking-wider text-muted';

export function sectionTitle(text) {
  return el('p', SECTION_TITLE, text);
}

export function errorMessage(error) {
  return error instanceof Error ? error.message : String(error);
}

/**
 * Arrow keys, Home and End move through a sequence and Space toggles playback,
 * while `isActive()` is true and focus is outside text controls.
 */
export function bindStepKeys(isActive, { current, last, seek, toggle }) {
  document.addEventListener('keydown', (event) => {
    if (!isActive() || event.altKey || event.ctrlKey || event.metaKey)
      return;
    const target = event.target;
    if (target instanceof HTMLElement && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName))
      return;
    const destination = { ArrowLeft: current() - 1, ArrowRight: current() + 1, Home: 0, End: last() }[event.key];
    if (destination !== undefined) {
      event.preventDefault();
      seek(destination);
    }
    else if (event.key === ' ' && toggle !== undefined && !(target instanceof HTMLButtonElement)) {
      event.preventDefault();
      toggle();
    }
  });
}

/** Expected score for White from an evaluation in pawns, on the Lichess scale. */
export function pawnsToScore(pawns) {
  return 1 / (1 + Math.exp(-0.368208 * pawns));
}

/** Pieces by square, checked king square, and material lead for White (positive) or Black (negative). */
export function boardView(chess) {
  const pieces = new Map();
  let balance = 0;
  for (const row of chess.board()) {
    for (const piece of row) {
      if (piece === null)
        continue;
      pieces.set(piece.square, piece);
      balance += (piece.color === 'w' ? 1 : -1) * PIECE_VALUES[piece.type];
    }
  }
  const turn = chess.turn();
  const king = chess.isCheck() ? [...pieces.values()].find((piece) => piece.type === 'k' && piece.color === turn) : undefined;
  return { pieces, checkSquare: king?.square ?? null, material: balance };
}

export function materialLabel(balance, color) {
  const lead = color === 'w' ? balance : -balance;
  return lead > 0 ? `+${lead}` : '';
}

export const FOCUS = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent';
const buttonBase = `inline-flex h-9 shrink-0 items-center justify-center gap-2 whitespace-nowrap rounded-full border px-4 text-sm font-medium transition-[background-color,border-color,color,opacity,transform] active:scale-[0.97] disabled:cursor-not-allowed disabled:opacity-40 pointer-coarse:h-11 ${FOCUS}`;
export const PRIMARY = `${buttonBase} border-transparent bg-ink text-ground hover:opacity-90`;
export const SECONDARY = `${buttonBase} border-line text-ink hover:bg-subtle`;
export const GHOST = `${buttonBase} border-transparent text-muted hover:text-ink`;
const ICON_BASE = `inline-flex size-9 shrink-0 items-center justify-center rounded-full transition-[background-color,color,opacity,transform] active:scale-[0.96] disabled:cursor-not-allowed disabled:opacity-35 pointer-coarse:size-11 ${FOCUS}`;
export const ICON_QUIET = `${ICON_BASE} text-ink hover:bg-subtle`;
export const ICON_PRIMARY = `${ICON_BASE} bg-ink text-ground hover:opacity-90`;

const SEGMENT_ON = 'bg-subtle text-ink';
const SEGMENT_OFF = 'text-muted hover:text-ink';

/** A pill of mutually exclusive options. With `fill`, the options share the full width. `compact` makes it smaller. */
export class Segmented {
  options = new Map();
  constructor(label, items, selected, onChange, { fill = false, compact = false } = {}) {
    this.fill = fill;
    this.size = compact ? 'h-7' : 'h-8';
    this.element = el('div', `${fill ? 'flex w-full' : 'inline-flex'} gap-1 rounded-full border border-line bg-surface p-1`);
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
    this.set(selected);
  }
  set(id) {
    this.options.forEach((option, key) => {
      const on = key === id;
      option.ariaChecked = String(on);
      option.className = `${this.size} whitespace-nowrap rounded-full text-sm font-medium tabular-nums transition-[background-color,color] pointer-coarse:h-11 ${this.fill ? 'flex-1 px-1' : 'px-6'} ${FOCUS} ${on ? SEGMENT_ON : SEGMENT_OFF}`;
    });
  }
}

const ICONS = {
  play: '<path d="M7 5.5v13l11-6.5z" fill="currentColor" stroke="none"/>',
  pause: '<rect x="6" y="5" width="4" height="14" rx="1" fill="currentColor" stroke="none"/><rect x="14" y="5" width="4" height="14" rx="1" fill="currentColor" stroke="none"/>',
  back: '<path d="m15 18-6-6 6-6"/>',
  forward: '<path d="m9 18 6-6-6-6"/>',
  start: '<path d="m11 17-5-5 5-5"/><path d="m18 17-5-5 5-5"/>',
  end: '<path d="m6 17 5-5-5-5"/><path d="m13 17 5-5-5-5"/>',
  chevronDown: '<path d="m6 9 6 6 6-6"/>',
  chevronUp: '<path d="m18 15-6-6-6 6"/>',
};

/** An 18 px stroke icon. */
export function icon(name) {
  const span = el('span', 'inline-flex size-[18px] items-center justify-center');
  span.ariaHidden = 'true';
  span.innerHTML = `<svg viewBox="0 0 24 24" class="size-[18px]" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${ICONS[name]}</svg>`;
  return span;
}

export function iconButton(name, label, onClick, variant) {
  const element = button(variant, icon(name), onClick);
  element.ariaLabel = label;
  element.title = label;
  return element;
}

const MOVE_BASE = `h-6 w-fit -ml-2 justify-self-start rounded-xs px-2 text-left transition-colors ${FOCUS}`;
const MOVE_ON = 'bg-subtle font-medium text-ink';
const MOVE_OFF = 'text-ink hover:bg-subtle/60';

/** Scrollable algebraic move list with one row per full move, where every move can be selected. */
export class MoveList {
  buttons = [];
  rows = el('div', 'flex flex-col font-mono text-sm tabular-nums');
  element = el('div', 'max-h-48 min-h-0 flex-1 overflow-y-auto overscroll-contain [scrollbar-color:var(--line)_transparent] [scrollbar-width:thin] lg:max-h-none', this.rows);

  constructor(onSelect) {
    this.onSelect = onSelect;
  }

  setMoves(moves, activePly) {
    this.buttons = [];
    const rows = [];
    for (let i = 0; i < moves.length; i += 2) {
      const row = el('div', 'grid grid-cols-[2.5rem_1fr_1fr] items-center border-b border-line/50 py-1', el('span', 'select-none text-muted', `${i / 2 + 1}.`));
      for (const index of [i, i + 1]) {
        if (index >= moves.length) {
          row.append(el('span'));
          break;
        }
        const ply = index + 1;
        const moveButton = button(`${MOVE_BASE} ${MOVE_OFF}`, moves[index], () => this.onSelect(ply));
        this.buttons[ply] = moveButton;
        row.append(moveButton);
      }
      rows.push(row);
    }
    this.rows.replaceChildren(...rows);
    this.setActive(activePly);
  }

  /** Scrolls the list itself to show `row`. `scrollIntoView` would also scroll the page, which moves the board on phones. */
  reveal(row) {
    const list = this.element.getBoundingClientRect();
    const item = row.getBoundingClientRect();
    if (item.top < list.top)
      this.element.scrollTop += item.top - list.top;
    else if (item.bottom > list.bottom)
      this.element.scrollTop += item.bottom - list.bottom;
  }

  setActive(ply) {
    if (ply === 0)
      this.element.scrollTop = 0;
    this.buttons.forEach((moveButton, index) => {
      const active = index === ply;
      moveButton.className = `${MOVE_BASE} ${active ? MOVE_ON : MOVE_OFF}`;
      if (active) {
        moveButton.setAttribute('aria-current', 'step');
        this.reveal(moveButton.parentElement);
      }
      else {
        moveButton.removeAttribute('aria-current');
      }
    });
  }
}
