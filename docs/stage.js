// The board and everything around it: both players' bars, the evaluation bar and a sheet that opens over the board.

import { Board } from './board.js';
import { el, percent } from './ui.js';

const BAR_REM = 2;
const ROW_GAP_REM = 0.75;
const EVAL_REM = 0.5;
const EVAL_GAP_REM = 0.875;
const DESKTOP = window.matchMedia('(min-width: 1024px)');

/** Vertical bar with White's share filled in. */
class EvalBar {
  element = el('div', 'relative overflow-hidden rounded-full border border-line bg-surface');
  fill = el('div', 'absolute inset-x-0 bg-muted transition-[height] duration-500 ease-out motion-reduce:transition-none');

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

/** A player's king, name, right-side note, material lead and a turn marker on the name. */
class PlayerBar {
  king = el('img', 'size-[18px]');
  avatar = el('span', 'flex size-6 shrink-0 items-center justify-center rounded-xs border border-line bg-board-dark motion-reduce:animate-none', this.king);
  name = el('span', 'truncate text-sm font-medium text-ink transition-colors');
  note = el('span', 'truncate text-sm tabular-nums text-muted');
  material = el('span', 'shrink-0 text-sm tabular-nums text-muted');
  element = el('div', 'flex items-center justify-between gap-3');

  constructor() {
    this.element.style.height = `${BAR_REM}rem`;
    this.king.alt = '';
    this.element.append(
      el('div', 'flex min-w-0 items-center gap-3', this.avatar, this.name),
      el('div', 'flex min-w-0 items-center gap-3', this.note, this.material),
    );
  }

  /** `state` is 'idle', 'turn' or 'thinking'. */
  update({ name, color, state = 'idle', material = '', note = '' }) {
    this.king.src = `pieces/${color}K.svg`;
    this.name.textContent = name;
    this.note.textContent = note;
    this.material.textContent = material;
    this.material.classList.toggle('hidden', material === '');
    this.name.classList.toggle('text-accent', state !== 'idle');
    this.name.classList.toggle('text-ink', state === 'idle');
    this.avatar.classList.toggle('animate-pulse', state === 'thinking');
  }
}

/**
 * The opponent's bar above the board, yours below it and the evaluation bar beside it.
 * On desktop, `fitTo` sizes the stage to the room beside the side panel and publishes `--stage-height`
 * so the side panel matches it. On smaller screens, the stage fills the available width.
 */
export class Stage {
  constructor(handlers) {
    this.board = new Board(handlers);
    this.evalBar = new EvalBar();
    this.top = new PlayerBar();
    this.bottom = new PlayerBar();
    this.sheet = el('div', 'absolute inset-0 z-40 hidden items-center justify-center rounded-xs bg-black/45 p-4');
    this.sheet.addEventListener('pointerdown', (event) => {
      if (event.target === this.sheet)
        this.closeSheet();
    });
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape')
        this.closeSheet();
    });
    this.element = el('div', 'grid w-full');
    this.element.style.gridTemplateColumns = `${EVAL_REM}rem minmax(0, 1fr)`;
    this.element.style.columnGap = `${EVAL_GAP_REM}rem`;
    this.element.style.rowGap = `${ROW_GAP_REM}rem`;
    this.top.element.classList.add('col-start-2', 'row-start-1');
    this.evalBar.element.classList.add('col-start-1', 'row-start-2');
    this.bottom.element.classList.add('col-start-2', 'row-start-3');
    const boardCell = el('div', 'relative col-start-2 row-start-2 min-w-0', this.board.element, this.sheet);
    this.element.append(this.top.element, this.evalBar.element, boardCell, this.bottom.element);
  }

  fitTo(region, panel) {
    const sync = () => {
      if (DESKTOP.matches && region.clientHeight > 0) {
        const gap = Number.parseFloat(getComputedStyle(region).columnGap);
        const chrome = 2 * BAR_REM + 2 * ROW_GAP_REM - EVAL_REM - EVAL_GAP_REM;
        const room = region.clientWidth - panel.offsetWidth - gap;
        this.element.style.width = `min(${room}px, calc(${region.clientHeight}px - ${chrome}rem))`;
        region.style.setProperty('--stage-height', `${Math.round(this.element.getBoundingClientRect().height)}px`);
      }
      else {
        this.element.style.width = '';
        region.style.removeProperty('--stage-height');
      }
    };
    new ResizeObserver(sync).observe(region);
    DESKTOP.addEventListener('change', sync);
    sync();
  }

  openSheet(content) {
    this.sheet.replaceChildren(content);
    this.sheet.classList.replace('hidden', 'flex');
    content.querySelector('button')?.focus();
  }

  closeSheet() {
    this.sheet.classList.replace('flex', 'hidden');
  }
}
