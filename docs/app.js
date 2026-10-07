// Page entry: one board shared by the two views, Watch (replays) and Play (a live game).

import { Board } from './board.js';
import { Play } from './play.js';
import { el, EvalBar, PlayerBar } from './ui.js';
import { Watch } from './watch.js';

const TAB = 'relative h-10 px-1 text-sm font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent';
const TAB_ON = 'text-zinc-50 after:absolute after:inset-x-0 after:-bottom-px after:h-0.5 after:rounded-full after:bg-accent';
const TAB_OFF = 'text-zinc-500 hover:text-zinc-200';

async function main() {
  let play = null;
  const stage = {
    board: new Board({
      legalMoves: (square) => play.chess.moves({ square, verbose: true }),
      onMove: (from, to, promotion) => play.playHuman(from, to, promotion),
    }),
    evalBar: new EvalBar(),
    top: new PlayerBar(),
    bottom: new PlayerBar(),
  };
  document.querySelector('#board').append(stage.top.element, el('div', 'flex gap-2 sm:gap-3', stage.evalBar.element, el('div', 'min-w-0 flex-1', stage.board.element)), stage.bottom.element);

  play = new Play(stage);
  void play.start();
  const games = await fetch('games.json').then((response) => response.json());
  const views = { watch: new Watch(stage, games.matches), play };

  const tabs = document.querySelector('#tabs');
  const panel = document.querySelector('#panel');
  const buttons = [...tabs.querySelectorAll('[role="tab"]')];
  function select(name) {
    for (const tab of buttons) {
      const on = tab.dataset.view === name;
      tab.ariaSelected = String(on);
      tab.tabIndex = on ? 0 : -1;
      tab.className = `${TAB} ${on ? TAB_ON : TAB_OFF}`;
    }
    for (const [key, view] of Object.entries(views))
      if (key !== name)
        view.hide();
    panel.replaceChildren(views[name].panel);
    views[name].show();
  }
  buttons.forEach((tab) => tab.addEventListener('click', () => select(tab.dataset.view)));
  select('watch');
}

void main();
