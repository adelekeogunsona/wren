// Page entry: one board shared by Play (live game) and Watch (replays).

import { Play } from './play.js';
import { Stage } from './stage.js';
import { Segmented } from './ui.js';
import { Watch } from './watch.js';

const MODES = [
  { id: 'play', label: 'Play' },
  { id: 'watch', label: 'Watch' },
];

async function fetchGames() {
  const response = await fetch('games.json');
  if (!response.ok)
    throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function main() {
  let play = null;
  const stage = new Stage({
    legalMoves: (square) => play.chess.moves({ square, verbose: true }),
    onMove: (from, to, promotion) => play.playHuman(from, to, promotion),
  });
  document.querySelector('#stage').append(stage.element);
  const content = document.querySelector('#panel');
  stage.fitTo(document.querySelector('main'), content);

  play = new Play(stage);
  void play.start();
  const watch = new Watch(stage, fetchGames);
  const views = { play, watch };

  const mode = new Segmented('View', MODES, 'play', (id) => select(id));
  document.querySelector('#modes').append(mode.element);

  function select(name) {
    mode.set(name);
    for (const [key, view] of Object.entries(views))
      if (key !== name)
        view.hide();
    content.replaceChildren(views[name].panel);
    views[name].show();
  }

  select('play');
}

main();
