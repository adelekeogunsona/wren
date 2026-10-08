// A match record as Wren's score and its win, loss and draw counts.

import { el, percent } from './ui.js';

function matchScore({ wins, draws, losses }) {
  return (wins + draws / 2) / (wins + draws + losses);
}

function count(games, singular, plural) {
  return `${games} ${games === 1 ? singular : plural}`;
}

export function recordSummary(record) {
  const { wins, draws, losses } = record;
  return el(
    'div',
    'flex flex-col gap-1 text-sm tabular-nums',
    el('p', 'text-ink', `Wren scored ${percent(matchScore(record))} in ${wins + draws + losses} games`),
    el('p', 'text-muted', [count(wins, 'win', 'wins'), count(losses, 'loss', 'losses'), count(draws, 'draw', 'draws')].join(' · ')),
  );
}
