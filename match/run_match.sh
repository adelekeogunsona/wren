#!/usr/bin/env bash
# Plays the engine against Stockfish 19 at a fixed UCI_Elo, or at full strength when the level is "full".
# WREN_ENGINE overrides the engine command.
# With a fixed node count the engine ignores its clock, so it gets 3600+10 to keep many games sharing a GPU from losing on time.
# Usage: run_match.sh <UCI_Elo or full> <games> <tc> <concurrency> <model.onnx> [engine nodes, 0 = by time] [batch]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ELO=$1 GAMES=$2 TC=$3 CONC=$4 MODEL=$(realpath "$5") NODES=${6:-0} BATCH=${7:-16}
ENGINE_TC=$TC
[[ "$NODES" -gt 0 ]] && ENGINE_TC=3600+10
LIMIT=(option.UCI_LimitStrength=true option.UCI_Elo="$ELO")
[[ "$ELO" == full ]] && LIMIT=()
NAME="sf${ELO}_tc${TC}_n${NODES}_$(date +%m%d_%H%M%S)"
OUT="$ROOT/match/results/$NAME"
mkdir -p "$OUT"
ENGINE=(cmd="${WREN_ENGINE:-$ROOT/engine/target/release/wren}" args="--model $MODEL --nodes $NODES --batch $BATCH")
"$ROOT/tools/fastchess/fastchess-linux-x86-64/fastchess" \
  -engine "${ENGINE[@]}" name=Wren tc="$ENGINE_TC" \
  -engine cmd="$ROOT/tools/stockfish/stockfish/stockfish-linux-x86-64-universal" name="Stockfish_$ELO" \
    option.Threads=1 option.Hash=16 "${LIMIT[@]}" tc="$TC" \
  -each proto=uci timemargin=200 \
  -openings file="$ROOT/tools/books/8moves_v3.pgn" format=pgn order=random \
  -rounds $((GAMES / 2)) -repeat -concurrency "$CONC" -force-concurrency \
  -resign movecount=5 score=1000 twosided=true \
  -draw movenumber=40 movecount=8 score=10 \
  -maxmoves 200 -recover \
  -pgnout file="$OUT/games.pgn" \
  > "$OUT/fastchess.log" 2>&1
echo "$OUT"
grep -E '^(Elo|Games|Ptnml)' "$OUT/fastchess.log" | tail -3
