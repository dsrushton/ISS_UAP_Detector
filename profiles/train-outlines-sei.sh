#!/bin/bash
# Outline model (space, earth, station) on the relabelled January folders
# sample_1 to sample_9 and the stills collected from the live feed. Settings in
# train-outlines-sei.toml. Run from anywhere; writes models/<date>-yolo-seg/ and
# models/train-outlines-sei.log. Holds off sleep while it runs.
# Extra arguments are passed on: add --check to see the data without training.
cd "$(dirname "$0")/.." || exit 1
J=data/masks-jan
# Every collected folder but the no-feed chunk: its black screen is not space,
# and no-feed is the box model's to find.
C=()
for d in data/collected/frames/*/; do
  [ "$(basename "$d")" = 20261207-212106_f0041 ] || C+=(--data "${d%/}")
done
exec systemd-inhibit --what=sleep:idle --why="uapd train" \
  .venv/bin/uapd train --config profiles/train-outlines-sei.toml \
  --data $J/sample_1 \
  --data $J/sample_2 \
  --data $J/sample_3 \
  --data $J/sample_4_getting_dark \
  --data $J/sample_5_earth_small_space_patch \
  --data $J/sample_7_overflight \
  --data $J/sample_8_darkness_on_iss \
  --data $J/sample_9 \
  --data $J/sample_9-11 \
  "${C[@]}" \
  "$@"
