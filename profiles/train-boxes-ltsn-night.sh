#!/bin/bash
# Box model (lf, td, sun, nofeed) on the label folders that have any of those,
# five folders with none of them, as examples of "nothing here", and the
# planted-object folders of data/synth/train, and the live night stills of
# data/night-td/frames as total darkness;
# settings in train-boxes-ltsn-night.toml. Run from anywhere; writes
# models/<date>-rcnn-boxes/. Holds off sleep while it runs.
# Extra arguments are passed on: add --check to see the data without training.
cd "$(dirname "$0")/.." || exit 1
J=data/masks-jan
exec systemd-inhibit --what=sleep:idle --why="uapd train" \
  .venv/bin/uapd train --config profiles/train-boxes-ltsn-night.toml \
  --baseline models/2025best-nomoon.pth \
  --data $J/Captures/LilBlip/Frames \
  --data $J/Captures/Part1/Frames \
  --data $J/Captures/Part2/Frames \
  --data $J/sample_4_getting_dark/frames_1 \
  --data $J/sample_6_clean_darkness/frames_1 \
  --data $J/sample_9-11/frames_1 \
  --data $J/sample_13_dark_flyover/frames_1 \
  --data $J/sample_16_nofeed/frames_1 \
  --data $J/sample_18_sunrise/frames_5 \
  --data $J/sample_18_sunrise/frames_16 \
  --data $J/sample_18_sunrise/frames_19 \
  --data data/collected/frames/20261207-212106_f0041 \
  --data $J/sample_1/frames_1 \
  --data $J/sample_7_overflight/frames_1 \
  --data $J/sample_8_darkness_on_iss/frames_1 \
  --data data/collected/frames/20261207-205706_f0160 \
  --data data/collected/frames/20261207-215706_f0065 \
  --data data/synth/train \
  --data data/night-td/frames \
  "$@"
