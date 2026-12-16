#!/bin/bash
# Box model on all 27 January 2025 label folders; settings in train-boxes-all27.toml.
# Run from anywhere; writes models/<date>-rcnn-boxes/. Holds off sleep while it runs.
cd "$(dirname "$0")/.." || exit 1
ROOT=/mnt/windows/Users/dsrus/Desktop/Workspace/UAP_Python_2
exec systemd-inhibit --what=sleep:idle --why="uapd train" \
  .venv/bin/uapd train --config profiles/train-boxes-all27.toml \
  --baseline models/2025best-nomoon.pth \
  --data "$ROOT"/Captures/LilBlip/Frames \
  --data "$ROOT"/Captures/Part1/Frames \
  --data "$ROOT"/Captures/Part2/Frames \
  --data "$ROOT"/Detections_JPG/raw/cleaned/renamed \
  --data "$ROOT"/sample_1/frames_1 \
  --data "$ROOT"/sample_1/frames_5 \
  --data "$ROOT"/sample_12/frames_1 \
  --data "$ROOT"/sample_13_dark_flyover/frames_1 \
  --data "$ROOT"/sample_14_Object/frames_1 \
  --data "$ROOT"/sample_16_nofeed/frames_1 \
  --data "$ROOT"/sample_17_foregroundISS/frames_1 \
  --data "$ROOT"/sample_18_sunrise/frames_16 \
  --data "$ROOT"/sample_18_sunrise/frames_19 \
  --data "$ROOT"/sample_18_sunrise/frames_5 \
  --data "$ROOT"/sample_2/frames_1 \
  --data "$ROOT"/sample_2/frames_5 \
  --data "$ROOT"/sample_3/frames_1 \
  --data "$ROOT"/sample_4_getting_dark/frames_1 \
  --data "$ROOT"/sample_4_getting_dark/frames_3 \
  --data "$ROOT"/sample_5_earth_small_space_patch/frames_1 \
  --data "$ROOT"/sample_6_clean_darkness/frames_1 \
  --data "$ROOT"/sample_7_overflight/frames_1 \
  --data "$ROOT"/sample_7_overflight/frames_3 \
  --data "$ROOT"/sample_8_darkness_on_iss/frames_1 \
  --data "$ROOT"/sample_8_darkness_on_iss/frames_5 \
  --data "$ROOT"/sample_9/frames_3 \
  --data "$ROOT"/sample_9-11/frames_1
