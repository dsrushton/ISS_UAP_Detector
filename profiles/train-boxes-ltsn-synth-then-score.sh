#!/bin/bash
# Train the box model with the planted-object folders (train-boxes-ltsn-synth.sh),
# then score the planted clips of footage/synth/tune and footage/synth/held with
# the box model in use and with the new one, the outline model the same in both.
# Writes reports/synth/retrain/summary.txt. Run detached; see the log it names.
cd "$(dirname "$0")/.." || exit 1
OUTLINES=models/20261208-112555-yolo-seg/best.pt
OLD=models/20261208-141520-rcnn-boxes/epoch-03.pth
R=reports/synth/retrain
mkdir -p $R
./profiles/train-boxes-ltsn-synth.sh --baseline $OLD || { echo "training failed" > $R/summary.txt; exit 1; }
NEW=$(ls -td models/*-rcnn-boxes | head -1)/best.pth
{
  echo "Planted clips, outline model $OUTLINES"
  echo "old box model: $OLD"
  echo "new box model: $NEW"
  for which in old new; do
    [ $which = old ] && BOX=$OLD || BOX=$NEW
    for clip in footage/synth/tune/*.mp4 footage/synth/held/*.mp4; do
      name=$(basename $(dirname $clip))-$(basename $clip .mp4)
      .venv/bin/uapd eval $clip --weights $OUTLINES --second-weights $BOX --frames all \
        --out $R/$name.$which.json > /dev/null 2>&1
      .venv/bin/uapd synth score $R/$name.$which.json $clip.truth.json \
        --out $R/$name.$which.score.json > /dev/null 2>&1
    done
  done
  .venv/bin/python - <<'PY'
import glob, json, collections
for which in ("old", "new"):
    total = collections.Counter(); why = collections.Counter()
    for path in sorted(glob.glob(f"reports/synth/retrain/*.{which}.score.json")):
        s = json.load(open(path))
        for key in ("objects", "objects_found", "frames_shown", "frames_found", "other_tracks"):
            total[key] += s[key]
        why.update(s["missed_frames_because"])
    print(f"{which}: {total['objects_found']} of {total['objects']} planted objects found, "
          f"{total['frames_found']} of {total['frames_shown']} frames, "
          f"{total['other_tracks']} tracks of other things; "
          f"frames lost to overlap_lf: {why.get('rejected: overlap_lf', 0)}")
PY
} > $R/summary.txt 2>&1
