# Box model runs

One entry per training run of the box model, newest first. Start a run with
`profiles/train-boxes-ltsn.sh`; its settings are in `profiles/train-boxes-ltsn.toml`.
Add `--check` to see the data without training.

## Run 4 (16 December 2026): `models/20261216-130154-yolo-boxes`

**Idea:** Run 3 as a YOLO box model, which is several times faster in the
detector. Start with `profiles/train-boxes-ltsn-night-yolo.sh` (settings in
`profiles/train-boxes-ltsn-night-yolo.toml`): Run 3's folders and held-out
stills, Run 2's model and settings.

**Result:** stopped by hand after epoch 11, once the score was level (box mAP50
0.976 at epoch 5 and 0.976 at epoch 11; mAP50-95 still creeping up, 0.75 to
0.85). The trainer writes no manifests when it is interrupted, so they were
written afterwards with the same fields; ultralytics' own copies are still in
`yolo/weights`. The run record says "failed" for the same reason.

On the live footage of Run 3's table, `epoch-11.pt` with lf 0.6, td 0.25
(`epoch-11.thresholds.json`):

| Model | Dark frames stopped (of 317) | Brighter frames stopped (of 141) | No-feed chunk (of 50) | Planted objects called a flare (of 1,597) | Flare frames found (of 14) | Time per frame |
|---|---|---|---|---|---|---|
| Run 3 epoch 4, lf 0.9 | 307 | 4 | 50 | 11 | 14 | 65 ms |
| Run 4 epoch 11, lf 0.6 | 311 | 1 | 50 | 2 | 13 | 12 ms |

**Points to keep in mind**

1. Its flare scores run lower than the Faster R-CNN's: nothing scores above
   0.9. Under about 0.5 it sometimes draws one flare box across the whole
   width of a flare scene (epoch 10 more than epoch 11); at 0.6 epoch 11 has
   none on these frames.
2. Darkness varies little by epoch here too: 317, 309, 310 and 311 of 317 at
   epochs 5, 8, 10 and 11.
3. The sun is its weak class, as for Run 3: none of the 2025 model's 5 sun
   frames, and 7 others.
4. Not yet run in the detector, and not through the gate.

Run 3 itself was stopped by hand after epoch 8 (scores 0.9851, 0.9939, 0.9944,
0.9897, 0.9954, 0.9879, 0.9940, 0.9906): level since epoch 2.

## Run 3 (16 December 2026): `models/20261216-110700-rcnn-boxes`

**Idea:** total darkness that holds on the live night feed. The model in use
(the 10 December run, `models/20261210-145614-rcnn-boxes`, the settings of
`train-boxes-ltsn-synth.toml`) stopped on 0 of 60 dark live frames; Run 1 on 55,
Run 1b on 59 at epoch 2 and 5 at epoch 3. Every run had learned darkness from
one clean clip (`sample_6_clean_darkness`), the live night feed is noisy, and no
validation frame was live darkness, so the score (0.99 throughout) could not
tell a good epoch from a bad one.

Start with `profiles/train-boxes-ltsn-night.sh` (settings in
`profiles/train-boxes-ltsn-night.toml`).

| | |
|---|---|
| Data | as the 10 December run (Run 1's folders and `data/synth/train`), and `data/night-td/frames` |
| `data/night-td/frames` | 42 stills, 15 frames each, from the noisy night captures of 13 and 14 December, labelled td for the whole frame. Chosen where the 2025 model called darkness and the mean grey is under 15; checked on a contact sheet and marked ok by Claude, not by a person |
| Validation | the 12 stills of 14 December and the no-feed chunk held out whole, and a twentieth of every other folder |
| Other | as Run 1; the weights of every epoch are kept |

**Result, scored on live footage** (one frame of each collected chunk, the
clips in `footage/`, the held-out no-feed chunk and the held-out planted clips;
no labels, so darkness is "a td box over 0.4 of the frame on a night-capture
frame with mean grey under 20", and about a tenth of those frames come from
chunks a training still was cut from):

| Model | Dark frames stopped (of 317) | No-feed chunk (of 50) | Planted objects called a flare (of 1,597) | Flare frames found (of 14) |
|---|---|---|---|---|
| 2025 model, lf 0.99 | 307 | 50 | 321 | 12 |
| Run 1, lf 0.99 | 290 | 50 | 421 | 14 |
| 10 December run, lf 0.4 | 0 | 50 | 0 | 14 |
| Run 2 (YOLO), lf 0.4, td 0.08 | 197 | 50 | 408 | 14 |
| Run 3 epoch 4, lf 0.9 | 307 | 50 | 11 | 14 |

Epochs 1 to 5 of Run 3 stop on 307, 316, 312, 307 and 315 of the 317: darkness
no longer depends on the epoch. `epoch-04.pth` is the one to try
(`epoch-04.thresholds.json`: lf 0.9, sun 0.5). Below about 0.9 some epochs put
one large flare box over the empty space above the Earth's limb (epoch 4 the
least); at 0.9 epoch 4 has none.

**Points to keep in mind**

1. It calls darkness on a few dim frames with a lit station in them (4 to 7 of
   141 brighter frames; the 2025 model on 4). No live frame of that kind is in
   training as "not darkness".
2. The sun is found on fewer frames than the 2025 model finds it (2 of its 5).
3. Flares have no labelled live frames to score against; the flare column is
   "frames where most of the models see one".
4. Not yet run in the detector, and not through the gate.

## Run 1b (8 December 2026): `models/20261208-141520-rcnn-boxes`

Run 1 again with the same settings and seed, keeping the weights of every epoch
(`profiles/train-boxes-ltsn-keep.toml`) and stopped once epoch 3 is saved. Run 1
kept only its best and last weights, and its loss went on falling after epoch 3
while the score stayed level, which may be memorising. `epoch-03.pth` of this
run is the early model to set against Run 1's late one on new footage. It will
be close to Run 1's epoch 3, not identical: training on the GPU does not repeat
exactly.

**Result:** stopped after epoch 3 as planned (22 minutes). mAP / loss by epoch,
with Run 1's beside it: 0.9881 / 0.354 (0.9890 / 0.354), 0.9906 / 0.125
(0.9933 / 0.125), 0.9911 / 0.104 (0.9903 / 0.105). `epoch-03.pth` is the early
model; `best.pth` and `last.pth` are the same epoch. Log:
`models/train-boxes-ltsn-3ep.log`.

## Run 2 (8 December 2026): `models/20261208-132625-yolo-boxes`

**Idea:** the same job as Run 1 with a YOLO box model instead of a Faster R-CNN.
It is several times faster in the detector; the question is whether it is as good.

Start with `profiles/train-boxes-ltsn-yolo.sh` (settings in
`profiles/train-boxes-ltsn-yolo.toml`).

| | |
|---|---|
| Data, classes, split, flips | as Run 1: 4,243 training frames, 370 validation frames |
| Model | yolo11s from COCO weights, 960 px |
| Length | up to 40 epochs, stops after 6 with no new best; the weights of every epoch are kept |
| Other | mosaic on, as in the outline runs; ultralytics picks optimizer and learning rate |

**Points to keep in mind**

1. Its scores are not on the Faster R-CNN's scale. It uses one confidence for
   every class (0.4 unless the manifest says otherwise); `class_confidence` in the
   manifest's `model_args` sets it per class. The 0.99 lens-flare threshold does
   not apply.
2. The trainer's own score is ultralytics' box mAP, not the measure Run 1 prints.
   To compare the two models, score both the same way on the same frames
   afterwards.
3. As for Run 1: try it on a night clip before it replaces anything.

**Result:** stopped itself at epoch 35, best at epoch 29. About 49 minutes
(82 seconds an epoch). Box mAP50 by the trainer's own measure: 0.768 at epoch 1,
0.97 by epochs 5 to 9, 0.987 at its highest (epoch 23), 0.985 at epoch 29, which
ultralytics picked on the stricter mAP50-95. `best.pt` is epoch 29; the weights
of every epoch are kept. Not yet scored per class, nor on Run 1's measure.

## Run 1 (8 December 2026): `models/20261208-121442-rcnn-boxes`

**Idea:** the box model now only finds lens flares, total darkness, the sun and
the no-feed screen. Space, earth and the station belong to the outline model.

| | |
|---|---|
| Classes | lf, td, sun, nofeed |
| Data | 12 folders that have any of those labels (3,513 frames) and 5 with none, as "nothing here" examples (1,100 frames) |
| Training frames | 4,243, flipped at random left-right and top-bottom |
| Validation frames | 370, not flipped: today's no-feed chunk `20261207-212106_f0041` held out whole (150), and a twentieth of every other folder picked at random (220) |
| Model | Faster R-CNN from COCO weights, the January 2025 recipe |
| Length | until it stops improving: stops after 4 epochs with no new best (40 at most); about 10 minutes an epoch |
| Compared with | `models/2025best-nomoon.pth` (the model in use), scored on the same validation frames |

Labels per class, training / validation: lf 7,663 / 399, td 1,330 / 70,
sun 1,520 / 78, nofeed 852 / 492. 1,524 training frames have none of the four.

The model in use scores 0.922 on these validation frames with its usual input
(0.998 with corrected colours).

Folders with labels: Captures LilBlip, Part1, Part2; sample_4_getting_dark/frames_1;
sample_6_clean_darkness; sample_9-11; sample_13_dark_flyover; sample_16_nofeed;
sample_18_sunrise frames_5, 16, 19; today's no-feed chunk `20261207-212106_f0041`.

"Nothing here" folders: sample_1/frames_1 (station against space),
sample_7_overflight/frames_1 (station over Earth), sample_8_darkness_on_iss/frames_1
(a dark station that is not total darkness), and two of today's chunks,
`20261207-205706_f0160` and `20261207-215706_f0065`.

**Points to keep in mind**

1. Few scenes per class: td is two clips, sun is two (one sunrise seen twice and
   sample_9-11), nofeed is two (one of them held out). The score cannot show whether the
   model knows these on other footage.
2. The comparison leans towards the model in use on the random frames: it was
   trained on the January folders they come from. Only the no-feed chunk is new
   to both models.
3. The model in use calls the night side total darkness, which stops detection,
   and that is wanted. A new model has only learned darkness from two clips. Try
   it on a night clip before it replaces anything.
4. The lens-flare threshold (0.99) was set for the model in use and will need
   setting again for a new one.

**What the score means:** the random frames have near copies in training, so they
show how well the frames were learned. Only the held-out no-feed chunk shows how
new footage fares, and only for nofeed.

Two earlier starts of this run were stopped within minutes and their folders
removed: one queued with upright training and flipped validation (cancelled
before it began), one identical to this run (stopped by mistake).

**Result:** stopped by hand after epoch 9 (68 minutes): the score was level at
0.99 and the changes were one or two boxes either way. mAP by epoch: 0.9890,
0.9933, 0.9903, 0.9906, 0.9920, 0.9948, 0.9939, 0.9920, **0.9955**; loss fell
every epoch, 0.354 to 0.070. `best.pth` and `last.pth` are both epoch 9. The
model in use scores 0.922 on the same frames (0.998 with corrected colours).
The run record says "failed" because it was interrupted; the weights are whole.

Per-class scores, and the same measure for Run 2, are still to be done.

**Next:** look at the three models on footage; then score them the same way on
these validation frames.
