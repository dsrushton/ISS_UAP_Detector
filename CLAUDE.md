# ISS UAP Detector — working brief

## What this project is

A detector that watches the ISS live feed for solid objects against the black of space that match nothing prosaic. V2 rebuilds it as a self-improving system; it has been on `main` since 15 December 2026. The design and milestones are in `docs/V2_PLAN.md`; read it before changing architecture.

Three rules from the plan govern every change:

1. **We train a rejector, not a finder.** Real anomalies are almost never seen. The system learns what prosaic things look like (flare, ice, solar panel edge, debris, artifact) and surfaces what is left. Labelled data is a hard-negative stockpile.
2. **Decisions are temporal.** Candidates become tracks, tracks become events; events are what get classified, saved and labelled.
3. **Nothing is promoted without the gate.** A new model or parameter profile must reject more labelled junk without losing planted synthetic objects.

## Where things are

This file is the short version. Read the doc for the part you are working on.

| Part | Code | Detail |
|---|---|---|
| Finding objects: candidates, gates, tracks, events, synthetic objects, `uapd eval` and `uapd tune` | `uapd/candidates.py`, `fixedspots.py`, `tracking.py`, `framestate.py`, `events.py`, `synth.py`, `pipelines/`, `eval/` | [docs/DETECTION.md](docs/DETECTION.md) |
| The live app: window, control panel, tests (T / Enter), captures, raw clips, YouTube broadcast, collector | `uapd/runtime/`, `uapd/timing.py`, and the V1 window, recorder and restream in `legacy/` | [docs/LIVE_APP.md](docs/LIVE_APP.md) |
| Region models: the kinds, two models together, manifests, thresholds | `uapd/regions/` | [docs/REGION_MODELS.md](docs/REGION_MODELS.md), [docs/PER_PIXEL_SEG.md](docs/PER_PIXEL_SEG.md) |
| The app, the pilot, labels, Relabel, Retrain | `uapd/app/`, `uapd/labels/`, `uapd/train/` | [docs/APP.md](docs/APP.md) |
| Config (typed, immutable, loaded once, passed explicitly) | `uapd/config.py` | |
| The `Pipeline` interface and result types | `uapd/pipeline.py` | |
| Frame sources (video file, frame folder) | `uapd/sources/` | |
| The `uapd` command | `uapd/cli.py` | |
| Tests | `tests/` | |

`legacy/` is the V1 live app with the July 2026 patch set applied (scale fix, 3-point contour minimum, working lens-flare guard, truthful `area`, dead-code cleanup). The live app still uses its window, recorder and restream, and `uapd eval --pipeline legacy-v1` uses it as the baseline. New work goes in `uapd/`. The original unpatched V1 is the commit `3d46021` in this history; the branch `legacy-v1` (tag `v1.0`) is `main` as it was before V2 replaced it, four V1 commits earlier.

**"Panel" means two things here. Always write which.** The *control panel* is the live app's window of sliders and settings. A *solar panel* is something on the station, and `panel` is the region class for it.

## Commands

```bash
uv venv && uv pip install -e '.[torch,dev]'
pytest
ruff check uapd tests

uapd app                         # point-and-click app: Detect / Broadcast, Relabel, Retrain
uapd app --pilot                 # the same, and `uapd pilot see` / `click` / `slide lf 0.5` ... can work it
uapd run                         # live detector, from the repo root (q quits, s restreams, t tests, Enter leaves them)
uapd run path/to/clip.mp4        # the same on a recorded clip
uapd run --restream              # the same, with the YouTube restream on from the first frame
uapd config                      # print the settings in force

uapd eval path/to/clip.mp4 --weights best_map_model.pth --out reports/clip.core.json
uapd eval path/to/clip.mp4 --pipeline legacy-v1 --weights best_map_model.pth --out reports/clip.v1.json

uapd synth clip footage/x.mp4 --out footage/synth/x.seed1.mp4      # plant objects; writes <out>.truth.json
uapd synth clip footage/x.mp4 --out footage/synth/test_drift.mp4 --objects-file profiles/test-drift.objects.json
uapd synth clip footage/x.mp4 --out footage/synth/held/x.s9.mp4 --weights models/<run>/best.pth   # night footage
uapd eval footage/synth/x.seed1.mp4 --weights ... --frames all --out reports/synth/x.json
uapd synth score reports/synth/x.json footage/synth/x.seed1.mp4.truth.json   # recall on the planted objects
uapd tune footage/synth/tune/*.mp4 --weights ... --write-profile profiles/x.toml
uapd synth frames data/masks-jan/<folder> --out data/synth/train/<name>      # a planted copy to train on (a draft)

uapd collect                     # save 5 s of the live feed every 60 s into data/collected/chunks (needs ffmpeg, yt-dlp)
uapd prelabel data/collected/frames/<still> --weights models/<run>/best.pt   # first labels for a folder of stills
uapd extend-stills data/collected/frames             # label the rest of each chunk from its still
uapd train --data path/to/frames --check             # report what would be trained on
uapd train --data path/to/frames --baseline best_map_model.pth   # writes models/<run>/best.pth + best.json

python legacy/SOD_Main.py        # V1 live app, from the repo root
```

`best_map_model.pth` is not in the repo; the download link is in `README.md`. `footage/`, `data/` and `models/` are not in the repo either.

## Module boundaries

The three pages of the app stay separable. To work on one, read only its code and the contract it shares.

- **Detect / Broadcast**: `runtime/`, `pipelines/`, `candidates.py`, `tracking.py`, `regions/`. Knows nothing about training.
- **Retrain**: `train/`, plus `labels/` (what it reads) and `regions/manifest.py` (what it writes). It imports `regions/rcnn.py` only for `build_model` and `model_input`, so training and detection prepare frames with the same code.
- **Relabel**: `app/relabel.py` and `labels/`. Runs in the window's process.
- **App**: `app/` starts the others as `python -m uapd ...` processes and reads their output. It must not import them.

## Conventions

- **A trained model is a challenger.** Do not make anything switch the detector to it automatically; that is the gate's job.
- **Do not change a default of the detector unasked.** Write a profile (a challenger) and show the comparison.
- **Configuration comes from a `Config` object passed in.** Never read settings at import time and never add module-level mutable settings. (V1's `from SOD_Constants import X` froze values at import, so live edits never reached half the system.)
- **Pixels are full-resolution pixels of the cropped frame.** If an image is downscaled for speed, scale measurements back before comparing or storing them.
- **Every stored measurement is the exact value that made the decision.**
- **Record rejected candidates and the gate that rejected them.** The exceptions, counted instead of listed, are in `docs/DETECTION.md`.
- **Unchecked labels stay a `draft`.** Anything that writes labels nobody has checked must leave the folder a draft, so unlabelled frames are never trained on as empty.
- **Validation frames are split off by position within a folder, never at random.** Neighbouring video frames are near copies.
- **Thresholds belong to a weights file, not to a class.** The kinds of model score on different scales (`docs/REGION_MODELS.md`).
- **Weights trained here carry a manifest** (`best.pth` + `best.json`), and the detector prepares frames as it says. Weights with no manifest are the V1 weights and get V1's input; do not change that default without a comparison on live clips.
- **Do not rely on the feed's frames being doubled.** The detector works on every frame (`docs/LIVE_APP.md`).
- **Anything that produces output records the versions behind it**: config fingerprint, model weights hash, code commit.
- **Each milestone must be verifiable without a window**, with `uapd eval`. New pipeline stages implement `uapd.pipeline.Pipeline` and register in `uapd/pipelines/__init__.py`.
- **No self-training on anomaly positives.** Pseudo-labels are allowed only for distilling the region model on abundant region classes.
- **Tests stay free of the GPU, the weights file and the network.** `tests/test_legacy_v1.py` shows how to drive real detection code with the model stubbed.
- **Test material saves nothing**: no recording, still or event file.

## Known V1 behaviour (do not port)

Fixed in `legacy/` by the July 2026 patch set, still present in unpatched V1:

- Candidates were measured on a 0.6× image but checked against full-scale thresholds, so the real minimum object size was about 8 px, not 5.
- A candidate needed at least 10 contour points, which rejected small and square-edged objects.
- The lens-flare guard was inert. In `legacy/` it now skips anomaly detection while `MAX_LENS_FLARES` or more flares are present.
- Saved `area` was the bounding-box area. It is now the contour area that gated the detection, with `bbox_area` beside it.

Still in `legacy/`. V2 code must not reproduce these:

- Detection still runs on a 0.6× image; sizes are scaled back before the gates, so small objects are measured coarsely.
- The live feed URL is hard-coded in `legacy/SOD_Main.py`; V2 keeps it in `Config.source.live_url`.
- The background ring is built with the morphology kernel (size 1), so it is empty: `bg_brightness` is always 0, `contrast` equals object brightness and `MAX_BG_BRIGHTNESS` never rejects anything.
- Area is `cv2.contourArea`, which is 16 for a 5×5 px object, so `MIN_CONTOUR_AREA = 25` rejects it. V2 counts pixels.
- The first RCNN run happens on frame 120, so the first two seconds of any run have no regions.
- `legacy/Context.md` states thresholds and cadences that no longer match the code. Trust `legacy/SOD_Constants.py`.
