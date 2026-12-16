# How objects are found

From a frame to a confirmed track. The region models that decide where to look are in [REGION_MODELS.md](REGION_MODELS.md); the live window, the control panel and captures are in [LIVE_APP.md](LIVE_APP.md).

Code: `uapd/framestate.py`, `uapd/candidates.py`, `uapd/fixedspots.py`, `uapd/tracking.py`, `uapd/pipelines/core.py`, `uapd/events.py`, `uapd/synth.py`, `uapd/eval/`.

## The steps

1. **Is this frame searched at all?** (`framestate.py`) Not if it is dark, shows no feed, or has no space in it.
2. **Find candidates** (`candidates.py`): small bright things on dark sky, measured at full resolution. Each either passes every gate or is rejected, and a rejected one is returned with the gates it failed.
3. **Link them into tracks** (`tracking.py`). A track must last `tracking.confirm_frames` frames (3) before it counts.
4. **A confirmed track becomes an event**: the thing that is recorded, classified and labelled (`events.py` writes the data file beside each recording).

## The gates on a candidate

- Size, area, brightness, contrast with its surroundings, and how bright the sky just around it is. All are settings in `CandidateConfig` and number fields in the control panel.
- **One edge gate only**: distance from the top edge of the frame (`candidates.top_margin`), where the camera leaves artifacts. Nearness to the station, the Earth or the other edges rejects nothing and is not measured.

### The sky-noise gate

Off by default (`candidates.noise_gate`; the control panel's "Reject sky noise" box; `profiles/noise-gate.toml`).

When on, each frame's sky is measured: the usual brightness of the searched space (median) and how much it varies (spread). The result, `sky_noise`, is used twice:

- **What counts as dark sky rises with the noise**, so a noisy night sky is still searched.
- **An object's brightest pixel must stand well clear of the noise**: `noise_peak_sigmas` times the spread above the sky. A candidate that does not fails the `sky_noise` gate.

`candidates.noise_peak_min` (0 by default) is the least that second floor can be. It is for a quiet sky, where the noise alone is so low that hot pixels would get through.

Each frame's values go into the event file and the eval report under `sky_noise`.

### The fixed-spot gate

Off by default (`candidates.fixed_gate`; the control panel's "Reject fixed spots" box). Code in `fixedspots.py`.

Hot pixels stay bright in one place whatever the camera looks at, and each camera has its own. The detector keeps a memory of them:

- It is learned from the searched sky of the running picture, about once in 30 frames. It is not learned from captures and is not saved to disk.
- A pixel that stands above its surroundings (by `fixed_excess`, or more on a noisy sky) for ten seconds or so is marked fixed. It is forgotten about half a minute after it stops.
- With the gate on, a candidate touching a fixed pixel fails the `fixed_spot` gate.

The pipeline holds the memory (`CorePipeline._fixed`) and it keeps learning whether the gate is on or not.

## What is recorded

- **Rejected candidates are recorded with the gate that rejected them**, never dropped silently.
- The exception is by count. Candidates whose brightest pixel is below `min_contrast` (about 90 specks of 1 to 2 px noise per live frame) are tallied per frame as `faint`, not listed one by one. With the noise gate on, so are those with no pixel at that frame's floor (several hundred per frame on a night-side sky): `sky_noise.below`.
- Every stored measurement is the exact value used to make the decision.
- All pixel measurements are in full-resolution pixels of the cropped frame.

## Pipelines

Runnable pipelines live in `uapd/pipelines/`: `core.py` is V2, and `legacy_v1.py` wraps the V1 detector as the baseline. A new pipeline stage implements `uapd.pipeline.Pipeline` and registers in `uapd/pipelines/__init__.py`.

## Checking without a window

- **`uapd eval`** (`eval/headless.py`) runs a pipeline over a clip or a folder of frames and writes what it found and rejected to a JSON report.
- **`uapd tune`** (`eval/tune.py`) tries settings of the brightness gates on planted clips, loading the region models once. A setting is kept only when it finds more planted objects without more tracks of other things. It writes a challenger profile and changes no default.

## Synthetic objects

`uapd/synth.py`. Planted objects are the tripwire of the gate: they show what a change would miss.

- **`plant_clip`** writes a video with moving dots, ovals and streaks planted on its sky, and a truth file beside it. `--objects-file` plants exactly the objects listed in a file.
- **`score`** says how many of them an eval report found and what stopped the rest.
- **`plant_folder`** copies a folder of labelled frames with objects planted in its space and the labels unchanged, left as a draft. It is for training a region model not to take small bright things for lens flares.

Objects are drawn on sky only, so the station hides them. "Sky" here means dark sky by brightness, which on night footage also takes in the dark Earth and an unlit station. To avoid that, give the planter the region models:

```bash
uapd synth clip footage/x.mp4 --out footage/synth/held/x.s9.mp4 --weights models/<run>/best.pth [--second-weights ...]
```

It then plants only in the sky those models have the detector search (`plant_clip(searched=...)`, recorded in the truth file as `sky_searched_by`). Use this for night clips, or the score counts objects nobody searched for as missed.

Clips for scoring (`footage/synth`) and folders for training (`data/synth/train`) come from different footage and are kept apart.
