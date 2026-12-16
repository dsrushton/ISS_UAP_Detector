# The live app

`uapd run` is the detector running on the feed (or on a clip) in a window, with recording and an optional restream to YouTube. This file covers what is specific to it. How objects are found is in [DETECTION.md](DETECTION.md).

Code: `uapd/runtime/live.py` (the app), `uapd/runtime/panel.py` (the control panel), `uapd/runtime/rawclips.py`, `uapd/runtime/collect.py`, and the V1 window, recorder and restream it still uses in `legacy/`.

## Keys

| Key | What it does |
|---|---|
| q | Quit |
| s | Start or stop the YouTube restream |
| t | Start the tests; during a test, go to the next one |
| Enter | Leave the tests and go back to the feed |
| F8 | Hold the first test frame on screen (also a box in the control panel) |

## The control panel

A small floating window that opens beside the detector. It has three parts.

**1. Sensitivity.** One slider for each thing a region model can recognise (space, Earth, lens flare and so on). Higher finds more.

- Moving a slider saves the value in a file beside the model's weights (`best.thresholds.json`), the same file the Detect page's sliders write.
- The running detector re-reads that file every second, so a change takes effect almost at once.

**2. What counts as an object.** Number fields and tick boxes that decide which bright things in the sky are accepted.

- The numbers: smallest size, smallest area, how much brighter than its surroundings, least and most brightness, how bright the sky just around it may be, how dark sky must be to be searched, distance from the top edge, and the two sky-noise numbers.
- The tick boxes: filter lens flares, reject sky noise, reject fixed spots.
- The lens-flare line ends in a number: that many flares or more in a frame stop detection (5 unless a profile says otherwise; 0 means flares never stop it). While it holds, the left picture says "Detection paused" and the count.
- One more row decides when darkness stops detection: a tick box and a percentage. Ticked, detection stops when a "total darkness" region covers more than that share of the picture. Unticked, darkness never stops it.

Changes in this part are used from the next frame, but they are **not saved anywhere**. Closing the detector loses them. To keep a setting, put it in a profile (a `.toml` file) and name that in the Detect page's profile field. So that a capture can always be explained, each event file lists the values in force under `candidate_settings`.

**3. Test.** A box (also F8) that holds the first test frame on screen.

For someone changing the code: the control panel hands changes to the detector through `PanelLink.settings`, and `CorePipeline.set_candidates` applies them. `regions.darkness_area_threshold` and `regions.max_lens_flares` are the two region settings it accepts; everything else it takes is a candidate setting. The window is asked to float (Hyprland). The pilot (`uapd pilot`) cannot reach the control panel, because it lives in the detector's process, not the app's.

## The tests

T plays test material in the feed's place, frame for frame, so the detector can be watched on something with a known answer. The tests, in order:

1. `footage/synth/test_drift.mp4`: planted objects drifting across recorded footage (`Config.source.test_clip`; made from `profiles/test-drift.objects.json`).
2. `footage/synth/test_noise_quiet.mp4`: 15 seconds of capture 01256, a quiet night sky where the camera's hot pixels show. Nothing in it should be tracked (`test_clip_quiet`).
3. `footage/synth/test_noise_noisy.mp4`: captures 00367 and 00368, a noisy sky with one real object, which should be the only track (`test_clip_noisy`).
4. The legacy test frames.

- T during a test goes to the next one; after the frames it starts again at the first (`next_test_index`). A clip that plays to its end gives way to the next. Enter goes back to the feed.
- Clips that are not on disk are skipped. The noise clips are cut from raw clips with `ffmpeg -c copy`; like all of `footage/`, they are not in the repo.
- **Nothing is saved for test material.** What is found is drawn and reported ("Track N confirmed") but starts no recording, still or event file (`nothing_saved`). A recording of the feed in progress is stopped when a test begins.
- An event of the feed whose lead-in frames were test material says so under `test_clip`.

## What a capture saves

- A video in `Detections/AVI/NNNNN.avi`, stills `NNNNN-1.jpg`, `NNNNN-2.jpg`, and an event file `NNNNN.json` (`uapd/events.py`).
- **Raw clips** (`runtime/rawclips.py`): the feed's own frames of the capture with nothing drawn on them, written as `<time>-capture<number>.mp4` with a data file into the collector's chunks folder (`capture.raw_clips_dir`), so false captures can be labelled from the Collected tab. Not written for test material. Deleted along with a capture that started on the no-feed card (`capture.nofeed_discard_seconds`).

### Capture numbers

Handled by the legacy recorder (`legacy/SOD_Video.py`).

- A run starts one past the highest `NNNNN.avi` on disk. It never fills a gap and never gives out a number that is on disk.
- A capture deleted for starting on the no-feed card gives its number back (`release_video_number`), so the next capture takes it and the numbers stay in order.
- Stills from before 14 December 2026 have letters (`NNNNN-a.jpg`) instead of numbers.

## The YouTube broadcast

`legacy/SOD_Stream.py`.

- The broadcast stops at 11:59 and a new one starts at 12:00, morning and night, by the computer's clock (`STREAM_STOP_TIMES`, `STREAM_RESUME_TIMES`). Detection and recording carry on through the minute off.
- Stopping the stream by hand in that minute calls off the start at 12:00.
- `ENABLE_STREAM_CYCLING` in `youtube_config.py` turns this on and off. `STREAM_CYCLE_SECONDS` and `RESTART_DELAY_SECONDS` in that file are no longer used.

## The collector

`uapd collect` (`runtime/collect.py`) saves a few seconds of the feed every so often into `data/collected/chunks`, copied without re-encoding (ffmpeg), for labelling. It runs no model.

## The feed's frames

The feed is 30 fps camera footage sent at 60 fps, so each camera frame arrives twice. Do not rely on that:

- The copies are not identical. A line along the top edge changes every frame, and below it a copy still differs from its original by encoding noise (hundreds of pixels by more than 12 of 255).
- The feed is not always doubled. In some collected chunks every frame is new.

The detector works on every frame. Evaluating every second frame was built and removed on 11 December 2026 because it lost planted objects (`docs/V2_PLAN.md` section 13).

## Performance report

`uapd/timing.py` tallies what took how long: each frame, its candidate search, each run of each region model. The live app writes it to `logs/perf_*.log`, and an eval report carries it under `run.timings_ms`. The live report also splits a frame's work by what the region models were doing at the time: none running, one running in the background, or run inside the frame.
