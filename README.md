# ISS UAP Detector

Watches the International Space Station's live video feed for small bright objects against the black of space, and records the ones it cannot explain.

Almost everything that shows up in that sky has an ordinary cause: lens flares, ice and debris, the edge of a solar panel, noise from the camera itself. So the detector is built as a rejector rather than a finder. It learns what the ordinary things look like, sets them aside, and saves what is left for a person to review.

The aim is a detector that improves itself: every capture a person reviews becomes a labelled example, the examples train better models, and a better model means fewer false captures the next time round. Each step of that loop works today, with a person starting each one, so it is close. Closing the loop so that it runs on its own is what version 2 is building towards, and there is more to come.

![A planted test object tracked through sunrise haze](docs/demo/sunrise_planted.gif)

*A test, not a real sighting: the small grey object drifting down beside the sun was painted into a recorded clip to check that the detector follows it. More on this clip [below](#about-the-demo-clip).*

## Why this project

I started this to settle a question. Now and then small bright objects appear beside the station on the live feed, and I wanted to know what they were.

Training the models answered it. To teach a model what to ignore, I had to label thousands of frames, and in doing so I learned that the objects I had been wondering about were secondary lens flares: reflections of the sun inside the camera's lens. With those explained, I don't expect this detector to capture a UFO, and I'm not sure that hunt is where I want to spend the computing time of running it around the clock.

What makes it worth building anyway is the problem itself. Finding something rare, that you have no examples of, in a stream where nearly every alert is false, is the same hard problem a self-driving car or any watching camera faces. The ISS feed is a free, always-on, moderately hard case of it.

The goal is to take what I learn here to a camera I control, such as one on a turret, where the camera's own quirks are known and it can look again to confirm.

## How it works

1. **Read the scene.** A region model marks out space, the Earth, the station, the sun and lens flares on each frame. Only space is searched.
2. **Find candidates.** Anything small and bright on dark sky is measured at full resolution. Every candidate that is turned away is recorded with the reason, so nothing is dropped silently.
3. **Follow them over time.** Candidates are linked from frame to frame into tracks. A track has to last three frames before it counts, which removes one-frame flashes such as cosmic ray hits on the sensor.
4. **Capture.** A confirmed track starts a recording: a video clip, stills and a data file listing what was measured and the settings in force.
5. **Review and retrain.** Captures are reviewed and labelled in the app, and the labels are used to train better models. A newly trained model is only a challenger: it replaces the one in use only if it rejects more known junk without losing planted test objects like the one above.

## What's included

- **`uapd app`**, a point-and-click window with three pages:
  - *Detect / Broadcast* runs the detector on the live feed, with an optional restream to YouTube.
  - *Relabel* collects short clips of the feed, turns frames into stills to label, and reviews saved captures.
  - *Retrain* trains a region model on the labelled frames.
- **`uapd run`**, the live detector on its own, with a control panel for adjusting its settings while it runs.
- **`uapd eval`**, which runs the detector over a recorded clip with no window and writes everything it found, and everything it rejected, to a JSON report.
- **`uapd synth`**, which plants synthetic objects in recorded footage and scores how many the detector finds.
- **`uapd train`**, which trains a region model and saves it with a description of how it was made. Three kinds are supported: boxes (Faster R-CNN or YOLO), outlines (YOLO), and a per-pixel model.

## Getting started

You need Python 3.11 or later, [uv](https://docs.astral.sh/uv/), `ffmpeg` and `yt-dlp`. An NVIDIA GPU is strongly recommended for live use.

```bash
uv venv && uv pip install -e '.[torch,dev]'
pytest
```

The region model's weights, `best_map_model.pth`, are not in the repository. [Download them](https://drive.google.com/file/d/13C2r1YmuHA-NZSbe8CKWmUgwFjo3502_/view?usp=sharing) and put the file in the repo root.

Run these from the repo root:

```bash
# The app
uapd app

# The live detector on its own (q quits)
uapd run

# The detector on a recorded clip, with a report of what it found
uapd eval path/to/clip.mp4 --weights best_map_model.pth --out reports/clip.json

# Train a region model on labelled frames
uapd train --data path/to/labelled/frames --baseline best_map_model.pth
```

## About the demo clip

The object in the clip above is about 17 by 14 pixels and less than half as bright as white. It was planted in a recorded sunrise and drifts through the haze beside the sun for six seconds. The detector boxed it in red on 358 of its 360 frames.

The left half of the picture is the detector's view of the sky it is searching: red is a confirmed object, green is something it looked at and dropped. The right half is the camera frame with the region model's outlines and boxes drawn on it.

Two caveats, so the clip does not claim more than it shows:

- **The settings were raised for it.** Sky this hazy is normally too bright to be searched, so two brightness limits were lifted (`dark_region_threshold` from 10 to 22, `max_bg_brightness` from 18 to 30).
- **It contains a mistake.** With those limits a false red box flickers in the bottom right corner.

An earlier test planted a 6-pixel dot on a dark sky for two seconds. The detector confirmed it on the third frame it appeared. Here it is, enlarged four times:

![Close-up of the planted test dot](docs/demo/test_dot_zoom.gif)

- [Full clip of the dot test (MP4)](docs/demo/test_dot.mp4)
- [Still frame](docs/demo/test_dot.jpg)
- [The data file saved with that recording](docs/demo/test_dot.json)

## Status

Version 2.0 is in active development. Detection, tracking, capture, labelling and training all work. The current effort is cutting false captures, mainly from camera noise on the night side, without losing real objects.

What is not automatic yet is the self-improving loop: reviewing captures, retraining and deciding whether a new model is better are each started by hand.

- [docs/V2_PLAN.md](docs/V2_PLAN.md) has the design, the milestones and the open decisions.
- [CLAUDE.md](CLAUDE.md) is the working brief for anyone, human or AI assistant, changing the code: where each part lives, the conventions, and the full list of commands.

## Version 1

The first version (SpaceObjectDetector 1.1), with its own README and screenshots, is on the [`legacy-v1`](https://github.com/dsrushton/ISS_UAP_Detector/tree/legacy-v1) branch.
