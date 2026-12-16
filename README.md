# ISS UAP Detector

## V2.0 (in progress, on `main`)

V2 rebuilds the detector as a self-improving system: detections become reviewable events, reviews become a labelled stockpile of prosaic look-alikes, and retrained filters are promoted only when they pass an evaluation gate. The plan is in [docs/V2_PLAN.md](docs/V2_PLAN.md).

What exists so far (milestones M0 and M1):

- `uapd/` package with a typed config object and a pipeline interface
- `uapd eval`, a headless harness that runs a pipeline over a video file or a folder of frames and writes detections and metrics to JSON
- An adapter that runs the V1 detector through the harness as the baseline
- The V2 core pipeline: the V1 region model, then a candidate generator that measures at full resolution and reports every rejected candidate with the gates it failed

- A temporal layer: detections are linked into tracks, and only a track seen on three frames counts, which drops one-frame flashes such as cosmic ray hits
- `uapd run`, the live app: V2 detection behind the existing window, recording and YouTube restream, writing a JSON data file beside each recording

- `uapd app`, a point-and-click window with three branches: Detect / Broadcast, Relabel captures (collect chunks of the live feed and label stills from them; a viewer for labelled frames and for saved captures, with review marks and verdicts) and Retrain
- `uapd train`, which trains the region model on labelled frames and saves each model with a manifest the detector reads

```bash
uv venv && uv pip install -e '.[torch,dev]'
pytest
# Point-and-click app (run from the repo root)
uapd app
# Train on labelled frames; the run goes to models/<date>-rcnn-boxes/
uapd train --data path/to/labelled/frames --baseline best_map_model.pth
# V2 live app (run from the repo root)
uapd run
# V2 core pipeline
uapd eval path/to/clip.mp4 --weights best_map_model.pth --out reports/clip.core.json
# V1 baseline on the same clip
uapd eval path/to/clip.mp4 --pipeline legacy-v1 --weights best_map_model.pth --out reports/clip.v1.json
```

### Demo: a planted test object

This is a test, not a real capture. A 6-pixel grey dot was painted into a recorded clip of the live feed, drifting to the right for two seconds, along with a flash lasting one camera frame. The live app (`uapd run`) ignored the flash as a transient, confirmed the dot on the third frame it was seen, boxed it in red and recorded it.

![Planted test dot being tracked](docs/demo/test_dot.gif)

The left half is the detector's view of the space region; the right half is the frame with the region model's boxes. The red box drops out briefly where the dot crosses a brighter patch and stops qualifying.

Zoomed in four times on the dot:

![Zoom on the planted test dot](docs/demo/test_dot_zoom.gif)

- [Full clip (MP4)](docs/demo/test_dot.mp4)
- [Still frame](docs/demo/test_dot.jpg)
- [The data file saved with the recording](docs/demo/test_dot.json)

## V1 (SpaceObjectDetector 1.1)

The V1 application now lives in `legacy/`, with the July 2026 fixes applied (objects down to about 5 px are no longer discarded, the lens-flare guard works, saved metrics match what gated the detection). The unpatched original is on the `legacy-v1` branch (tag `v1.0`), which is `main` as it was before V2 took its place on 15 December 2026. Run it from the repo root:

```bash
pip install -r legacy/requirements.txt
python legacy/SOD_Main.py
```

Download the RCNN model @ https://drive.google.com/file/d/13C2r1YmuHA-NZSbe8CKWmUgwFjo3502_/view?usp=sharing

 Vastly Improved ISS Object Detector: a RCNN and 1st Principles Analysis
![Screenshot 2025-01-10 150613](https://github.com/user-attachments/assets/fea0244c-b467-4ff7-92d5-e0dfecedeaf4)

![image](https://github.com/user-attachments/assets/dfa0580f-f82e-4f63-a39a-5a5f61240a40)

![image](https://github.com/user-attachments/assets/a5eda90b-5f44-4629-84fc-01938401d295)

![image](https://github.com/user-attachments/assets/d1aa0a8e-957f-4c41-9b97-9dcf7d707bb5)

![image](https://github.com/user-attachments/assets/e631a7e3-1069-45e1-ba6c-e4435543c81b)

