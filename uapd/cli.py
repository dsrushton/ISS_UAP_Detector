"""Command line entry point: ``uapd``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from uapd.config import Config, ConfigError
from uapd.eval.headless import FRAME_MODES, dumps_report, run_eval, write_report
from uapd.pipeline import PipelineError
from uapd.pipelines import PIPELINES, build_pipeline
from uapd.sources import SourceError, open_source

SECOND_HELP = (
    "a second region model, used for lens flares, sun, panels, total darkness and no feed; "
    "the first then supplies space, Earth and the station (core pipeline only)"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="uapd", description="ISS UAP Detector V2")
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser(
        "eval", help="run a pipeline over a video file or frame folder, with no display"
    )
    ev.add_argument("source", help="video file or folder of image frames")
    ev.add_argument(
        "--pipeline",
        default="core",
        choices=sorted(PIPELINES),
        help="pipeline to run (default: core, the V2 pipeline; legacy-v1 is the V1 baseline)",
    )
    ev.add_argument("--out", help="write the JSON report here (default: print to stdout)")
    ev.add_argument("--max-frames", type=int, help="stop after this many frames")
    ev.add_argument(
        "--frames",
        dest="frame_mode",
        default="detections",
        choices=FRAME_MODES,
        help="which frames to list individually: those with detections (default), "
        "those with any candidate including rejected ones, or all",
    )
    ev.add_argument("--weights", default="best_map_model.pth", help="path to the RCNN weights file")
    ev.add_argument("--second-weights", help=SECOND_HELP)
    ev.add_argument("--profile", help="TOML profile to apply over the defaults (core only)")
    ev.add_argument(
        "--rcnn-cycle",
        type=int,
        help="override V1's RCNN_DETECTION_CYCLE, frames between runs (legacy-v1 only)",
    )

    run = sub.add_parser(
        "run", help="run the live app: window, recording and restream, with V2 detection"
    )
    run.add_argument(
        "source", nargs="?", help="video file or YouTube URL (default: the live feed in the config)"
    )
    run.add_argument(
        "--weights", default="best_map_model.pth", help="path to the RCNN weights file"
    )
    run.add_argument("--second-weights", help=SECOND_HELP)
    run.add_argument("--profile", help="TOML profile to apply over the defaults")
    run.add_argument(
        "--restream",
        action="store_true",
        help="start the YouTube restream with the first frame, as pressing s would",
    )

    tr = sub.add_parser(
        "train", help="train a region model on labelled frames; writes a run folder"
    )
    tr.add_argument(
        "--data",
        action="append",
        default=[],
        metavar="FOLDER",
        help="folder of labelled frames, or a folder to search for them (repeatable)",
    )
    tr.add_argument("--config", help="TOML file of training settings")
    tr.add_argument(
        "--kind",
        help="which trainer: rcnn-boxes (boxes, the default), yolo-seg (outlines), yolo-boxes "
        "or pixel-seg (space, Earth and station pixel by pixel)",
    )
    tr.add_argument("--out", default="models", help="where run folders go (default: models)")
    tr.add_argument("--epochs", type=int)
    tr.add_argument("--batch-size", type=int)
    tr.add_argument("--lr", type=float, help="learning rate")
    tr.add_argument("--init", help="coco, none, or a weights file to continue from")
    tr.add_argument("--val-fraction", type=float)
    tr.add_argument(
        "--patience",
        type=int,
        help="stop when the validation score has not improved for this many epochs (0 = never)",
    )
    tr.add_argument(
        "--baseline", help="weights to score on the same validation images, for comparison"
    )
    tr.add_argument("--device", help="cuda or cpu (default: cuda when available)")
    tr.add_argument(
        "--check", action="store_true", help="report what would be trained on, then stop"
    )
    tr.add_argument(
        "--progress-json", action="store_true", help="also print progress events as JSON lines"
    )

    mk = sub.add_parser(
        "masks",
        help="outline labelled boxes with a mask model; writes a copy of the folders "
        "with labels.json and a contact sheet each",
    )
    mk.add_argument(
        "--data",
        action="append",
        default=[],
        metavar="FOLDER",
        help="folder of labelled frames, or a folder to search for them (repeatable)",
    )
    mk.add_argument("--out", required=True, help="where the outlined copies go")
    mk.add_argument(
        "--classes", nargs="+", metavar="NAME", help="classes to outline (default: space earth iss)"
    )
    mk.add_argument("--model", help="mask model weights (default: sam2.1_b.pt)")
    mk.add_argument("--device", help="cuda or cpu (default: cuda when available)")
    mk.add_argument("--limit", type=int, help="only the first N images of each folder, for a trial")
    mk.add_argument("--force", action="store_true", help="redo folders that are already done")
    mk.add_argument(
        "--fix-space",
        action="store_true",
        help="do not run the mask model; redo its space outlines in the outlined copies so "
        "that space is dark sky, then the station by elimination",
    )
    mk.add_argument(
        "--eliminate",
        metavar="NAME",
        help="do not run the mask model; redo this class in the outlined copies as its boxes "
        "less the space and earth outlines (use: --eliminate iss)",
    )

    co = sub.add_parser(
        "collect",
        help="save short chunks of the feed at intervals, for labelling (runs no model)",
    )
    co.add_argument(
        "source", nargs="?", help="YouTube URL or video file (default: the live feed in the config)"
    )
    co.add_argument(
        "--out", default="data/collected", help="where chunks go (default: data/collected)"
    )
    co.add_argument(
        "--chunk-seconds", type=float, default=5.0, help="length of a chunk (default: 5)"
    )
    co.add_argument(
        "--every-seconds", type=float, default=60.0, help="one chunk this often (default: 60)"
    )
    co.add_argument("--max-chunks", type=int, help="stop after this many chunks")
    co.add_argument("--profile", help="TOML profile to apply over the defaults (for the feed URL)")
    co.add_argument(
        "--progress-json", action="store_true", help="also print progress events as JSON lines"
    )

    pl = sub.add_parser(
        "prelabel",
        help="give a folder of stills its first labels from a region model, to be corrected",
    )
    pl.add_argument("folder", help="a folder of stills made in Relabel (it has a labels.json)")
    pl.add_argument("--weights", default="best_map_model.pth", help="region model weights")
    pl.add_argument("--second-weights", help=SECOND_HELP)
    pl.add_argument("--profile", help="TOML profile to apply over the defaults")
    pl.add_argument(
        "--frame",
        action="append",
        metavar="NAME",
        help="label only this frame of the folder (an image file name); may be repeated",
    )
    pl.add_argument(
        "--threshold",
        action="append",
        default=[],
        metavar="CLASS=VALUE",
        help="score threshold of a class for this pass, e.g. iss=0.2 (lower finds more); "
        "may be repeated. The rest are the model's own (uapd/regions/thresholds.py)",
    )

    ex = sub.add_parser(
        "extend-stills",
        help="add the rest of its chunk to a folder of stills, labelled from the still "
        "(the folder becomes a draft again until it is checked)",
    )
    ex.add_argument(
        "folders",
        nargs="+",
        metavar="FOLDER",
        help="a folder of stills made in Relabel, or a folder to search for them",
    )

    app = sub.add_parser("app", help="open the point-and-click app")
    app.add_argument(
        "--pilot",
        action="store_true",
        help="also let 'uapd pilot' work the window (a socket only this user can open)",
    )

    pi = sub.add_parser(
        "pilot",
        help="work a running 'uapd app --pilot' as a person would: look, click, slide",
        description="Actions: see, state, picture, look, wait, raise, point, click, drag, "
        "slide, select, choose, type, key, dismiss. A target is the name 'see' lists, kind:name or "
        "part of a name.",
    )
    pi.add_argument("action")
    pi.add_argument("target", nargs="?", help="what to act on (for key: the key name)")
    pi.add_argument("value", nargs="?", help="the value to slide to, choose, select or type")
    pi.add_argument("--image", help="a point x,y of the picture's image (drag: x1,y1,x2,y2)")
    pi.add_argument("--at", help="a point within the widget as fractions fx,fy")
    pi.add_argument("--button", type=int, default=1, help="mouse button (3 = right-click)")
    pi.add_argument("--shift", action="store_true", help="hold shift (key)")
    pi.add_argument("--enter", action="store_true", help="press Return after typing")
    pi.add_argument("--all", action="store_true", help="see: list the fixed hint texts too")
    pi.add_argument("--out", help="picture, look: the file to write")
    pi.add_argument("--window", help="look: part of the title of another window to capture")
    pi.add_argument("--job", action="store_true", help="wait: also for the page's job to end")
    pi.add_argument("--no-wait", action="store_true", help="do not wait for the page to finish")
    pi.add_argument("--timeout", type=float, default=180.0, help="seconds to wait for the page")

    sy = sub.add_parser(
        "synth",
        help="plant synthetic objects into footage, and score a report against them",
        description="clip: a video with objects planted and <out>.truth.json beside it, to "
        "run 'uapd eval --frames all' on. frames: a copy of a folder of labelled "
        "frames with objects planted in its space, labels unchanged, left as a draft. "
        "score: how many planted objects an eval report found.",
    )
    sy.add_argument("what", choices=("clip", "frames", "score"))
    sy.add_argument("source", help="clip: a video; frames: a label folder; score: an eval report")
    sy.add_argument("truth", nargs="?", help="score: the truth file of the planted clip")
    sy.add_argument(
        "--out", help="clip: the video to write; frames: the folder; score: a JSON file"
    )
    sy.add_argument("--objects", type=int, help="how many to plant (clip 12, frames 6)")
    sy.add_argument(
        "--objects-file",
        help="clip: plant exactly the objects of this JSON file, in place of random ones",
    )
    sy.add_argument("--seed", type=int, default=1, help="makes the same objects again")
    sy.add_argument("--max-frames", type=int, help="clip: use only this many frames")
    sy.add_argument("--start-frame", type=int, default=0, help="clip: start this far in")
    sy.add_argument(
        "--weights",
        help="clip: plant only in the sky this region model has the detector search "
        "(on night footage dark Earth and station are otherwise taken for sky)",
    )
    sy.add_argument("--second-weights", help="clip: the second region model, as for 'uapd run'")

    tu = sub.add_parser(
        "tune",
        help="try brightness settings against planted clips; writes a challenger profile",
        description="Runs the core pipeline over clips made by 'uapd synth clip' once per "
        "setting of the brightness gates and keeps a setting only when it finds more planted "
        "objects without making more tracks of other things.",
    )
    tu.add_argument("clips", nargs="+", help="planted clips (their .truth.json beside them)")
    tu.add_argument("--weights", default="best_map_model.pth")
    tu.add_argument("--second-weights")
    tu.add_argument("--profile", help="TOML profile to start from")
    tu.add_argument("--allow-other", type=int, default=0, help="extra tracks of other things")
    tu.add_argument("--out", help="write the full result (JSON) here")
    tu.add_argument("--write-profile", help="write the chosen settings as a TOML profile here")

    cfg = sub.add_parser("config", help="print the effective V2 configuration as JSON")
    cfg.add_argument("--profile", help="TOML profile to apply over the defaults")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "eval":
            return _cmd_eval(args)
        if args.command == "config":
            return _cmd_config(args)
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "train":
            return _cmd_train(args)
        if args.command == "masks":
            return _cmd_masks(args)
        if args.command == "collect":
            return _cmd_collect(args)
        if args.command == "prelabel":
            return _cmd_prelabel(args)
        if args.command == "extend-stills":
            return _cmd_extend_stills(args)
        if args.command == "app":
            from uapd.app import main as app_main

            return app_main(pilot=args.pilot)
        if args.command == "tune":
            return _cmd_tune(args)
        if args.command == "synth":
            return _cmd_synth(args)
        if args.command == "pilot":
            return _cmd_pilot(args)
    except (PipelineError, SourceError, ConfigError, ValueError, RuntimeError) as exc:
        print(f"uapd: error: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_tune(args: argparse.Namespace) -> int:
    from uapd.eval.tune import profile_text, tune
    from uapd.pipelines.core import build_core_pipeline

    config = Config.load(args.profile) if args.profile else Config()
    model = build_core_pipeline(
        weights=args.weights, config=config, second_weights=args.second_weights
    ).region_model
    result = tune(args.clips, model, config, allow_other=args.allow_other)
    best, start = result["best"], result["start"]
    print(
        f"Start: {start['objects_found']} of {start['objects']} objects, "
        f"{start['other_tracks']} other tracks. Best: {best['objects_found']} of "
        f"{best['objects']}, {best['other_tracks']} other tracks, with {best['settings']}"
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=1, default=str)
    if args.write_profile:
        Path(args.write_profile).write_text(profile_text(result), encoding="utf-8")
        print(f"Profile: {args.write_profile}")
    return 0


def _searched_sky(weights: str, second_weights: str | None):
    """For the planter: the sky a detector with these region models searches.

    Returns a function from a full frame and its index to a mask of the frame,
    what to record about it, and the model to close afterwards. The regions are
    found again every ``regions.cycle_frames`` frames, as the detector does.
    """
    import numpy as np

    from uapd.candidates import build_search_area
    from uapd.pipelines.core import NOT_SPACE, build_core_pipeline

    config = Config()
    pipeline = build_core_pipeline(weights, config, second_weights=second_weights)
    model, crop, every = pipeline.region_model, config.frame, config.regions.cycle_frames
    kept: dict[str, Any] = {"at": None, "mask": None}

    def searched(frame: np.ndarray, index: int) -> np.ndarray:
        due = kept["at"] is None or not 0 <= index - kept["at"] < every
        if due or kept["mask"].shape != frame.shape[:2]:
            cropped = frame[:, crop.crop_left : frame.shape[1] - crop.crop_right]
            regions = model.detect(np.ascontiguousarray(cropped))
            space = [r for r in regions if r.label == "space"]
            area = build_search_area(
                cropped.shape[:2],
                [r.box for r in space if not r.outline],
                [r.outline for r in space if r.outline],
                [r.outline for r in regions if r.label in NOT_SPACE and r.outline],
            )
            mask = np.zeros(frame.shape[:2], np.uint8)
            mask[:, crop.crop_left : frame.shape[1] - crop.crop_right] = area.mask
            kept["at"], kept["mask"] = index, mask
        return kept["mask"]

    return searched, {"region_model": model.describe(), "every_frames": every}, pipeline


def _cmd_synth(args: argparse.Namespace) -> int:
    from uapd import synth

    if args.what == "score":
        if not args.truth:
            raise ValueError("score needs the report and the truth file")
        with open(args.source, encoding="utf-8") as fh:
            report = json.load(fh)
        with open(args.truth, encoding="utf-8") as fh:
            truth = json.load(fh)
        result = synth.score(report, truth)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(result, fh, indent=1)
        shown = {k: v for k, v in result.items() if k != "per_object"}
        print(json.dumps(shown, indent=1))
        return 0
    if not args.out:
        raise ValueError("--out is needed: where to write the planted " + args.what)
    if args.what == "clip":
        searched, searched_by, model = None, None, None
        if args.weights:
            searched, searched_by, model = _searched_sky(args.weights, args.second_weights)
        done = synth.plant_clip(
            args.source,
            args.out,
            count=args.objects or 12,
            seed=args.seed,
            max_frames=args.max_frames,
            first_frame=args.start_frame,
            crop=(Config().frame.crop_left, Config().frame.crop_right),
            objects=synth.objects_from_file(args.objects_file) if args.objects_file else None,
            searched=searched,
            searched_by=searched_by,
        )
        if model is not None:
            model.close()
        print(
            f"Planted {done['objects']} objects in {done['frames']} frames: {done['clip']}\n"
            f"Truth: {done['truth']}"
        )
    else:
        done = synth.plant_folder(args.source, args.out, count=args.objects or 6, seed=args.seed)
        print(
            f"Planted {done['objects']} objects in {done['frames']} labelled frames: "
            f"{done['folder']}\nThe folder is a draft: look through it in Relabel and mark it ok "
            "before training on it."
        )
    return 0


def _cmd_pilot(args: argparse.Namespace) -> int:
    from uapd.app.pilot import send

    request: dict = {"action": args.action, "wait": not args.no_wait, "timeout": args.timeout}
    for name in ("target", "value", "out", "window"):
        if getattr(args, name) is not None:
            request[name] = getattr(args, name)
    for name in ("image", "at"):
        if getattr(args, name):
            request[name] = [float(part) for part in getattr(args, name).split(",")]
    request.update(
        button=args.button, shift=args.shift, enter=args.enter, all=args.all, job=args.job
    )
    answer = send(request, timeout=args.timeout + 60)
    print(json.dumps(answer, indent=1))
    return 0 if answer.get("ok") else 1


def _cmd_eval(args: argparse.Namespace) -> int:
    source = open_source(args.source)
    options = {}
    if args.pipeline == "legacy-v1":
        if args.profile:
            raise ValueError("--profile applies to the core pipeline; V1 reads SOD_Constants.py")
        options = {"weights": args.weights, "rcnn_cycle": args.rcnn_cycle}
    elif args.pipeline == "core":
        if args.rcnn_cycle is not None:
            raise ValueError(
                "--rcnn-cycle applies to legacy-v1; set regions.cycle_frames in a profile"
            )
        config = Config.load(args.profile) if args.profile else Config()
        options = {
            "weights": args.weights,
            "config": config,
            "second_weights": args.second_weights,
        }
    pipeline = build_pipeline(args.pipeline, **options)
    try:
        report = run_eval(pipeline, source, max_frames=args.max_frames, frame_mode=args.frame_mode)
    finally:
        pipeline.close()

    if args.out:
        write_report(report, args.out)
        summary = report["summary"]
        print(
            f"{summary['frames']} frames, {summary['detections']} detections on "
            f"{summary['frames_with_detections']} frames, {summary['transients']} transients, "
            f"{summary['rejected']} rejected candidates -> {args.out}",
            file=sys.stderr,
        )
    else:
        print(dumps_report(report))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from uapd.runtime.live import run_live

    config = Config.load(args.profile) if args.profile else Config()
    try:
        run_live(config, args.weights, args.source, args.second_weights, restream=args.restream)
    except KeyboardInterrupt:
        pass
    # The legacy restream leaves threads running that keep the process alive after
    # everything has been cleaned up, so end the process here.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _cmd_train(args: argparse.Namespace) -> int:
    from uapd.train import Reporter, run_training
    from uapd.train.config import TrainConfig
    from uapd.train.data import format_report, plan_data

    config = TrainConfig.load(args.config) if args.config else TrainConfig()
    flags = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "init": args.init,
        "val_fraction": args.val_fraction,
        "patience": args.patience,
        "kind": args.kind,
    }
    config = config.replace(**{k: v for k, v in flags.items() if v is not None})
    if not args.data:
        raise ValueError("give at least one --data folder")

    reporter = Reporter(machine=args.progress_json)
    if args.check:
        plan = plan_data(args.data, config)
        reporter.log(format_report(plan.report))
        reporter.event("check", **plan.report)
        return 0
    try:
        run_training(
            config, args.data, args.out, reporter, device=args.device, baseline=args.baseline
        )
    except KeyboardInterrupt:
        reporter.log("Stopped. The run folder keeps the epochs that finished.")
        return 130
    return 0


def _cmd_masks(args: argparse.Namespace) -> int:
    from uapd.labels import automask
    from uapd.train.data import resolve_folders

    if not args.data:
        raise ValueError("give at least one --data folder")
    if args.fix_space:
        import cv2

        folders = resolve_folders(args.data)
        review = Path(args.out) / automask.REVIEW_FOLDER
        review.mkdir(parents=True, exist_ok=True)
        for source, target in automask.output_folders(folders, Path(args.out)):
            count, sheet = automask.fix_space_folder(target, source, review_frames=12)
            if sheet:
                name = "__".join(target.relative_to(Path(args.out).resolve()).parts) + ".jpg"
                cv2.imwrite(str(review / name), automask.contact_sheet(sheet))
            print(f"{target}: space redone in {count} images", flush=True)
        return 0
    if args.eliminate:
        import cv2

        folders = resolve_folders(args.data)
        review = Path(args.out) / automask.REVIEW_FOLDER
        review.mkdir(parents=True, exist_ok=True)
        for source, target in automask.output_folders(folders, Path(args.out)):
            count, sheet = automask.eliminate_folder(
                target, source, target=args.eliminate, review_frames=12
            )
            if sheet:
                name = "__".join(target.relative_to(Path(args.out).resolve()).parts) + ".jpg"
                cv2.imwrite(str(review / name), automask.contact_sheet(sheet))
            print(f"{target}: {args.eliminate} redone by elimination in {count} images", flush=True)
        return 0
    settings = automask.MaskSettings()
    if args.classes:
        settings = automask.MaskSettings(mask_classes=tuple(args.classes))
    model = args.model or automask.DEFAULT_MODEL
    results = automask.build_masks(
        resolve_folders(args.data),
        args.out,
        automask.sam_masker(model, args.device),
        settings,
        source=f"model:{model}",
        force=args.force,
        limit=args.limit,
    )
    totals = automask.summary(results)
    print(
        f"\n{totals['images']} images in {totals['folders']} folders: {totals['outlined']} boxes "
        f"outlined, {totals['kept_boxes']} left as boxes. "
        f"Contact sheets: {args.out}/{automask.REVIEW_FOLDER}"
    )
    return 0


def _cmd_collect(args: argparse.Namespace) -> int:
    from uapd.runtime.collect import CollectSettings, run_collect

    config = Config.load(args.profile) if args.profile else Config()
    settings = CollectSettings(
        source=args.source or config.source.live_url,
        out=Path(args.out),
        chunk_seconds=args.chunk_seconds,
        every_seconds=args.every_seconds,
        max_chunks=args.max_chunks,
    )
    run_collect(settings, machine=args.progress_json)
    return 0


def _cmd_prelabel(args: argparse.Namespace) -> int:
    from uapd.labels import LabelError
    from uapd.labels.prelabel import SOURCE_MODEL, prelabel_folder
    from uapd.regions import load_region_model

    config = Config.load(args.profile) if args.profile else Config()
    model = load_region_model(args.weights, config.regions)
    if args.second_weights:
        from uapd.regions.combined import CombinedRegionModel

        model = CombinedRegionModel(model, load_region_model(args.second_weights, config.regions))
    # Labelling takes everything above the thresholds: max_boxes is the detector's limit.
    model.max_boxes = None
    known = model.thresholds()
    chosen: dict[str, float] = {}
    for item in args.threshold:
        name, _, value = item.partition("=")
        if name not in known:
            model.close()
            raise ValueError(f"--threshold {item}: no class {name!r}; there are {', '.join(known)}")
        chosen[name] = float(value)
    model.set_thresholds(chosen)
    described = model.describe()
    parts = [described.get("first", described), described.get("second")]
    hashes = "+".join(str(d.get("weights_sha256", "?"))[:12] for d in parts if d)
    try:
        counts = prelabel_folder(
            args.folder, model.detect, source=f"{SOURCE_MODEL}:{hashes}", only=args.frame
        )
    except LabelError as exc:
        raise ValueError(str(exc)) from exc
    finally:
        model.close()
    listed = ", ".join(f"{n} {name}" for name, n in sorted(counts.items())) or "nothing found"
    where = ", ".join(args.frame) if args.frame else args.folder
    print(f"{where}: {listed}. These are the model's guesses; correct them in Relabel.")
    return 0


def _cmd_extend_stills(args: argparse.Namespace) -> int:
    from collections import Counter
    from pathlib import Path

    from uapd.labels import LabelError
    from uapd.labels.follow import extend_still
    from uapd.labels.stills import STILL_FILE

    folders: list[Path] = []
    for given in args.folders:
        root = Path(given)
        found = (
            [root]
            if (root / STILL_FILE).is_file()
            else sorted(p.parent for p in root.glob(f"*/{STILL_FILE}"))
        )
        if not found:
            raise ValueError(f"no folder of stills in {given}")
        folders.extend(f for f in found if f not in folders)
    for folder in folders:
        try:
            summary = extend_still(folder)
        except LabelError as exc:
            raise ValueError(str(exc)) from exc
        line = f"{folder}: {summary['frames_added']} frames added"
        if summary["left_out"]:
            reasons = Counter(item["reason"].split(" (")[0] for item in summary["left_out"])
            line += (
                f", {summary['frames_left_out']} left out ("
                + "; ".join(f"{n}: {reason}" for reason, n in reasons.most_common())
                + ")"
            )
        print(line)
    print("The new labels are unchecked: each folder is a draft until marked ok in Relabel.")
    return 0


def _cmd_config(args: argparse.Namespace) -> int:
    config = Config.load(args.profile) if args.profile else Config()
    print(json.dumps({"fingerprint": config.fingerprint(), **config.to_dict()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
