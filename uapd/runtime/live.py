"""The live app: V2 detection behind the V1 window, recorder and YouTube restream.

The main loop, display, recording, capture and restream are the modules in
``legacy/``, used as they are. Only the detector is replaced: ``CoreDetector``
runs the V2 core pipeline and hands the legacy code results in the shape it
expects. A recording starts only for a confirmed track, so brief flashes no
longer trigger one. Each recording gets a data file beside it (``uapd.events``).

The detector works on every frame of the feed. The legacy performance report
says how many frames were evaluated and how long each region model takes
(``uapd.timing.report_lines``).

Run from the repository root; the legacy modules use paths relative to it.
"""

from __future__ import annotations

import contextlib
import functools
import queue
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from uapd import __version__
from uapd.config import Config
from uapd.eval.headless import _git_commit
from uapd.events import EventLog
from uapd.pipeline import STATE_DARK, STATE_FLARES, STATE_NOFEED, FrameResult, PipelineError
from uapd.pipelines.core import CorePipeline, build_core_pipeline
from uapd.runtime import rawclips
from uapd.runtime.rawclips import RawClips
from uapd.timing import report_lines

LEGACY_DIR = Path(__file__).resolve().parents[2] / "legacy"
# If the loop falls this far behind schedule, restart the schedule from now.
PACING_RESET_SECONDS = 0.5
# Frames between looks at the thresholds files (uapd.regions.thresholds): the Detect
# page's sliders reach a running detector within this many frames.
THRESHOLDS_CHECK_FRAMES = 10
# The last of the tests T steps through: the legacy test frames.
TEST_FRAMES = "the test frames"


def next_test_index(now: int | None, tests: int) -> int:
    """Which test T starts: the first when none is running, else the one after
    the one running, and after the last the first again."""
    return 0 if now is None else (now + 1) % tests
# Key in the legacy results' metadata for region outlines: (label, score, points).
REGION_OUTLINES = "region_outlines"
# Outlined classes drawn as a see-through fill with no line round them. Where two
# of these meet, lines would cross and double up; fills just sit side by side.
# Space keeps its line: it is where objects are looked for, so it stays untinted.
SHADED_CLASSES = ("earth", "iss")
SHADE_STRENGTH = 0.3  # 0 leaves the picture as it is, 1 paints the colour solid


def started_on_the_card(started: int, now: int, fps: float, seconds: float) -> bool:
    """Whether a capture that started on frame ``started`` began on the no-feed
    card, given that no feed was first seen on frame ``now``."""
    return seconds > 0 and fps > 0 and 0 <= now - started <= seconds * fps


def delete_capture(video_dir: str | Path, still_dir: str | Path, number: int) -> list[Path]:
    """Delete capture ``number``: its recording and its stills. Returns what went."""
    gone = []
    targets = [Path(video_dir) / f"{number:05d}.avi", *Path(still_dir).glob(f"{number:05d}-*.jpg")]
    for path in targets:
        try:
            path.unlink()
            gone.append(path)
        except FileNotFoundError:
            pass
    return gone


@contextlib.contextmanager
def nothing_saved(system: Any, off: bool):
    """While ``off``, the legacy loop inside has no recorder and no still writer:
    a detection is found, drawn and reported as ever, and nothing is written to
    disk for it. Used for test material, whose captures nobody wants kept."""
    if not off:
        yield
        return
    video, capture = system.video, system.capture
    if video is not None and video.recording:
        video.stop_recording()  # a capture of the feed ends where the test begins
        print("\nTest material: stopped the recording in progress")
    system.video = system.capture = None
    try:
        yield
    finally:
        system.video, system.capture = video, capture


class CoreDetector:
    """Stands in for V1's ``SpaceObjectDetector`` in the legacy main loop."""

    def __init__(self, pipeline_factory, results_class: type):
        self._pipeline_factory = pipeline_factory
        self._results_class = results_class
        self.pipeline: CorePipeline | None = None
        self.last_result: FrameResult | None = None
        self.transients = 0
        self._count = 0
        # Set to run the region model on the next frame, when the picture is about
        # to change to something else (a test clip starting or ending).
        self.refresh_next = False
        # While set, test frames are one still held on screen: the region model is
        # run when asked (refresh_next), not on every frame.
        self.holding_still = False
        # Changes of candidate settings from the control panel, applied before the
        # next frame; and who is told of each (the event log).
        self.settings: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
        self.on_settings: Any = None
        self.settings_made: dict[str, Any] = {}  # every change so far, latest value
        self._space_contours: tuple[Any, list] = (None, [])
        # Called with the new table when the thresholds change during a run.
        self.on_thresholds: Any = None

    # --- the interface the legacy main loop uses -------------------------------------

    def set_logger(self, logger: Any) -> None:
        # The legacy performance report asks for the detector's lines each time.
        if hasattr(logger, "extra_lines"):
            logger.extra_lines = self.performance_lines

    def performance_lines(self, seconds: float) -> list[str]:
        """What the detector did since the last report: frames evaluated, and how
        long the detection and each region model took."""
        if self.pipeline is None:
            return []
        return report_lines(self.pipeline.timings.take(), seconds)

    def initialize_model(self) -> bool:
        try:
            self.pipeline = self._pipeline_factory()
        except PipelineError as exc:
            print(f"Could not start the V2 pipeline: {exc}")
            return False
        info = self.pipeline.describe()
        print(f"V2 core pipeline ready (config {info['config_fingerprint']})")
        return True

    def process_frame(
        self,
        frame: np.ndarray,
        avoid_boxes: list | None = None,
        is_test_frame: bool = False,
        crop_left: int | None = None,
        crop_right: int | None = None,
    ):
        count = self._count
        self._count += 1
        if count % THRESHOLDS_CHECK_FRAMES == 0:
            self._check_thresholds()
        self._apply_settings()
        if is_test_frame or crop_left is None or crop_right is None:
            cropped = frame  # test frames arrive already cropped
        else:
            cropped = frame[:, crop_left : frame.shape[1] - crop_right]
        every_frame = is_test_frame and not self.holding_still
        refresh, self.refresh_next = every_frame or self.refresh_next, False
        result = self.pipeline.process_cropped(
            cropped, count, avoid_boxes=avoid_boxes or (), refresh_regions=refresh
        )
        self.last_result = result
        for track in result.ended_tracks:
            if not track.confirmed:
                self.transients += 1
                x, y, w, h = track.first_box
                print(
                    f"Transient ignored: {w}x{h} px at ({x}, {y}), "
                    f"seen on {track.frames_seen} frame(s)"
                )
        for track_id in result.confirmed_tracks:
            print(f"Track {track_id} confirmed")
        return self._to_legacy(result, count, is_test_frame)

    def cleanup(self) -> None:
        if self.pipeline is not None:
            self.pipeline.close()
            self.pipeline = None

    # ---------------------------------------------------------------------------------

    def _apply_settings(self) -> None:
        while True:
            try:
                changes = self.settings.get_nowait()
            except queue.Empty:
                return
            try:
                stored = self.pipeline.set_candidates(changes)
            except (PipelineError, TypeError, ValueError) as exc:
                print(f"Settings not changed: {exc}")
                continue
            self.settings_made.update(stored)
            print("Detection settings now: " + ", ".join(f"{k} {v}" for k, v in stored.items()))
            if self.on_settings is not None:
                self.on_settings(stored)

    def _check_thresholds(self) -> None:
        try:
            changed = self.pipeline.reload_thresholds()
        except PipelineError as exc:
            print(f"Thresholds not changed: {exc}")
            return
        if changed:
            table = self.pipeline.thresholds()
            print("Thresholds now: " + ", ".join(f"{k} {v:.2f}" for k, v in table.items()))
            if self.on_thresholds is not None:
                self.on_thresholds(table)

    def _to_legacy(self, result: FrameResult, count: int, is_test_frame: bool):
        boxes: dict[str, list] = {}
        scores: dict[str, list] = {}
        outlines: list[tuple[str, float, np.ndarray]] = []
        for region in result.regions:
            boxes.setdefault(region.label, []).append(list(region.box))
            scores.setdefault(region.label, []).append(region.score)
            if region.outline:
                points = np.array(region.outline, np.int32).reshape(-1, 1, 2)
                outlines.append((region.label, region.score, points))

        out = self._results_class(frame_number=count, rcnn_boxes=boxes, rcnn_scores=scores)
        out.darkness_detected = result.state == STATE_DARK
        out.metadata = {"test_frame": is_test_frame, **result.notes}
        # The window says so in place of the search picture (legacy/SOD_Display.py).
        out.metadata["flares_stop_detection"] = result.state == STATE_FLARES
        if outlines:
            # Regions of a segmentation model: the window draws these shapes in place
            # of the rectangles (see draw_with_outlines). A box model leaves this out
            # and everything is drawn as it always was.
            out.metadata[REGION_OUTLINES] = outlines

        # Confirmed detections are the legacy "anomalies": they are boxed in red and
        # start a recording. Pending and rejected candidates are outlined only.
        out.anomalies = [d.box for d in result.detections]
        out.metadata["anomaly_metrics"] = [
            {**d.metrics, "contrast": d.metrics.get("contrast") or 0.0} for d in result.detections
        ]
        out.contours = [
            _outline(c.box) for c in (*result.detections, *result.pending, *result.rejected)
        ]

        space = sorted(boxes.get("space", []), key=lambda box: box[1])
        area = self.pipeline.search_area
        if space and area is not None:
            out.space_box = space[0]
            out.metadata["all_space_boxes"] = space
            out.space_mask = area.mask
            if self._space_contours[0] is not area:
                contours, _ = cv2.findContours(
                    area.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                self._space_contours = (area, list(contours))
            out.space_contours = self._space_contours[1]
        return out


def draw_with_outlines(draw_boxes, frame: np.ndarray, detections: Any, colours: dict) -> np.ndarray:
    """The legacy ``draw_detections`` for results whose regions have outlines.

    The legacy drawing runs with the outlined classes' rectangles left out, then
    each shape is drawn with its label: ``SHADED_CLASSES`` as a see-through fill,
    the others as a line. Results without outlines go straight through, so a box
    model's picture is unchanged.
    """
    outlines = detections.metadata.get(REGION_OUTLINES)
    if not outlines:
        return draw_boxes(frame, detections)
    if detections.darkness_detected or "nofeed" in detections.rcnn_boxes:
        return draw_boxes(frame, detections)  # a full-frame message, no regions drawn
    outlined = {label for label, _, _ in outlines}
    kept_boxes, kept_scores = detections.rcnn_boxes, detections.rcnn_scores
    detections.rcnn_boxes = {k: ([] if k in outlined else v) for k, v in kept_boxes.items()}
    detections.rcnn_scores = {k: ([] if k in outlined else v) for k, v in kept_scores.items()}
    try:
        picture = draw_boxes(frame, detections)
    finally:
        detections.rcnn_boxes, detections.rcnn_scores = kept_boxes, kept_scores
    # All the shapes of a shaded class are filled together, so pieces that overlap
    # are tinted once and not twice.
    for label in SHADED_CLASSES:
        shapes = [points for name, _, points in outlines if name == label]
        if not shapes:
            continue
        inside = np.zeros(picture.shape[:2], np.uint8)
        for points in shapes:  # one at a time: filled together, overlaps come out empty
            cv2.fillPoly(inside, [points], 255)
        # Mixed for the whole picture and copied in where the shapes are: several
        # times quicker than mixing only the pixels inside, which this runs on
        # every frame.
        tint = _tint(picture.shape, tuple(colours.get(label, (255, 255, 255))))
        mixed = cv2.addWeighted(picture, 1 - SHADE_STRENGTH, tint, SHADE_STRENGTH, 0)
        cv2.copyTo(mixed, inside, picture)
    labelled: set[str] = set()
    for label, score, points in outlines:
        colour = colours.get(label, (255, 255, 255))
        if label not in SHADED_CLASSES:
            cv2.polylines(picture, [points], True, colour, 2)
        if label not in labelled:  # one label per class, on its best-scoring piece
            labelled.add(label)
            x, y = points[points[:, 0, 1].argmin(), 0]
            cv2.putText(
                picture,
                f"{label}: {score:.2f}",
                (int(x) + 5, int(y) + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                colour,
                1,
            )
    return picture


@functools.lru_cache(maxsize=8)
def _tint(shape: tuple[int, ...], colour: tuple[int, ...]) -> np.ndarray:
    """A picture of one colour, kept between frames: filling one in takes about
    5 ms at the feed's size. Only ever read."""
    tint = np.empty(shape, np.uint8)
    tint[:] = colour
    tint.flags.writeable = False
    return tint


def _outline(box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    corners = [[x, y], [x + w - 1, y], [x + w - 1, y + h - 1], [x, y + h - 1]]
    return np.array(corners, np.int32).reshape(-1, 1, 2)


def run_live(
    config: Config,
    weights: str | Path,
    source: str | None = None,
    second_weights: str | Path | None = None,
    restream: bool = False,
) -> None:
    """Run the live app until it is quit. ``source`` is a video file or a YouTube URL.

    ``second_weights`` is a second region model for the small and whole-frame
    classes (see ``build_core_pipeline``). ``restream`` starts the YouTube restream
    with the first frame, as pressing s in the window would.
    """
    if not (LEGACY_DIR / "SOD_Main.py").is_file():
        raise PipelineError(f"legacy app not found in {LEGACY_DIR}")
    if str(LEGACY_DIR) not in sys.path:
        sys.path.insert(0, str(LEGACY_DIR))

    # The legacy modules copy constants when they are imported, so set them first.
    import SOD_Constants

    SOD_Constants.update_value("CROP_LEFT", config.frame.crop_left)
    SOD_Constants.update_value("CROP_RIGHT", config.frame.crop_right)

    import SOD_Detections
    import SOD_Main

    from uapd.runtime.panel import PanelLink, live_panel

    # The control panel the legacy loop opens, in place of its V1 console.
    link = PanelLink()
    SOD_Main.ParameterConsole = live_panel(
        SOD_Main.ParameterConsole, weights, second_weights, config, link
    )

    def build() -> CorePipeline:
        return build_core_pipeline(weights, config, background=True, second_weights=second_weights)

    source = source or config.source.live_url
    is_file = Path(source).is_file()

    class LiveSystem(SOD_Main.SpaceObjectDetectionSystem):
        def __init__(self) -> None:
            super().__init__()
            self.detector.cleanup()  # the V1 detector the base class made
            self.detector = CoreDetector(build, SOD_Detections.DetectionResults)
            self.detector.settings = link.settings
            self._holding = False  # the first test frame is held on screen
            self._restream_wanted = restream  # until the first frame
            self._frames = 0
            self._was_recording = False
            self._capture_started: tuple[int, int] | None = None  # (number, frame)
            self._state_before: str | None = None
            self._sweep: tuple[int, int] | None = None  # (number, frame) to tidy again
            self.raw: RawClips | None = None  # the feed's own frames of each capture
            self._raw_off = not config.capture.raw_clips_dir
            self.events: EventLog | None = None
            self._frame_due: float | None = None  # when the next frame should be processed
            self._test_clip: cv2.VideoCapture | None = None
            self._test_index: int | None = None  # which test is running
            self._in_test_frames = False

        def _tests(self) -> list[str]:
            """The tests T steps through: the clips that are there, then the frames."""
            source = config.source
            clips = (source.test_clip, source.test_clip_quiet, source.test_clip_noisy)
            return [c for c in clips if c and Path(c).is_file()] + [TEST_FRAMES]

        def _start_test(self, index: int) -> None:
            """Start test ``index`` of the list; one that cannot be opened is passed over."""
            tests = self._tests()
            while index < len(tests) - 1:
                capture = cv2.VideoCapture(tests[index])
                if capture.isOpened():
                    self._test_clip, self._test_index = capture, index
                    self.detector.refresh_next = True
                    self._note_test_clip(tests[index])
                    print(
                        f"\nTest {index + 1} of {len(tests)}: playing {tests[index]} "
                        "(T: next test, Enter: back to the feed)"
                    )
                    return
                print(f"\nCould not open the test clip {tests[index]}")
                index += 1
            self._test_index = len(tests) - 1
            print(f"\nTest {len(tests)} of {len(tests)}: the test frames (T: first test again)")
            self.start_test_injection()

        def next_test(self) -> None:
            """T: start the first test, or during a test go on to the next one
            (after the test frames, the first again)."""
            if self._holding:
                print("\nA test frame is being held: untick the box in the panel first")
                return
            index = next_test_index(self._test_index, len(self._tests()))
            self._leave_test()
            self._start_test(index)

        def stop_tests(self) -> None:
            """Enter: leave the tests and go back to the main feed."""
            if self._holding or self._test_index is None:
                return
            self._leave_test()
            print("\nLeft the tests, returning to main feed")

        def _leave_test(self) -> None:
            """End whatever test is running, clip or frames."""
            if self._test_clip is not None:
                self._end_test_clip()
            if self.inject_test_frames > 0:
                self.inject_test_frames = 0
                self.current_test_image = 0
            self._test_index = None

        def _end_test_clip(self) -> None:
            self._test_clip.release()
            self._test_clip = None
            self.detector.refresh_next = True
            self._note_test_clip(None)

        def _note_test_clip(self, clip: str | None) -> None:
            if self.events is None and self.detector.pipeline is not None:
                self.events = self._event_log()
            if self.events is not None:
                self.events.set_test_clip(clip)

        def _test_clip_frame(self, like: np.ndarray) -> np.ndarray | None:
            """The clip's next frame, the size of the feed's; None when it has ended."""
            ok, frame = self._test_clip.read()
            if not ok:
                return None
            if frame.shape[:2] != like.shape[:2]:
                frame = cv2.resize(frame, (like.shape[1], like.shape[0]))
            return frame

        def _hold_test_frame(self) -> None:
            """Start or stop holding the first test frame, as the panel's box says."""
            if link.hold_test_frame and not self._holding:
                if not (self.test_images or self.load_test_images()):
                    print("\nNo test frame to hold")
                    link.hold_test_frame = False
                    return
                if self._test_clip is not None:
                    self._end_test_clip()
                self._holding = self.detector.holding_still = True
                self.detector.refresh_next = True
                self._note_test_clip("the first test frame, held")
                print("\nHolding the first test frame (untick the box in the panel to go back)")
            elif self._holding and not link.hold_test_frame:
                self._holding = self.detector.holding_still = False
                self.inject_test_frames = 0
                self.current_test_image = 0
                self.detector.refresh_next = True
                self._note_test_clip(None)
                print("\nTest frame let go, returning to main feed")
            if self._holding:
                # The legacy loop shows test image N while this count is above zero
                # and moves on when it runs out: keep it where it is.
                self.current_test_image = 0
                self.inject_test_frames = 59

        def process_frame(self, frame: np.ndarray, *args: Any, **kwargs: Any):
            self._wait_for_frame_time()
            if self._restream_wanted:
                self._restream_wanted = False
                self.toggle_streaming()
            self._hold_test_frame()
            if self._test_clip is not None:
                # The clip takes the feed's place frame for frame, so it is cropped,
                # searched and shown exactly as the feed would be. It is not recorded.
                clip_frame = self._test_clip_frame(frame)
                if clip_frame is None:
                    # A clip that has played through gives way to the next test.
                    index = self._test_index
                    self._end_test_clip()
                    print("\nTest clip finished")
                    self._start_test(index + 1)
                else:
                    frame = clip_frame
            testing = self._test_clip is not None or self._holding
            if not testing and frame is not None and not self._raw_off:
                self._raw_clips().add(frame)
            # The frame's work as the report's "Per frame" line counts it, tallied
            # by what the region models were doing meanwhile.
            pipeline = self.detector.pipeline
            timings = pipeline.timings if pipeline is not None else None
            started = time.perf_counter()
            if timings is not None:
                timings.frame_started()
            # Test frames, like the clip and the held frame, are named in the event
            # data, and nothing found in any of them starts or feeds a capture.
            frames = self.inject_test_frames > 0 and not testing
            if self._test_index is not None and not testing and not frames:
                self._test_index = None  # the test frames have run out: the feed again
            if frames != self._in_test_frames:
                self._in_test_frames = frames
                if frames or not testing:
                    self._note_test_clip("the test frames" if frames else None)
            try:
                with nothing_saved(self, testing or frames):
                    outcome = super().process_frame(frame, *args, **kwargs)
            finally:
                if timings is not None:
                    timings.frame_finished(time.perf_counter() - started)
            result = self.detector.last_result
            if result is not None and self.video is not None:
                if self.events is None:
                    self.events = self._event_log()
                self._drop_capture_of_the_card(result)
                recording = bool(self.video.recording)
                number = getattr(self.video, "current_video_number", None)
                event_id = f"{number:05d}" if recording and number is not None else None
                written = len(self.events.written)
                self.events.observe(result, recording, event_id)
                for path in self.events.written[written:]:
                    print(f"Saved event data to {path}")
            return outcome

        def _drop_capture_of_the_card(self, result: FrameResult) -> None:
            """Delete the capture that started while the no-feed card was still
            being searched as sky (``capture.nofeed_discard_seconds``)."""
            self._frames += 1
            recording = bool(self.video.recording)
            if recording and not self._was_recording:
                self._capture_started = (self.video.current_video_number, self._frames)
                if self._sweep is not None and self._sweep[0] == self.video.current_video_number:
                    self._sweep = None  # the deleted capture's number is in use again
                testing = self._test_clip is not None or self._holding
                if self.raw is not None and not testing and not self._raw_off:
                    self.raw.start(self.video.current_video_number)
            elif self._was_recording and not recording and self.raw is not None:
                self.raw.stop()
            self._was_recording = recording
            if self._sweep is not None and self._frames - self._sweep[1] >= 2 * self.fps:
                # Stills are saved by a worker and may land after the first tidy.
                delete_capture(
                    SOD_Constants.VIDEO_SAVE_DIR, SOD_Constants.JPG_SAVE_DIR, self._sweep[0]
                )
                self._sweep = None
            noticed = result.state == STATE_NOFEED and self._state_before != STATE_NOFEED
            self._state_before = result.state
            if not noticed or self._capture_started is None:
                return
            number, started = self._capture_started
            limit = config.capture.nofeed_discard_seconds
            if not started_on_the_card(started, self._frames, self.fps, limit):
                return
            self._capture_started = None
            if recording and self.video.current_video_number == number:
                self.video.stop_recording()
                self._was_recording = False
            if self.capture is not None and self.capture.current_video_number == number:
                self.capture.current_video_number = None  # no more stills under this number
            self.events.discard(f"{number:05d}")
            if self.raw is not None:
                self.raw.discard(number)
            delete_capture(SOD_Constants.VIDEO_SAVE_DIR, SOD_Constants.JPG_SAVE_DIR, number)
            self._sweep = (number, self._frames)
            # The next capture takes this number, so the numbers stay in order.
            release = getattr(self.video, "release_video_number", None)
            if release is not None:
                release(number)
            age = (self._frames - started) / self.fps
            print(f"\nNo feed: deleted capture {number:05d}, which started {age:.1f} s before")

        def _raw_clips(self) -> RawClips:
            if self.raw is None:
                if not rawclips.available():
                    print("Raw frames of captures are not being saved: ffmpeg is not installed")
                    self._raw_off = True
                header = {
                    "source": source,
                    "raw_frames_of_capture": True,
                    "uapd_version": __version__,
                    "commit": _git_commit(),
                }
                buffer_frames = int(config.capture.buffer_seconds * self.fps)
                self.raw = RawClips(config.capture.raw_clips_dir, self.fps, buffer_frames, header)
            return self.raw

        def _wait_for_frame_time(self) -> None:
            """Hold the loop to the source frame rate.

            The live feed arrives in 5-second chunks. Processing is faster than real
            time, so an unpaced loop plays each chunk fast and then waits a couple of
            seconds for the next one: the window and the restream freeze every 5 s.
            Paced, the loop stays a steady few seconds behind the feed instead.
            """
            now = time.perf_counter()
            if self._frame_due is None or now - self._frame_due > PACING_RESET_SECONDS:
                self._frame_due = now  # first frame, or too far behind to catch up
            elif self._frame_due > now:
                time.sleep(self._frame_due - now)
            self._frame_due += 1.0 / self.fps

        def _event_log(self) -> EventLog:
            header = {
                "source": source,
                "fps": self.fps,
                "uapd_version": __version__,
                "commit": _git_commit(),
                "pipeline": self.detector.pipeline.describe(),
            }
            buffer_frames = int(config.capture.buffer_seconds * self.fps)
            log = EventLog(SOD_Constants.VIDEO_SAVE_DIR, header, buffer_frames)
            # The header has the thresholds the run started with; each event lists
            # the ones in force during it.
            log.set_thresholds(self.detector.pipeline.thresholds())
            self.detector.on_thresholds = log.set_thresholds
            if self.detector.settings_made:  # changed before there was a log
                log.set_candidates(self.detector.settings_made)
            self.detector.on_settings = log.set_candidates
            return log

    system = LiveSystem()
    try:
        if not system.initialize():
            raise PipelineError("the live app could not start")
        if system.display is not None:
            draw_boxes = system.display.draw_detections
            system.display.draw_detections = lambda frame, detections: draw_with_outlines(
                draw_boxes, frame, detections, SOD_Constants.CLASS_COLORS
            )
        print(f"\nConnecting to {source} ...")
        system.process_video_stream(source, is_youtube=not is_file)
    finally:
        if system.raw is not None:
            system.raw.close()
        if system.events is not None:
            system.events.close()
            for path in system.events.written[-1:]:
                print(f"Last event data: {path}")
        print(f"Transients ignored this run: {system.detector.transients}")
        system.cleanup()
