"""
Space Object Detection Logger Module
Simplified logging of key performance metrics.
"""

import threading
import time
from datetime import datetime
import os
from typing import Dict

class StatusLogger:
    """Handles simple logging of key system performance metrics."""
    
    def __init__(self, log_interval: int = 30):  # Report every 30 seconds
        self.is_running = False
        self.thread = None
        self.log_interval = log_interval
        self.last_log_time = time.time()
        self.start_time = time.time()
        
        # Frame counters
        self.detection_frame_count = 0
        self.stream_frame_count = 0
        self.last_detection_count = 0
        self.last_stream_count = 0
        self.last_count_time = time.time()
        
        # Timings since the last report, one entry per frame for each operation:
        # [how many, seconds in all, the longest]. The main loop logs every frame.
        #   frame_read       getting the frame from the source
        #   detection        the detector
        #   debug_view       drawing regions on the picture, and the detector's view
        #   display          putting the picture in the window
        #   total_iteration  everything done with a frame after it was read
        #   main_loop_cycle  from one frame to the next, waiting included
        self._stats = {}
        self._slow_frames = 0  # frames whose work took longer than one frame lasts
        self._stats_lock = threading.Lock()
        self.expected_fps = 0.0
        # Set by the detector: called with the seconds a report covers, returns
        # its own lines for it (frames evaluated, each model's time).
        self.extra_lines = None
        
        # Ensure logs directory exists
        os.makedirs("./logs", exist_ok=True)
        
        # Create log file
        self.log_file = os.path.join("./logs", f"perf_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        with open(self.log_file, 'w') as f:
            f.write(f"Performance log started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 50 + "\n")
    
    def start_frame(self):
        """Start timing a new frame."""
        self.frame_start_time = time.time()
    
    def end_frame(self):
        """End timing for the current frame and update detection frame count."""
        # Kept for the main loop's calls. Frames are counted from the timings the
        # loop logs for every frame, not here: this is only called now and then.
        pass
        
    def start(self):
        """Start the logger thread."""
        if self.is_running:
            return
            
        self.is_running = True
        self.thread = threading.Thread(target=self._log_worker)
        self.thread.daemon = True
        self.thread.start()
        
    def stop(self):
        """Stop the logger thread."""
        self.is_running = False
        if self.thread:
            self.thread.join(timeout=2.0)
            self.thread = None
            
    def log_operation_time(self, operation: str, duration: float):
        """Log the duration of one operation on one frame."""
        with self._stats_lock:
            entry = self._stats.get(operation)
            if entry is None:
                entry = self._stats[operation] = [0, 0.0, 0.0]
            entry[0] += 1
            entry[1] += duration
            if duration > entry[2]:
                entry[2] = duration
            if operation == 'total_iteration' and self.expected_fps > 0:
                if duration > 1.0 / self.expected_fps:
                    self._slow_frames += 1
        
    def log_stream_frame(self):
        """Increment stream frame counter."""
        self.stream_frame_count += 1
        
    def log_error(self, error_msg: str):
        """Log critical errors to console and file."""
        print(f"ERROR: {error_msg}")
        try:
            with open(self.log_file, 'a') as f:
                f.write(f"[ERROR] {datetime.now()}: {error_msg}\n")
        except Exception as e:
                print(f"Failed to write to error log: {str(e)}")

    def ensure_running(self):
        """Ensure logger thread is running, restart if needed."""
        if not self.is_running or not self.thread or not self.thread.is_alive():
            print("Logger thread not running, restarting...")
            self.start()
            
    def set_expected_fps(self, fps: float):
        """The source's frame rate: how long there is to deal with each frame."""
        self.expected_fps = float(fps or 0.0)

    def log_memory_usage(self):
        """Kept for backward compatibility, does nothing in simplified version."""
        pass
            
    def log_iteration(self, success: bool, had_detection: bool = False, error_msg: str = None):
        """Legacy method kept for backward compatibility."""
        if not success and error_msg:
            self.log_error(error_msg)
    
    def _log_worker(self):
        """Worker thread that logs performance metrics."""
        while self.is_running:
            try:
                # Sleep for short interval to check if log is needed
                time.sleep(1.0)
                
                current_time = time.time()
                # Check if it's time to log performance metrics
                if current_time - self.last_log_time >= self.log_interval:
                    self._log_performance()
                    self.last_log_time = current_time
                    
            except Exception as e:
                print(f"Error in logger: {str(e)}")
                time.sleep(1.0)  # Prevent tight error loop
                
        print("Logger thread stopped")
        
    def _log_performance(self):
        """Print and file what happened since the last report."""
        try:
            current_time = time.time()
            seconds = current_time - self.last_count_time
            with self._stats_lock:
                stats, self._stats = self._stats, {}
                slow, self._slow_frames = self._slow_frames, 0
            stream_frames = self.stream_frame_count - self.last_stream_count
            self.last_stream_count = self.stream_frame_count
            self.last_count_time = current_time
            if seconds <= 0:
                return

            lines = self.report_lines(stats, slow, stream_frames, seconds)
            if self.extra_lines is not None:
                lines += self.extra_lines(seconds)
            stamp = datetime.now().strftime('%H:%M:%S')
            print(f"\n--- Performance, last {seconds:.0f} s ({stamp}) ---")
            for line in lines:
                print(line)
            with open(self.log_file, 'a') as f:
                f.write(f"\n--- {datetime.now()} (last {seconds:.0f} s) ---\n")
                f.write("\n".join(lines) + "\n")

        except Exception as e:
            print(f"Error logging performance: {str(e)}")

    def report_lines(self, stats: Dict, slow: int, stream_frames: int, seconds: float):
        """The report as lines of text. ``stats`` is operation -> [count, total, longest]."""

        def mean_ms(operation):
            count, total, _ = stats.get(operation, (0, 0.0, 0.0))
            return 1000.0 * total / count if count else 0.0

        def worst_ms(operation):
            return 1000.0 * stats.get(operation, (0, 0.0, 0.0))[2]

        frames = stats.get('total_iteration', (0,))[0]
        if not frames:
            return ["No frames were processed."]
        feed = f" (the source is {self.expected_fps:.1f})" if self.expected_fps > 0 else ""
        lines = [f"Frames:    {frames / seconds:.1f} a second processed{feed}"]

        work = mean_ms('total_iteration')
        room = f"; {1000.0 / self.expected_fps:.1f} ms is available" if self.expected_fps > 0 else ""
        lines.append(
            f"Per frame: {work:.1f} ms of work on average, "
            f"{worst_ms('total_iteration'):.1f} ms at worst{room}"
        )
        parts = [('detection', 'detection'), ('debug_view', 'drawing'), ('display', 'window')]
        named = sum(mean_ms(operation) for operation, _ in parts)
        shares = [f"{name} {mean_ms(operation):.1f}" for operation, name in parts]
        shares.append(f"recording, restream and the rest {max(work - named, 0.0):.1f}")
        lines.append("           " + ", ".join(shares))
        if 'frame_read' in stats:
            lines.append(
                f"Reading:   {mean_ms('frame_read'):.1f} ms a frame on average, "
                f"{worst_ms('frame_read'):.1f} ms at worst"
            )
        if self.expected_fps > 0:
            lines.append(f"Late:      {slow} of {frames} frames took longer than was available")
        if 'main_loop_cycle' in stats:
            lines.append(
                f"Longest wait between two frames: {worst_ms('main_loop_cycle'):.0f} ms"
            )
        if stream_frames:
            lines.append(f"Restream:  {stream_frames / seconds:.1f} frames a second sent")
        else:
            lines.append("Restream:  off")
        return lines
