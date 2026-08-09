"""
Realtime recording state machine for the continuity pipeline.

AutoRecorder ONLY decides START RECORDING / CONTINUE RECORDING /
STOP RECORDING. It does not capture camera frames, run detection,
calculate similarity/continuity, or send WebSocket messages, and it
never touches the filesystem. The actual video writer (OpenCV,
browser MediaRecorder, WebRTC, etc.) is owned by the application
layer.
"""

import math
import threading
import time
from typing import Any, Callable, Dict, Optional


# -----------------------------------------------------------
# States
# -----------------------------------------------------------

WAITING = "WAITING"
ALIGNING = "ALIGNING"
READY = "READY"
COUNTDOWN = "COUNTDOWN"
RECORDING = "RECORDING"
COMPLETED = "COMPLETED"
CANCELLED = "CANCELLED"


class AutoRecorder:
    """Drives a realtime recording state machine, one frame at a time.

    Call update(continuity_score) once per camera frame. The recorder
    tracks consecutive stable frames, a countdown, and an active
    recording window purely via timestamps -- it never sleeps or
    blocks the caller.
    """

    def __init__(
        self,
        threshold: float = 85.0,
        required_stable_frames: int = 15,
        countdown_seconds: float = 3.0,
        max_recording_seconds: float = 30.0,
        recording_grace_period: float = 1.0,
        cooldown_seconds: float = 1.0,
        on_ready: Optional[Callable[[], None]] = None,
        on_countdown: Optional[Callable[[float], None]] = None,
        on_recording_start: Optional[Callable[[], None]] = None,
        on_recording_stop: Optional[Callable[[str], None]] = None,
        on_cancel: Optional[Callable[[], None]] = None,
    ):
        self.threshold = threshold
        self.required_stable_frames = required_stable_frames
        self.countdown_seconds = countdown_seconds
        self.max_recording_seconds = max_recording_seconds
        self.recording_grace_period = recording_grace_period
        self.cooldown_seconds = cooldown_seconds

        self.on_ready = on_ready
        self.on_countdown = on_countdown
        self.on_recording_start = on_recording_start
        self.on_recording_stop = on_recording_stop
        self.on_cancel = on_cancel

        self._lock = threading.Lock()

        self._state = WAITING
        self._stable_frames = 0
        self._countdown_started_at: Optional[float] = None
        self._recording_started_at: Optional[float] = None
        self._below_threshold_since: Optional[float] = None
        self._terminal_at: Optional[float] = None

        self._last_score = 0.0
        self._last_message = "Waiting for alignment."

        self._pending_recording_started = False
        self._pending_recording_stopped = False

    # -----------------------------------------------------------
    # Score validation
    # -----------------------------------------------------------

    def sanitize_score(self, score: Any) -> float:
        """Clamp a continuity score into 0..100, never raising."""
        try:
            score = float(score)
        except (TypeError, ValueError):
            return 0.0

        if math.isnan(score) or math.isinf(score):
            return 0.0

        if score < 0:
            return 0.0

        if score > 100:
            return 100.0

        return score

    # -----------------------------------------------------------
    # Internal state transitions
    # (all callers already hold self._lock)
    # -----------------------------------------------------------

    def _start_alignment(self, score: float) -> None:
        """Update stable-frame count based on the latest score.

        Both WAITING and ALIGNING share this counting logic; the
        state label is purely a function of the resulting count.
        """
        if score >= self.threshold:
            self._stable_frames += 1
        else:
            self._stable_frames = 0

        if self._stable_frames <= 0:
            self._state = WAITING
            self._last_message = "Waiting for alignment."
        elif self._stable_frames < self.required_stable_frames:
            self._state = ALIGNING
            self._last_message = "Hold position."
        else:
            self._state = READY
            self._invoke(self.on_ready)
            self._start_countdown()

    def _start_countdown(self) -> None:
        self._state = COUNTDOWN
        self._countdown_started_at = time.monotonic()
        self._last_message = "Get ready..."

    def _update_countdown(self, score: float) -> None:
        if score < self.threshold:
            # Alignment lost mid-countdown: no recording starts.
            self._state = ALIGNING
            self._stable_frames = 0
            self._countdown_started_at = None
            self._last_message = "Alignment lost. Hold position."
            return

        elapsed = time.monotonic() - self._countdown_started_at
        remaining = self.countdown_seconds - elapsed

        if remaining <= 0:
            self._start_recording()
            return

        self._last_message = "Get ready..."
        self._invoke(self.on_countdown, remaining)

    def _start_recording(self) -> None:
        self._state = RECORDING
        self._recording_started_at = time.monotonic()
        self._below_threshold_since = None
        self._pending_recording_started = True
        self._last_message = "Recording..."
        self._invoke(self.on_recording_start)

    def _update_recording(self, score: float) -> None:
        now = time.monotonic()
        elapsed = now - self._recording_started_at

        if elapsed >= self.max_recording_seconds:
            self._complete_recording("Maximum recording duration reached.")
            return

        if score < self.threshold:
            if self._below_threshold_since is None:
                self._below_threshold_since = now
            elif now - self._below_threshold_since >= self.recording_grace_period:
                self._complete_recording(
                    "Recording stopped because alignment was lost."
                )
                return
        else:
            self._below_threshold_since = None

        self._last_message = "Recording..."

    def _complete_recording(self, message: str) -> None:
        self._state = COMPLETED
        self._pending_recording_stopped = True
        self._terminal_at = time.monotonic()
        self._last_message = message
        self._invoke(self.on_recording_stop, message)

    # -----------------------------------------------------------
    # Callback helper
    # -----------------------------------------------------------

    @staticmethod
    def _invoke(callback: Optional[Callable], *args: Any) -> None:
        if callback is None:
            return
        try:
            callback(*args)
        except Exception:
            # Callbacks must never crash the realtime loop.
            pass

    # -----------------------------------------------------------
    # Public API
    # -----------------------------------------------------------

    def update(self, continuity_score: Any) -> Dict[str, Any]:
        """Advance the state machine by one camera frame."""
        with self._lock:
            score = self.sanitize_score(continuity_score)
            self._last_score = score

            self._pending_recording_started = False
            self._pending_recording_stopped = False

            # Auto-reset after a terminal state's cooldown elapses so
            # the recorder can arm again without an explicit reset().
            if self._state in (COMPLETED, CANCELLED) and self._terminal_at is not None:
                if time.monotonic() - self._terminal_at >= self.cooldown_seconds:
                    self._reset_locked()

            if self._state in (WAITING, ALIGNING):
                self._start_alignment(score)
            elif self._state == COUNTDOWN:
                self._update_countdown(score)
            elif self._state == RECORDING:
                self._update_recording(score)
            # READY is transient and resolved inside _start_alignment;
            # COMPLETED / CANCELLED are terminal until reset/cooldown.

            return self._build_output()

    def get_state(self) -> Dict[str, Any]:
        """Return the current state without advancing any logic."""
        with self._lock:
            return self._build_output(
                recording_started=False, recording_stopped=False
            )

    def stop(self) -> Dict[str, Any]:
        """Manually stop: RECORDING -> COMPLETED, COUNTDOWN -> CANCELLED."""
        with self._lock:
            if self._state == RECORDING:
                self._complete_recording("Recording stopped manually.")
            elif self._state == COUNTDOWN:
                self._state = CANCELLED
                self._countdown_started_at = None
                self._terminal_at = time.monotonic()
                self._last_message = "Recording cancelled."
                self._invoke(self.on_cancel)

            return self._build_output()

    def cancel(self) -> Dict[str, Any]:
        """Immediately cancel COUNTDOWN, RECORDING, or ALIGNING."""
        with self._lock:
            if self._state in (ALIGNING, COUNTDOWN, RECORDING):
                was_recording = self._state == RECORDING
                self._state = CANCELLED
                self._stable_frames = 0
                self._countdown_started_at = None
                self._recording_started_at = None
                self._below_threshold_since = None
                self._terminal_at = time.monotonic()
                self._last_message = "Recording cancelled."

                if was_recording:
                    self._pending_recording_stopped = True

                self._invoke(self.on_cancel)

            return self._build_output()

    def reset(self) -> Dict[str, Any]:
        """Return to WAITING and clear all timers/flags."""
        with self._lock:
            self._reset_locked()
            return self._build_output()

    def _reset_locked(self) -> None:
        self._state = WAITING
        self._stable_frames = 0
        self._countdown_started_at = None
        self._recording_started_at = None
        self._below_threshold_since = None
        self._terminal_at = None
        self._last_message = "Waiting for alignment."
        self._pending_recording_started = False
        self._pending_recording_stopped = False

    # -----------------------------------------------------------
    # Offline / legacy compatibility
    # -----------------------------------------------------------

    def run(self, continuity_score: Optional[Any] = None) -> Dict[str, Any]:
        """Backward-compatible entry point.

        If a continuity_score is supplied, delegates to update().
        Otherwise returns the current state without any file I/O
        (the realtime recorder never reads or writes files).
        """
        if continuity_score is not None:
            return self.update(continuity_score)

        return self.get_state()

    # -----------------------------------------------------------
    # Output building
    # -----------------------------------------------------------

    def _build_output(
        self,
        recording_started: Optional[bool] = None,
        recording_stopped: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if recording_started is None:
            recording_started = self._pending_recording_started
        if recording_stopped is None:
            recording_stopped = self._pending_recording_stopped

        countdown_value: Optional[float] = None
        recording_elapsed = 0.0
        remaining_recording_time: Optional[float] = None

        if self._state == COUNTDOWN and self._countdown_started_at is not None:
            elapsed = time.monotonic() - self._countdown_started_at
            countdown_value = round(max(self.countdown_seconds - elapsed, 0.0), 2)

        if self._state == RECORDING and self._recording_started_at is not None:
            recording_elapsed = round(
                time.monotonic() - self._recording_started_at, 2
            )
            remaining_recording_time = round(
                max(self.max_recording_seconds - recording_elapsed, 0.0), 2
            )
            if recording_started:
                countdown_value = 0

        ready = self._state in (COUNTDOWN, RECORDING)

        return {
            "state": self._state,
            "recording": self._state == RECORDING,
            "ready": ready,
            "continuity_score": round(self._last_score, 2),
            "threshold": self.threshold,
            "stable_frames": self._stable_frames,
            "required_stable_frames": self.required_stable_frames,
            "countdown": countdown_value,
            "recording_elapsed": recording_elapsed,
            "remaining_recording_time": remaining_recording_time,
            "recording_started": recording_started,
            "recording_stopped": recording_stopped,
            "message": self._last_message,
        }