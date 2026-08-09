"""
motion_similarity.py

Production-grade motion similarity engine.

Supports two modes:
    1. Offline  -> compare(previous_motion_json, current_motion_json)
    2. Realtime -> compare_window(reference_window, current_window)

Designed to sit inside a realtime pipeline:

    MotionTracker owns the rolling history buffers.
    MotionSimilarity is stateless -- it only ever compares two windows
    that are handed to it. It never stores, caches, or accumulates
    frame history itself.

        PoseDetector.process_frame()
            -> MotionTracker.update()
            -> current_motion_window
            -> MotionSimilarity.compare_window(reference_window, current_motion_window)
            -> Continuity
            -> Frontend
"""

import os
import json
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean

try:
    import cv2
except ImportError:  # pragma: no cover - drawing is optional at import time
    cv2 = None


BODY_PARTS: List[str] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

_NUM_JOINTS = len(BODY_PARTS)

_EMPTY_WINDOW_RESULT: Dict[str, Any] = {
    "overall_motion_similarity": 0.0,
    "joint_motion_similarity": [],
    "lowest_similarity_joint": None,
    "lowest_joint_score": 0.0,
    "feedback": "No motion detected.",
}

# A "window" accepted by this module can be:
#   - a numpy array of shape (T, 17, 2)
#   - a list/tuple of T entries, each either:
#       - an (17, 2)-like array/list of [x, y] pairs, or
#       - a pose-frame dict: {"people": [{"keypoints": {part: {"x":.., "y":..}}}]}
MotionWindow = Union[np.ndarray, Sequence[Any]]


class MotionSimilarity:
    """Compares motion trajectories between a reference and a current window."""

    def __init__(self, threshold: float = 70.0) -> None:
        """
        Args:
            threshold: Per-joint similarity score (0-100) above which a
                joint's motion is considered "matching" for feedback
                purposes.
        """
        self.threshold = threshold

    # ------------------------------------------------------------------
    # Input coercion
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_frame_keypoints(frame: Dict[str, Any]) -> Optional[np.ndarray]:
        """Extract an (17, 2) keypoint array from a single pose-frame dict."""
        people = frame.get("people")
        if not people:
            return None
        keypoints = people[0].get("keypoints", {})
        points = []
        for part in BODY_PARTS:
            kp = keypoints.get(part)
            if kp is None or "x" not in kp or "y" not in kp:
                return None
            points.append([kp["x"], kp["y"]])
        return np.array(points, dtype=np.float64)

    @classmethod
    def _to_array(cls, window: Optional[MotionWindow]) -> Optional[np.ndarray]:
        """
        Coerce a motion window (array, list of arrays, or list of
        pose-frame dicts) into a clean (T, 17, 2) float64 array.

        Returns None for empty, malformed, wrong-shaped, or NaN-containing
        input, so callers can treat "None" uniformly as "no usable data".
        """
        if window is None:
            return None

        if isinstance(window, np.ndarray):
            arr = window.astype(np.float64, copy=False)
        else:
            try:
                frames = list(window)
            except TypeError:
                return None
            if len(frames) == 0:
                return None

            extracted = []
            for item in frames:
                if isinstance(item, dict):
                    pts = cls._extract_frame_keypoints(item)
                    if pts is None:
                        return None
                    extracted.append(pts)
                else:
                    try:
                        pts = np.asarray(item, dtype=np.float64)
                    except (TypeError, ValueError):
                        return None
                    extracted.append(pts)
            arr = np.array(extracted, dtype=np.float64)

        if arr.size == 0:
            return None
        if arr.ndim != 3 or arr.shape[1] != _NUM_JOINTS or arr.shape[2] != 2:
            return None
        if not np.isfinite(arr).all():
            return None

        return arr

    # ------------------------------------------------------------------
    # Core math
    # ------------------------------------------------------------------

    @staticmethod
    def normalize(trajectory: np.ndarray) -> np.ndarray:
        """
        Center a trajectory on its centroid and scale it to unit size so
        that comparisons are invariant to position and overall body size.

        Args:
            trajectory: (T, 2) array of a single joint's path over time.

        Returns:
            (T, 2) normalized trajectory. If the trajectory has zero
            spread, the centered (but unscaled) trajectory is returned.
        """
        center = trajectory.mean(axis=0)
        centered = trajectory - center
        scale = np.max(np.linalg.norm(centered, axis=1))
        if scale == 0:
            return centered
        return centered / scale

    @staticmethod
    def trajectory(window: np.ndarray, joint_index: int) -> np.ndarray:
        """Extract a single joint's (T, 2) trajectory from a (T, 17, 2) window."""
        return window[:, joint_index, :]

    def joint_similarity(
        self, reference_window: np.ndarray, current_window: np.ndarray
    ) -> np.ndarray:
        """
        Compute a 0-100 DTW-based similarity score per joint between two
        windows. Windows may have different frame counts -- DTW aligns
        them automatically.

        Returns:
            np.ndarray of shape (17,) with one score per joint, in
            BODY_PARTS order.
        """
        scores = np.zeros(_NUM_JOINTS, dtype=np.float64)

        for joint_index in range(_NUM_JOINTS):
            ref_traj = self.normalize(self.trajectory(reference_window, joint_index))
            cur_traj = self.normalize(self.trajectory(current_window, joint_index))

            distance, _ = fastdtw(ref_traj, cur_traj, dist=euclidean)
            scores[joint_index] = max(0.0, 100.0 / (1.0 + distance))

        return scores

    @staticmethod
    def overall_similarity(joint_scores: np.ndarray) -> float:
        """Aggregate per-joint scores into a single 0-100 overall score."""
        if joint_scores.size == 0:
            return 0.0
        return float(np.mean(joint_scores))

    def feedback(self, joint: Optional[str], score: float = 0.0) -> str:
        """
        Generate a short, human-readable, direction-aware coaching cue
        for the weakest-matching joint.
        """
        if joint is None:
            return "No motion detected."

        if score >= self.threshold:
            return "Great motion match! Keep going."

        side = None
        if joint.startswith("left_"):
            side = "left"
        elif joint.startswith("right_"):
            side = "right"

        base = joint.split("_")[-1]

        if base == "wrist":
            return f"Move your {side} hand more naturally." if side else "Move your hand more naturally."
        if base == "elbow":
            return f"Adjust your {side} elbow movement." if side else "Adjust your elbow movement."
        if base == "shoulder":
            return f"Rotate your {side} shoulder slightly." if side else "Rotate your shoulders slightly."
        if base == "hip":
            return "Match your body movement."
        if base == "knee":
            return f"Match your {side} leg movement." if side else "Match your leg movement."
        if base == "ankle":
            return f"Adjust your {side} foot position." if side else "Adjust your foot position."
        if base in ("eye", "ear") or joint == "nose":
            return "Follow the previous head motion."

        return "Match your body posture."

    # ------------------------------------------------------------------
    # Realtime API
    # ------------------------------------------------------------------

    def compare_window(
        self,
        reference_window: Optional[MotionWindow],
        current_window: Optional[MotionWindow],
    ) -> Dict[str, Any]:
        """
        Compare a cached reference motion window against the current
        (e.g. webcam-derived) motion window. This is the realtime entry
        point and is also reused internally by compare() for offline
        processing.

        Args:
            reference_window: N-frame window of reference keypoints,
                sourced from MotionTracker's cached reference history.
            current_window: N-frame window of current keypoints, sourced
                from MotionTracker.update().

        Returns:
            {
                "overall_motion_similarity": float,
                "joint_motion_similarity": [{"joint": str, "score": float}, ...],
                "lowest_similarity_joint": str | None,
                "lowest_joint_score": float,
                "feedback": str
            }
            Never raises -- empty windows, missing joints, mismatched
            shapes, corrupted data, or NaNs all yield a zero-similarity
            result instead of an exception.
        """
        try:
            ref_arr = self._to_array(reference_window)
            cur_arr = self._to_array(current_window)

            if ref_arr is None or cur_arr is None:
                return dict(_EMPTY_WINDOW_RESULT)

            joint_scores = self.joint_similarity(ref_arr, cur_arr)
            overall = self.overall_similarity(joint_scores)

            lowest_index = int(np.argmin(joint_scores))
            lowest_joint = BODY_PARTS[lowest_index]
            lowest_score = float(joint_scores[lowest_index])

            joint_motion_similarity = [
                {"joint": part, "score": round(float(score), 2)}
                for part, score in zip(BODY_PARTS, joint_scores)
            ]

            return {
                "overall_motion_similarity": round(overall, 2),
                "joint_motion_similarity": joint_motion_similarity,
                "lowest_similarity_joint": lowest_joint,
                "lowest_joint_score": round(lowest_score, 2),
                "feedback": self.feedback(lowest_joint, lowest_score),
            }

        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            # Any malformed input degrades gracefully rather than crashing
            # the realtime pipeline.
            return dict(_EMPTY_WINDOW_RESULT)

    # ------------------------------------------------------------------
    # Offline API (backward compatible)
    # ------------------------------------------------------------------

    def compare(
        self,
        motion_profile1: str,
        motion_profile2: str,
        output_folder: str = "output",
        window_size: int = 30,
    ) -> Dict[str, Any]:
        """
        Offline comparison across two full motion-profile JSON files.

        Output format on disk and the returned dict are unchanged from
        the original implementation. Internally, the full trajectories
        are now chunked into windows and each window pair is scored via
        compare_window(), so there is only one implementation of the
        comparison logic shared between offline and realtime modes.

        Args:
            motion_profile1: Path to the reference motion_profile.json.
            motion_profile2: Path to the current motion_profile.json.
            output_folder: Root folder under which results are written.
            window_size: Number of frames per window when chunking the
                full trajectories for windowed comparison. Added purely
                to support the new windowed architecture; existing calls
                that don't pass it keep working unchanged.
        """
        with open(motion_profile1, "r") as f:
            profile1 = json.load(f)

        with open(motion_profile2, "r") as f:
            profile2 = json.load(f)

        motion1 = np.array(profile1["motion"], dtype=np.float64)
        motion2 = np.array(profile2["motion"], dtype=np.float64)

        frame_count = min(len(motion1), len(motion2))
        if frame_count == 0:
            raise Exception("No frames available for comparison.")

        overall_scores: List[float] = []
        joint_score_lists: Dict[str, List[float]] = {part: [] for part in BODY_PARTS}

        for start in range(0, frame_count, window_size):
            end = min(start + window_size, frame_count)
            window_result = self.compare_window(
                motion1[start:end], motion2[start:end]
            )

            if window_result["lowest_similarity_joint"] is None:
                continue

            overall_scores.append(window_result["overall_motion_similarity"])
            for entry in window_result["joint_motion_similarity"]:
                joint_score_lists[entry["joint"]].append(entry["score"])

        if len(overall_scores) == 0:
            raise Exception("No comparable windows between the two motion profiles.")

        overall = float(np.mean(overall_scores))

        joint_scores_map = {
            part: float(np.mean(scores)) if scores else 0.0
            for part, scores in joint_score_lists.items()
        }
        joint_scores_array = np.array(
            [joint_scores_map[part] for part in BODY_PARTS]
        )
        lowest_index = int(np.argmin(joint_scores_array))
        lowest_joint = BODY_PARTS[lowest_index]
        lowest_score = float(joint_scores_array[lowest_index])

        result = {
            "overall_motion_similarity": overall,
            "joint_motion_similarity": {
                part: round(score, 2) for part, score in joint_scores_map.items()
            },
            "lowest_similarity_joint": lowest_joint,
            "lowest_joint_score": lowest_score,
            "feedback": self.feedback(lowest_joint, lowest_score),
        }

        similarity_dir = os.path.join(output_folder, "similarity")
        os.makedirs(similarity_dir, exist_ok=True)

        with open(os.path.join(similarity_dir, "motion_similarity.json"), "w") as f:
            json.dump(result, f, indent=4)

        print()
        print(f"Overall Motion Similarity : {overall:.2f}%")
        print("Lowest Similarity Joint :", lowest_joint)
        print("Feedback :", result["feedback"])

        return result

    # ------------------------------------------------------------------
    # Drawing / overlay
    # ------------------------------------------------------------------

    def draw_motion_paths(
        self,
        frame: np.ndarray,
        reference_window: Optional[MotionWindow],
        current_window: Optional[MotionWindow],
    ) -> np.ndarray:
        """
        Draw the reference motion trails (gray) and current motion trails
        (blue) for every joint onto a video frame.

        Args:
            frame: BGR image (as from OpenCV / webcam capture) to draw on.
            reference_window: Cached reference motion window.
            current_window: Current live motion window.

        Returns:
            The annotated frame (same array, modified in place, also
            returned for convenience).
        """
        if cv2 is None:
            raise RuntimeError(
                "OpenCV (cv2) is required for draw_motion_paths() but is not installed."
            )

        gray = (160, 160, 160)
        blue = (255, 120, 0)

        ref_arr = self._to_array(reference_window)
        cur_arr = self._to_array(current_window)

        if ref_arr is not None:
            self._draw_paths(frame, ref_arr, gray)
        if cur_arr is not None:
            self._draw_paths(frame, cur_arr, blue)

        return frame

    @staticmethod
    def _draw_paths(frame: np.ndarray, window: np.ndarray, color) -> None:
        """Draw each joint's raw-pixel trajectory as a polyline, in place."""
        num_frames, num_joints, _ = window.shape
        if num_frames < 2:
            return

        for joint_index in range(num_joints):
            points = window[:, joint_index, :].astype(int)
            for i in range(1, num_frames):
                cv2.line(
                    frame,
                    (int(points[i - 1][0]), int(points[i - 1][1])),
                    (int(points[i][0]), int(points[i][1])),
                    color,
                    2,
                )