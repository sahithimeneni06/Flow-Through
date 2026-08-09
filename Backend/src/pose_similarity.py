"""
pose_similarity.py

Production-grade pose similarity engine.

Supports two modes:
    1. Offline  -> compare(previous_json, current_json)
    2. Realtime -> compare_frame(reference_pose, current_pose)

Designed to sit inside a realtime pipeline:

    Reference Pose (cached in RAM by Pipeline.initialize)
        -> Current Pose (webcam, per-frame)
        -> PoseSimilarity.compare_frame()
        -> Continuity score / feedback
        -> draw_overlay()
        -> Frontend (Flask + SocketIO)

No file I/O happens inside compare_frame() or draw_overlay(). Only the
offline compare() method touches disk, and it does so by internally
calling compare_frame() per frame so there is a single source of truth
for the comparison math.
"""

import os
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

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

# Skeleton connections used purely for drawing the overlay.
JOINT_CONNECTIONS: List[Tuple[str, str]] = [
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]

# Human-readable labels used for generated feedback text.
_READABLE_JOINT: Dict[str, str] = {
    part: part.replace("_", " ") for part in BODY_PARTS
}

_EMPTY_FRAME_RESULT: Dict[str, Any] = {
    "similarity": 0.0,
    "joint_similarity": [],
    "weakest_joint": None,
    "weakest_score": 0.0,
    "feedback": "No pose detected.",
}


class PoseSimilarity:
    """Computes pose similarity in both offline and realtime modes."""

    def __init__(self, threshold: float = 70.0) -> None:
        """
        Args:
            threshold: Per-joint similarity score (0-100) above which a
                joint is considered "matching" for overlay coloring and
                feedback purposes.
        """
        self.threshold = threshold

    # ------------------------------------------------------------------
    # Extraction / normalization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def extract_keypoints(pose_frame: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
        """
        Extract an ordered (len(BODY_PARTS), 2) array of (x, y) points
        from a single pose frame dict.

        A pose frame is expected to look like:
            {"people": [{"keypoints": {"nose": {"x": .., "y": ..}, ...}}]}

        This is the same shape as one entry of the "frames" list in the
        offline JSON profiles, and also the expected shape of the dict
        returned by PoseDetector.process_frame().

        Returns:
            np.ndarray of shape (17, 2), or None if the pose is missing,
            has no detected people, or is missing any required joint.
        """
        if not pose_frame:
            return None

        people = pose_frame.get("people")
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

    @staticmethod
    def normalize(points: np.ndarray) -> np.ndarray:
        """
        Center a pose on its centroid and scale it to unit size so that
        comparisons are invariant to position and overall body size.

        Args:
            points: (N, 2) array of keypoint coordinates.

        Returns:
            (N, 2) normalized array. If the pose has zero spread, the
            centered (but unscaled) points are returned.
        """
        center = points.mean(axis=0)
        centered = points - center
        scale = np.max(np.linalg.norm(centered, axis=1))
        if scale == 0:
            return centered
        return centered / scale

    # ------------------------------------------------------------------
    # Core comparison math
    # ------------------------------------------------------------------

    @staticmethod
    def compute_joint_distances(pose1: np.ndarray, pose2: np.ndarray) -> np.ndarray:
        """Vectorized per-joint Euclidean distance between two normalized poses."""
        return np.linalg.norm(pose1 - pose2, axis=1)

    @staticmethod
    def compute_joint_similarity(distances: np.ndarray) -> np.ndarray:
        """Convert per-joint distances into 0-100 similarity scores."""
        return np.clip(100.0 * (1.0 - distances), 0.0, 100.0)

    @staticmethod
    def compute_overall_similarity(distances: np.ndarray) -> float:
        """Convert mean joint distance into a single 0-100 similarity score."""
        if distances.size == 0:
            return 0.0
        return float(max(0.0, 100.0 * (1.0 - np.mean(distances))))

    @staticmethod
    def find_weakest_joint(
        joint_scores: Dict[str, float]
    ) -> Tuple[Optional[str], float]:
        """Return the (joint_name, score) pair with the lowest similarity score."""
        if not joint_scores:
            return None, 0.0
        weakest = min(joint_scores, key=joint_scores.get)
        return weakest, joint_scores[weakest]

    def generate_feedback(self, weakest_joint: Optional[str], weakest_score: float) -> str:
        """
        Produce a short, human-readable coaching cue based on the
        weakest joint and its score.
        """
        if weakest_joint is None:
            return "No pose detected."
        if weakest_score >= self.threshold:
            return "Great form! Keep it up."
        readable = _READABLE_JOINT.get(weakest_joint, weakest_joint.replace("_", " "))
        return f"Adjust your {readable}."

    # ------------------------------------------------------------------
    # Realtime API
    # ------------------------------------------------------------------

    def compare_frame(
        self,
        reference_pose: Optional[Dict[str, Any]],
        current_pose: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Compare a single cached reference pose against a single current
        (e.g. webcam) pose. This is the realtime entry point and is also
        reused internally by compare() for offline processing.

        Args:
            reference_pose: Output of PoseDetector.process_frame() for
                the cached reference frame.
            current_pose: Output of PoseDetector.process_frame() for the
                current live frame.

        Returns:
            {
                "similarity": float,
                "joint_similarity": [{"joint": str, "score": float, "status": str}, ...],
                "weakest_joint": str | None,
                "weakest_score": float,
                "feedback": str
            }
            Never raises -- invalid/missing input yields a zero-similarity
            result instead of an exception.
        """
        try:
            pose1 = self.extract_keypoints(reference_pose)
            pose2 = self.extract_keypoints(current_pose)

            if pose1 is None or pose2 is None:
                return dict(_EMPTY_FRAME_RESULT)

            pose1 = self.normalize(pose1)
            pose2 = self.normalize(pose2)

            distances = self.compute_joint_distances(pose1, pose2)
            joint_scores = self.compute_joint_similarity(distances)

            joint_score_map = {
                part: float(score) for part, score in zip(BODY_PARTS, joint_scores)
            }
            weakest_joint, weakest_score = self.find_weakest_joint(joint_score_map)
            overall = self.compute_overall_similarity(distances)
            feedback = self.generate_feedback(weakest_joint, weakest_score)

            joint_similarity = [
                {
                    "joint": part,
                    "score": round(joint_score_map[part], 2),
                    "status": "green" if joint_score_map[part] >= self.threshold else "red",
                }
                for part in BODY_PARTS
            ]

            return {
                "similarity": round(overall, 2),
                "joint_similarity": joint_similarity,
                "weakest_joint": weakest_joint,
                "weakest_score": round(weakest_score, 2),
                "feedback": feedback,
            }

        except (KeyError, TypeError, ValueError, AttributeError):
            # Any malformed input degrades gracefully rather than crashing
            # the realtime pipeline.
            return dict(_EMPTY_FRAME_RESULT)

    # ------------------------------------------------------------------
    # Offline API (backward compatible)
    # ------------------------------------------------------------------

    def compare(
        self,
        previous_profile: str,
        current_profile: str,
        output_folder: str = "output",
    ) -> Dict[str, Any]:
        """
        Offline comparison across two full pose-profile JSON files.

        Signature and on-disk output format are unchanged from the
        original implementation. Internally this now delegates all
        per-frame math to compare_frame() so there is only one
        implementation of the comparison logic.
        """
        with open(previous_profile) as f:
            previous = json.load(f)

        with open(current_profile) as f:
            current = json.load(f)

        previous_frames = previous["frames"]
        current_frames = current["frames"]
        frame_count = min(len(previous_frames), len(current_frames))

        overall_scores: List[float] = []
        joint_score_lists: Dict[str, List[float]] = {part: [] for part in BODY_PARTS}

        for frame_id in range(frame_count):
            result = self.compare_frame(previous_frames[frame_id], current_frames[frame_id])

            if result["weakest_joint"] is None:
                # No comparable pose in this frame pair -- skip, matching
                # the original behavior of ignoring undetected frames.
                continue

            overall_scores.append(result["similarity"])
            for entry in result["joint_similarity"]:
                joint_score_lists[entry["joint"]].append(entry["score"])

        if len(overall_scores) == 0:
            raise Exception(
                "No comparable frames with a detected person in both profiles."
            )

        average_similarity = float(np.mean(overall_scores))

        joint_similarity = {
            part: float(np.mean(scores)) if scores else 0.0
            for part, scores in joint_score_lists.items()
        }

        weakest_joint, _ = self.find_weakest_joint(joint_similarity)

        result = {
            "similarity": round(average_similarity, 2),
            "joint_similarity": {
                part: round(score, 2) for part, score in joint_similarity.items()
            },
            "weakest_joint": weakest_joint,
        }

        similarity_dir = os.path.join(output_folder, "similarity")
        os.makedirs(similarity_dir, exist_ok=True)

        with open(os.path.join(similarity_dir, "pose_similarity.json"), "w") as f:
            json.dump(result, f, indent=4)

        print()
        print(f"Pose Similarity : {result['similarity']:.2f}%")
        print(f"Weakest Joint   : {weakest_joint}")

        return result

    # ------------------------------------------------------------------
    # Drawing / overlay
    # ------------------------------------------------------------------

    def draw_overlay(
        self,
        frame: np.ndarray,
        reference_pose: Optional[Dict[str, Any]],
        current_pose: Optional[Dict[str, Any]],
    ) -> np.ndarray:
        """
        Draw the reference skeleton (gray) and the current skeleton
        (green/red per joint threshold) onto a video frame.

        Args:
            frame: BGR image (as from OpenCV / webcam capture) to draw on.
            reference_pose: Cached reference pose dict for this frame.
            current_pose: Current live pose dict.

        Returns:
            The annotated frame (same array, modified in place, also
            returned for convenience).
        """
        if cv2 is None:
            raise RuntimeError(
                "OpenCV (cv2) is required for draw_overlay() but is not installed."
            )

        ref_points = self.extract_keypoints(reference_pose)
        cur_points = self.extract_keypoints(current_pose)

        gray = (160, 160, 160)
        green = (0, 200, 0)
        red = (0, 0, 220)

        # Reference skeleton, drawn in gray, unscaled (raw pixel coords).
        if ref_points is not None:
            self._draw_skeleton(frame, ref_points, gray, {p: gray for p in BODY_PARTS})

        # Current skeleton, colored per-joint by similarity to reference.
        if cur_points is not None:
            joint_colors = {part: green for part in BODY_PARTS}

            if ref_points is not None:
                norm_ref = self.normalize(ref_points)
                norm_cur = self.normalize(cur_points)
                distances = self.compute_joint_distances(norm_ref, norm_cur)
                scores = self.compute_joint_similarity(distances)
                joint_colors = {
                    part: (green if score >= self.threshold else red)
                    for part, score in zip(BODY_PARTS, scores)
                }

            self._draw_skeleton(frame, cur_points, green, joint_colors)

        return frame

    @staticmethod
    def _draw_skeleton(
        frame: np.ndarray,
        points: np.ndarray,
        line_color: Tuple[int, int, int],
        joint_colors: Dict[str, Tuple[int, int, int]],
    ) -> None:
        """Draw skeleton connections and joint dots onto frame in place."""
        index_of = {part: i for i, part in enumerate(BODY_PARTS)}

        for part_a, part_b in JOINT_CONNECTIONS:
            pt_a = points[index_of[part_a]]
            pt_b = points[index_of[part_b]]
            cv2.line(
                frame,
                (int(pt_a[0]), int(pt_a[1])),
                (int(pt_b[0]), int(pt_b[1])),
                line_color,
                2,
            )

        for part, idx in index_of.items():
            x, y = points[idx]
            color = joint_colors.get(part, line_color)
            cv2.circle(frame, (int(x), int(y)), 4, color, -1)