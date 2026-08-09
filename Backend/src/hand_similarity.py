"""
hand_similarity.py

Hand continuity / alignment comparison engine.

Supports two modes:

1. Offline batch comparison from two hand_profile.json files
   (previous recording vs. current recording), via `compare()`.

2. Realtime, per-frame comparison against a cached reference
   hand set (produced once from the reference video and held in
   RAM), via `compare_frame()`. This path never touches disk and
   is intended to run inside a live webcam loop.

Both paths share the same underlying landmark extraction,
normalization, distance and feedback logic so behavior never
drifts between offline and realtime.

Hands are matched by label ("Left" / "Right"), each hand has 21
MediaPipe Hands landmarks, and 0, 1, or 2 hands may be present in
any given frame.
"""

import os
import json
import numpy as np
from typing import Any, Dict, List, Optional, Tuple


class HandSimilarity:
    """
    Computes similarity/continuity between a reference hand set and
    a current hand set using all 21 MediaPipe Hands landmarks per
    hand, normalized by wrist position and palm scale.

    Public API:
        compare(previous_json, current_json)  -> offline, file based
        compare_frame(reference_hands, current_hands) -> realtime, in-memory
        draw_overlay(frame, reference_hands, current_hands) -> annotated frame
    """

    NUM_LANDMARKS = 21
    WRIST_INDEX = 0
    MIDDLE_MCP_INDEX = 9  # used to derive palm scale

    # Threshold below which a hand is considered well-aligned.
    HAND_MISMATCH_THRESHOLD = 0.18

    # Standard MediaPipe Hands landmark connections (21-point model).
    HAND_CONNECTIONS: List[Tuple[int, int]] = [
        (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
        (0, 5), (5, 6), (6, 7), (7, 8),          # index
        (5, 9), (9, 10), (10, 11), (11, 12),     # middle
        (9, 13), (13, 14), (14, 15), (15, 16),   # ring
        (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
        (0, 17),                                 # palm base
    ]

    # Colors used by draw_overlay (BGR, for OpenCV).
    COLOR_REFERENCE = (160, 160, 160)  # gray
    COLOR_CURRENT = (0, 200, 0)        # green
    COLOR_BAD = (0, 0, 255)            # red

    def __init__(self) -> None:
        pass

    # ------------------------------------------------------------------
    # Extraction
    # ------------------------------------------------------------------

    def extract_hand(self, hand: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
        """
        Pull the 21 landmark points out of a single hand dict and
        return them as an (21, 2) float array.

        Returns None if the hand is missing, malformed, has the
        wrong landmark count, or contains non-finite values.
        """
        if not hand:
            return None

        landmarks = hand.get("landmarks")
        if not landmarks or len(landmarks) != self.NUM_LANDMARKS:
            return None

        try:
            points = np.array(
                [[p["x"], p["y"]] for p in landmarks],
                dtype=np.float64,
            )
        except (KeyError, TypeError):
            return None

        if not np.all(np.isfinite(points)):
            return None

        return points

    @staticmethod
    def _hands_by_label(
        hands: Optional[List[Dict[str, Any]]]
    ) -> Dict[str, Dict[str, Any]]:
        """Index a list of hand dicts by their 'label' ('Left'/'Right')."""
        indexed: Dict[str, Dict[str, Any]] = {}
        if not hands:
            return indexed
        for hand in hands:
            label = hand.get("label")
            if label in ("Left", "Right"):
                indexed[label] = hand
        return indexed

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    def normalize(self, points: np.ndarray) -> Optional[np.ndarray]:
        """
        Center points on the wrist landmark and scale by palm size
        (wrist-to-middle-finger-MCP distance), so comparisons are
        invariant to hand position and size in frame. Falls back to
        max-distance scaling if palm distance is degenerate.
        """
        if points is None or points.shape[0] != self.NUM_LANDMARKS:
            return None

        wrist = points[self.WRIST_INDEX]
        centered = points - wrist

        palm_scale = np.linalg.norm(centered[self.MIDDLE_MCP_INDEX])

        if palm_scale == 0 or not np.isfinite(palm_scale):
            palm_scale = np.max(np.linalg.norm(centered, axis=1))

        if palm_scale == 0 or not np.isfinite(palm_scale):
            return None

        return centered / palm_scale

    # ------------------------------------------------------------------
    # Single hand comparison
    # ------------------------------------------------------------------

    def compare_single_hand(
        self,
        reference_hand: Optional[Dict[str, Any]],
        current_hand: Optional[Dict[str, Any]],
    ) -> Tuple[Optional[float], Optional[float], Optional[np.ndarray]]:
        """
        Compare one reference hand against one current hand.

        Returns (similarity, distance, per_point_distances). Any of
        these may be None if either hand is missing or invalid.
        """
        ref_raw = self.extract_hand(reference_hand)
        cur_raw = self.extract_hand(current_hand)

        if ref_raw is None or cur_raw is None:
            return None, None, None

        ref_points = self.normalize(ref_raw)
        cur_points = self.normalize(cur_raw)

        if ref_points is None or cur_points is None:
            return None, None, None

        per_point = np.linalg.norm(ref_points - cur_points, axis=1)
        distance = float(np.mean(per_point))

        if not np.isfinite(distance):
            return None, None, None

        similarity = max(0.0, 100.0 * (1.0 - distance))
        return similarity, distance, per_point

    # ------------------------------------------------------------------
    # Feedback
    # ------------------------------------------------------------------

    def generate_feedback(
        self,
        ref_by_label: Dict[str, Dict[str, Any]],
        cur_by_label: Dict[str, Dict[str, Any]],
        hand_results: Dict[str, Tuple[Optional[float], Optional[float], Optional[np.ndarray]]],
    ) -> str:
        """
        Translate hand presence/absence and per-hand mismatch into a
        short, actionable instruction. Missing-hand feedback takes
        priority over alignment feedback.
        """
        for label in ("Left", "Right"):
            expected = label in ref_by_label
            present = label in cur_by_label
            if expected and not present:
                return f"Show your {label.lower()} hand."

        for label in ("Left", "Right"):
            similarity, distance, per_point = hand_results.get(label, (None, None, None))
            if similarity is None:
                continue

            if distance is not None and distance > self.HAND_MISMATCH_THRESHOLD:
                ref_hand = ref_by_label.get(label)
                cur_hand = cur_by_label.get(label)
                ref_raw = self.extract_hand(ref_hand)
                cur_raw = self.extract_hand(cur_hand)

                if ref_raw is not None and cur_raw is not None:
                    vertical_offset = (
                        cur_raw[self.WRIST_INDEX][1] - ref_raw[self.WRIST_INDEX][1]
                    )
                    if vertical_offset > 0.06:
                        return f"Raise {label.lower()} hand."
                    if vertical_offset < -0.06:
                        return f"Lower {label.lower()} hand."

                    # Check rotation via wrist -> middle-MCP vector angle.
                    ref_vec = ref_raw[self.MIDDLE_MCP_INDEX] - ref_raw[self.WRIST_INDEX]
                    cur_vec = cur_raw[self.MIDDLE_MCP_INDEX] - cur_raw[self.WRIST_INDEX]
                    ref_angle = np.arctan2(ref_vec[1], ref_vec[0])
                    cur_angle = np.arctan2(cur_vec[1], cur_vec[0])
                    angle_diff = abs(np.degrees(ref_angle - cur_angle))
                    angle_diff = min(angle_diff, 360 - angle_diff)
                    if angle_diff > 20:
                        return "Rotate your palm."

                return "Open your fingers."

        return "Good hand alignment."

    # ------------------------------------------------------------------
    # Realtime API
    # ------------------------------------------------------------------

    def compare_frame(
        self,
        reference_hands: Optional[Dict[str, Any]],
        current_hands: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Compare a single realtime frame's hands against the cached
        reference hands. Pure in-memory, no disk I/O. Designed to
        run well under 1ms/frame.

        reference_hands / current_hands are expected to look like:
            {"hands": [{"label": "Left", "bbox": {...}, "landmarks": [21]}]}

        Returns:
            {
                "similarity": float,
                "left_hand": float | None,
                "right_hand": float | None,
                "feedback": str
            }
        """
        try:
            ref_list = (reference_hands or {}).get("hands", [])
            cur_list = (current_hands or {}).get("hands", [])

            ref_by_label = self._hands_by_label(ref_list)
            cur_by_label = self._hands_by_label(cur_list)

            if not ref_by_label:
                return self._not_detected()

            hand_results: Dict[str, Tuple[Optional[float], Optional[float], Optional[np.ndarray]]] = {}
            scores: List[float] = []

            for label in ("Left", "Right"):
                if label not in ref_by_label:
                    continue

                ref_hand = ref_by_label.get(label)
                cur_hand = cur_by_label.get(label)

                similarity, distance, per_point = self.compare_single_hand(ref_hand, cur_hand)
                hand_results[label] = (similarity, distance, per_point)

                if similarity is None:
                    # Expected hand missing or invalid -> counts as 0
                    scores.append(0.0)
                else:
                    scores.append(similarity)

            if not scores:
                return self._not_detected()

            overall = float(np.mean(scores))
            feedback_msg = self.generate_feedback(ref_by_label, cur_by_label, hand_results)

            left_score = hand_results.get("Left", (None, None, None))[0]
            right_score = hand_results.get("Right", (None, None, None))[0]

            return {
                "similarity": round(overall, 2),
                "left_hand": round(left_score, 2) if left_score is not None else None,
                "right_hand": round(right_score, 2) if right_score is not None else None,
                "feedback": feedback_msg,
            }

        except Exception:
            # Never crash the realtime loop.
            return self._not_detected()

    @staticmethod
    def _not_detected() -> Dict[str, Any]:
        return {
            "similarity": 0,
            "left_hand": None,
            "right_hand": None,
            "feedback": "Hands not detected.",
        }

    # ------------------------------------------------------------------
    # Overlay drawing
    # ------------------------------------------------------------------

    def draw_overlay(
        self,
        frame: "np.ndarray",
        reference_hands: Optional[Dict[str, Any]],
        current_hands: Optional[Dict[str, Any]],
    ) -> "np.ndarray":
        """
        Draw reference hand landmarks (gray), current hand landmarks
        (green), and bad/mismatched landmarks (red) onto `frame`,
        including MediaPipe hand connection lines.

        Requires OpenCV (cv2); imported lazily so this module has no
        hard dependency on it for offline/JSON-only use.

        Returns the annotated frame (same array, modified in place).
        """
        try:
            import cv2
        except ImportError:
            return frame

        if frame is None:
            return frame

        ref_by_label = self._hands_by_label((reference_hands or {}).get("hands", []))
        cur_by_label = self._hands_by_label((current_hands or {}).get("hands", []))

        if not ref_by_label and not cur_by_label:
            return frame

        h, w = frame.shape[:2]

        def to_pixels(points: np.ndarray) -> np.ndarray:
            px = points.copy()
            if np.max(px) <= 1.0:
                px[:, 0] *= w
                px[:, 1] *= h
            return px.astype(int)

        def draw_hand(points_px: np.ndarray, color, bad_indices: Optional[set] = None) -> None:
            bad_indices = bad_indices or set()
            for a, b in self.HAND_CONNECTIONS:
                cv2.line(frame, tuple(points_px[a]), tuple(points_px[b]), color, 1)
            for i, p in enumerate(points_px):
                point_color = self.COLOR_BAD if i in bad_indices else color
                cv2.circle(frame, tuple(p), 3, point_color, -1)

        for label, ref_hand in ref_by_label.items():
            ref_raw = self.extract_hand(ref_hand)
            if ref_raw is not None:
                draw_hand(to_pixels(ref_raw), self.COLOR_REFERENCE)

        for label, cur_hand in cur_by_label.items():
            cur_raw = self.extract_hand(cur_hand)
            if cur_raw is None:
                continue

            bad_indices: set = set()
            ref_hand = ref_by_label.get(label)
            if ref_hand is not None:
                _, _, per_point = self.compare_single_hand(ref_hand, cur_hand)
                if per_point is not None:
                    bad_indices = set(
                        int(i) for i in np.where(per_point > self.HAND_MISMATCH_THRESHOLD)[0]
                    )

            draw_hand(to_pixels(cur_raw), self.COLOR_CURRENT, bad_indices)

        return frame

    # ------------------------------------------------------------------
    # Offline API (backward compatible)
    # ------------------------------------------------------------------

    @staticmethod
    def _frame_to_hands(profile: Dict[str, Any], frame_index: int) -> Optional[Dict[str, Any]]:
        """Adapt a profile["frames"][i] entry into a hands dict compatible
        with compare_frame(), i.e. {"hands": [...]}."""
        frames = profile.get("frames", [])
        if frame_index >= len(frames):
            return None

        frame = frames[frame_index]
        return {"hands": frame.get("hands", [])}

    def compare(
        self,
        previous_profile: str,
        current_profile: str,
        output_folder: str = "output",
    ) -> Dict[str, Any]:
        """
        Offline comparison between two hand_profile.json files.
        Loads both, walks matching frame indices, and internally
        delegates each frame to compare_frame() so offline and
        realtime scoring logic never diverge. Writes
        hand_similarity.json and returns the summary result.
        """
        try:
            with open(previous_profile) as f:
                previous = json.load(f)
            with open(current_profile) as f:
                current = json.load(f)
        except (OSError, json.JSONDecodeError):
            result = {"similarity": 0, "feedback": "Hands not detected."}
            self._write_result(result, output_folder)
            return result

        frame_count = min(len(previous.get("frames", [])), len(current.get("frames", [])))

        per_frame_results: List[Dict[str, Any]] = []

        for frame_id in range(frame_count):
            ref_hands = self._frame_to_hands(previous, frame_id)
            cur_hands = self._frame_to_hands(current, frame_id)

            if ref_hands is None or cur_hands is None:
                continue

            frame_result = self.compare_frame(ref_hands, cur_hands)

            if frame_result["similarity"] > 0:
                per_frame_results.append(frame_result)

        if not per_frame_results:
            overall = 0.0
        else:
            overall = float(
                np.mean([r["similarity"] for r in per_frame_results])
            )

        result = {"similarity": round(overall, 2)}

        self._write_result(result, output_folder)

        print()
        print(f"Hand Similarity : {overall:.2f}%")

        return result

    @staticmethod
    def _write_result(result: Dict[str, Any], output_folder: str) -> None:
        out_dir = os.path.join(output_folder, "similarity")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "hand_similarity.json"), "w") as f:
            json.dump(result, f, indent=4)