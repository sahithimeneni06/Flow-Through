"""
face_similarity.py

Face continuity / alignment comparison engine.

Supports two modes:

1. Offline batch comparison from two face_profile.json files
   (previous recording vs. current recording), via `compare()`.

2. Realtime, per-frame comparison against a cached reference
   face (produced once from the reference video and held in
   RAM), via `compare_frame()`. This path never touches disk
   and is intended to run inside a live webcam loop.

Both paths share the same underlying landmark extraction,
normalization, distance and feedback logic so behavior never
drifts between offline and realtime.
"""

import os
import json
import numpy as np
from typing import Any, Dict, List, Optional, Tuple


class FaceSimilarity:
    """
    Computes similarity/continuity between a reference face and
    a current face using a weighted subset of MediaPipe FaceMesh
    landmarks (468-point model).

    Public API:
        compare(previous_json, current_json)  -> offline, file based
        compare_frame(reference_face, current_face) -> realtime, in-memory
        draw_overlay(frame, reference_face, current_face) -> annotated frame
    """

    # Weighted landmark regions. Each region contributes a
    # weight to the final distance score so that, e.g., eye
    # misalignment matters more than jaw noise.
    LANDMARK_REGIONS: Dict[str, Dict[str, Any]] = {
        "left_eye": {
            "indices": [33, 133, 160, 159, 158, 153, 144],
            "weight": 1.4,
        },
        "right_eye": {
            "indices": [362, 263, 387, 386, 385, 380, 373],
            "weight": 1.4,
        },
        "nose": {
            "indices": [1, 2, 4, 5, 6],
            "weight": 1.0,
        },
        "mouth": {
            "indices": [61, 291, 13, 14, 78, 308],
            "weight": 1.2,
        },
        "jaw": {
            "indices": [152, 234, 454, 10],
            "weight": 0.8,
        },
    }

    # Threshold below which a region is considered "mismatched"
    # for feedback / overlay purposes (in normalized units).
    REGION_MISMATCH_THRESHOLD = 0.12

    # Colors used by draw_overlay (BGR, for OpenCV).
    COLOR_REFERENCE = (160, 160, 160)   # gray
    COLOR_CURRENT = (0, 200, 0)         # green
    COLOR_MISMATCH = (0, 0, 255)        # red

    def __init__(self) -> None:
        # Flatten region indices once for fast repeated access.
        self._all_indices: List[int] = []
        self._region_slices: Dict[str, Tuple[int, int]] = {}
        self._region_weights: List[float] = []

        cursor = 0
        for name, region in self.LANDMARK_REGIONS.items():
            indices = region["indices"]
            start = cursor
            end = cursor + len(indices)
            self._all_indices.extend(indices)
            self._region_slices[name] = (start, end)
            self._region_weights.append(region["weight"])
            cursor = end

        # Per-point weight vector, expanded from per-region weights.
        weights = np.ones(len(self._all_indices), dtype=np.float64)
        for (name, region), (start, end) in zip(
            self.LANDMARK_REGIONS.items(), self._region_slices.values()
        ):
            weights[start:end] = region["weight"]
        self._point_weights = weights

    # ------------------------------------------------------------------
    # Landmark extraction
    # ------------------------------------------------------------------

    def extract_points(
        self, landmarks: Optional[List[Dict[str, float]]]
    ) -> Optional[np.ndarray]:
        """
        Pull the weighted landmark subset out of a full 468-point
        landmark list and return it as an (N, 2) float array.

        Returns None if landmarks are missing, too short, or
        contain non-finite values.
        """
        if not landmarks:
            return None

        try:
            max_index = self._all_indices[-1]
            if len(landmarks) <= max_index:
                return None

            points = np.array(
                [
                    [landmarks[i]["x"], landmarks[i]["y"]]
                    for i in self._all_indices
                ],
                dtype=np.float64,
            )
        except (KeyError, TypeError, IndexError):
            return None

        if not np.all(np.isfinite(points)):
            return None

        return points

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    def normalize(self, points: np.ndarray) -> Optional[np.ndarray]:
        """
        Center points on their centroid and scale by the max
        distance from that centroid, so comparisons are invariant
        to face position and size in frame (never compare raw
        pixel coordinates).
        """
        if points is None or points.size == 0:
            return None

        center = points.mean(axis=0)
        centered = points - center

        scale = np.max(np.linalg.norm(centered, axis=1))
        if scale == 0 or not np.isfinite(scale):
            return None

        return centered / scale

    # ------------------------------------------------------------------
    # Distance
    # ------------------------------------------------------------------

    def compute_distance(
        self, ref_points: np.ndarray, cur_points: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        """
        Compute the weighted mean per-point distance between two
        normalized point sets, plus the raw per-point distances
        (used for region-level feedback and overlay highlighting).

        Returns (overall_distance, per_point_distances).
        """
        diffs = np.linalg.norm(ref_points - cur_points, axis=1)
        weighted = diffs * self._point_weights
        overall = float(np.sum(weighted) / np.sum(self._point_weights))
        return overall, diffs

    def _region_distances(self, per_point_distances: np.ndarray) -> Dict[str, float]:
        """Average the per-point distances within each named region."""
        result = {}
        for name, (start, end) in self._region_slices.items():
            result[name] = float(np.mean(per_point_distances[start:end]))
        return result

    # ------------------------------------------------------------------
    # Feedback
    # ------------------------------------------------------------------

    def feedback(
        self,
        ref_points: np.ndarray,
        cur_points: np.ndarray,
        region_distances: Dict[str, float],
    ) -> str:
        """
        Translate geometric mismatch into a short, actionable
        instruction. Checks coarse positional/rotational offset
        first, then falls back to the worst mismatched region.
        """
        ref_center = ref_points.mean(axis=0)
        cur_center = cur_points.mean(axis=0)
        offset = cur_center - ref_center

        # Vertical offset (y grows downward in image coordinates).
        if abs(offset[1]) > 0.08 and abs(offset[1]) >= abs(offset[0]):
            return "Lower your head." if offset[1] < 0 else "Raise your head."

        # Horizontal offset.
        if abs(offset[0]) > 0.08:
            return "Move slightly right." if offset[0] < 0 else "Move slightly left."

        # Rotation proxy: compare eye-line slope between reference and current.
        ref_eye_vec = ref_points[self._region_slices["right_eye"][0]] - \
            ref_points[self._region_slices["left_eye"][0]]
        cur_eye_vec = cur_points[self._region_slices["right_eye"][0]] - \
            cur_points[self._region_slices["left_eye"][0]]

        ref_angle = np.arctan2(ref_eye_vec[1], ref_eye_vec[0])
        cur_angle = np.arctan2(cur_eye_vec[1], cur_eye_vec[0])
        angle_diff = abs(np.degrees(ref_angle - cur_angle))
        angle_diff = min(angle_diff, 360 - angle_diff)

        if angle_diff > 12:
            return "Face camera directly."

        # Mouth-specific mismatch reads as an expression mismatch.
        if region_distances.get("mouth", 0.0) > self.REGION_MISMATCH_THRESHOLD:
            return "Match facial expression."

        # Any other region above threshold -> generic alignment note.
        worst_region = max(region_distances, key=region_distances.get)
        if region_distances[worst_region] > self.REGION_MISMATCH_THRESHOLD:
            return "Adjust face alignment."

        return "Good face alignment."

    # ------------------------------------------------------------------
    # Realtime API
    # ------------------------------------------------------------------

    def compare_frame(
        self,
        reference_face: Optional[Dict[str, Any]],
        current_face: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Compare a single realtime frame's face against the cached
        reference face. Pure in-memory, no disk I/O. Designed to
        run well under 1ms/frame.

        reference_face / current_face are expected to look like:
            {"bbox": {...}, "landmarks": [ {"x":..,"y":..}, ... ]}

        Returns:
            {"similarity": float, "distance": float, "feedback": str}
        """
        try:
            if not reference_face or not current_face:
                return self._not_detected()

            ref_landmarks = reference_face.get("landmarks")
            cur_landmarks = current_face.get("landmarks")

            ref_raw = self.extract_points(ref_landmarks)
            cur_raw = self.extract_points(cur_landmarks)

            if ref_raw is None or cur_raw is None:
                return self._not_detected()

            ref_points = self.normalize(ref_raw)
            cur_points = self.normalize(cur_raw)

            if ref_points is None or cur_points is None:
                return self._not_detected()

            distance, per_point = self.compute_distance(ref_points, cur_points)

            if not np.isfinite(distance):
                return self._not_detected()

            similarity = max(0.0, 100.0 * (1.0 - distance))
            region_distances = self._region_distances(per_point)
            msg = self.feedback(ref_points, cur_points, region_distances)

            return {
                "similarity": round(float(similarity), 2),
                "distance": round(float(distance), 4),
                "feedback": msg,
            }

        except Exception:
            # Never crash the realtime loop.
            return self._not_detected()

    @staticmethod
    def _not_detected() -> Dict[str, Any]:
        return {
            "similarity": 0,
            "distance": None,
            "feedback": "Face not detected.",
        }

    # ------------------------------------------------------------------
    # Overlay drawing
    # ------------------------------------------------------------------

    def draw_overlay(
        self,
        frame: "np.ndarray",
        reference_face: Optional[Dict[str, Any]],
        current_face: Optional[Dict[str, Any]],
    ) -> "np.ndarray":
        """
        Draw reference landmarks (gray), current landmarks (green),
        and highlight mismatched regions (red) directly onto `frame`.

        Requires OpenCV (cv2); imported lazily so this module has
        no hard dependency on it for offline/JSON-only use.

        Returns the annotated frame (same array, modified in place).
        """
        try:
            import cv2
        except ImportError:
            return frame

        if frame is None:
            return frame

        if not reference_face or not current_face:
            return frame

        ref_landmarks = reference_face.get("landmarks")
        cur_landmarks = current_face.get("landmarks")

        ref_raw = self.extract_points(ref_landmarks)
        cur_raw = self.extract_points(cur_landmarks)

        if ref_raw is None or cur_raw is None:
            return frame

        h, w = frame.shape[:2]

        # Draw raw (un-normalized, pixel-space) points for the overlay.
        def to_pixels(points: np.ndarray) -> np.ndarray:
            px = points.copy()
            # Landmarks are typically stored normalized [0,1]; scale
            # to pixel space if they look normalized, else use as-is.
            if np.max(px) <= 1.0:
                px[:, 0] *= w
                px[:, 1] *= h
            return px.astype(int)

        ref_px = to_pixels(ref_raw)
        cur_px = to_pixels(cur_raw)

        # Determine mismatched regions on normalized points.
        ref_norm = self.normalize(ref_raw)
        cur_norm = self.normalize(cur_raw)
        mismatched_indices = set()
        if ref_norm is not None and cur_norm is not None:
            _, per_point = self.compute_distance(ref_norm, cur_norm)
            region_distances = self._region_distances(per_point)
            for name, (start, end) in self._region_slices.items():
                if region_distances[name] > self.REGION_MISMATCH_THRESHOLD:
                    mismatched_indices.update(range(start, end))

        for i, p in enumerate(ref_px):
            cv2.circle(frame, tuple(p), 2, self.COLOR_REFERENCE, -1)

        for i, p in enumerate(cur_px):
            color = self.COLOR_MISMATCH if i in mismatched_indices else self.COLOR_CURRENT
            cv2.circle(frame, tuple(p), 3, color, -1)

        return frame

    # ------------------------------------------------------------------
    # Offline API (backward compatible)
    # ------------------------------------------------------------------

    def _frame_to_face(
        self, profile: Dict[str, Any], frame_index: int
    ) -> Optional[Dict[str, Any]]:
        """Adapt a profile["frames"][i] entry into a face dict compatible
        with compare_frame(), i.e. {"bbox":..., "landmarks":[...]}."""
        frames = profile.get("frames", [])
        if frame_index >= len(frames):
            return None

        frame = frames[frame_index]
        people = frame.get("people", [])
        if not people:
            return None

        person = people[0]
        return {
            "bbox": person.get("bbox", {}),
            "landmarks": person.get("landmarks", []),
        }

    def compare(
        self,
        previous_profile: str,
        current_profile: str,
        output_folder: str = "output",
    ) -> Dict[str, Any]:
        """
        Offline comparison between two face_profile.json files.
        Loads both, walks matching frame indices, and internally
        delegates each frame to compare_frame() so offline and
        realtime scoring logic never diverge. Writes
        face_similarity.json and returns the summary result.
        """
        try:
            with open(previous_profile) as f:
                previous = json.load(f)
            with open(current_profile) as f:
                current = json.load(f)
        except (OSError, json.JSONDecodeError):
            result = {"similarity": 0, "feedback": "Face not detected."}
            self._write_result(result, output_folder)
            return result

        frame_count = min(len(previous.get("frames", [])), len(current.get("frames", [])))

        per_frame_results: List[Dict[str, Any]] = []

        for frame_id in range(frame_count):
            ref_face = self._frame_to_face(previous, frame_id)
            cur_face = self._frame_to_face(current, frame_id)

            if ref_face is None or cur_face is None:
                continue

            frame_result = self.compare_frame(ref_face, cur_face)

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
        print(f"Face Similarity : {overall:.2f}%")

        return result

    @staticmethod
    def _write_result(result: Dict[str, Any], output_folder: str) -> None:
        out_dir = os.path.join(output_folder, "similarity")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "face_similarity.json"), "w") as f:
            json.dump(result, f, indent=4)