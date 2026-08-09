"""
background_similarity.py

Continuity detection module that scores how similar a "current" background
is to a "reference" background, using ORB feature matching, HSV histogram
correlation, and edge (Canny) structural comparison.

Supports two usage modes:

1. Offline batch comparison of two previously-generated JSON profiles
   via ``BackgroundSimilarity.compare()``.

2. Realtime, per-frame comparison against a cached in-RAM reference
   background via ``BackgroundSimilarity.compare_frame()``.

Both modes share the same scoring logic (extract_features / orb_similarity /
histogram_similarity / edge_similarity / overall_similarity / feedback) to
avoid duplicated code paths.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import cv2
import numpy as np


class BackgroundSimilarity:
    """Computes similarity between a reference background and a current one.

    A "background" is represented as a dictionary with the following keys
    (matching the structure produced by ``BackgroundDetector``):

        {
            "frame": np.ndarray,        # BGR image (optional, needed for drawing)
            "keypoints": [...],         # cv2.KeyPoint list
            "descriptors": np.ndarray,  # ORB descriptors
            "histogram": np.ndarray,    # normalized HSV histogram
            "edges": np.ndarray,        # Canny edge map
        }
    """

    #: Weighted contribution of each sub-score to the final similarity.
    FEATURE_WEIGHT: float = 0.50
    HISTOGRAM_WEIGHT: float = 0.25
    EDGE_WEIGHT: float = 0.25

    #: Score threshold (0-100) below which a sub-score is considered "low".
    FEEDBACK_THRESHOLD: float = 80.0

    def __init__(self, orb_features: int = 500) -> None:
        """Initialize and cache the ORB detector and BFMatcher.

        Caching these objects avoids repeated allocation on every frame,
        which matters for the <3ms/frame realtime target.

        Args:
            orb_features: Maximum number of ORB features to detect.
        """
        self._orb = cv2.ORB_create(nfeatures=orb_features)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    # ------------------------------------------------------------------
    # Feature extraction (used for building a background dict from a raw
    # frame, e.g. when only an image is available rather than a pre-built
    # cache entry).
    # ------------------------------------------------------------------
    def extract_features(self, frame: np.ndarray) -> Dict[str, Any]:
        """Extract keypoints, descriptors, histogram, and edges from a frame.

        Args:
            frame: A BGR image as a numpy array.

        Returns:
            A background dictionary with "frame", "keypoints",
            "descriptors", "histogram", and "edges". Fields that fail to
            compute are set to ``None`` rather than raising.
        """
        result: Dict[str, Any] = {
            "frame": frame,
            "keypoints": None,
            "descriptors": None,
            "histogram": None,
            "edges": None,
        }

        try:
            if frame is None or frame.size == 0:
                return result

            gray = (
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if frame.ndim == 3
                else frame
            )

            keypoints, descriptors = self._orb.detectAndCompute(gray, None)
            result["keypoints"] = keypoints
            result["descriptors"] = descriptors

            if frame.ndim == 3:
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                histogram = cv2.calcHist(
                    [hsv], [0, 1], None, [50, 60], [0, 180, 0, 256]
                )
                cv2.normalize(histogram, histogram, 0, 1, cv2.NORM_MINMAX)
                result["histogram"] = histogram

            result["edges"] = cv2.Canny(gray, 100, 200)
        except Exception:
            # Never crash feature extraction; return whatever was computed.
            pass

        return result

    # ------------------------------------------------------------------
    # Sub-scores
    # ------------------------------------------------------------------
    def orb_similarity(
        self, reference: Dict[str, Any], current: Dict[str, Any]
    ) -> float:
        """Compute ORB feature match ratio between two backgrounds (0-100)."""
        try:
            des1 = reference.get("descriptors")
            if des1 is None and "orb_descriptors" in reference:
                des1 = np.array(reference["orb_descriptors"], dtype=np.uint8) if reference["orb_descriptors"] else None
                
            des2 = current.get("descriptors")
            if des2 is None and "orb_descriptors" in current:
                des2 = np.array(current["orb_descriptors"], dtype=np.uint8) if current["orb_descriptors"] else None

            if des1 is None or des2 is None or len(des1) == 0 or len(des2) == 0:
                return 0.0

            matches = self._matcher.match(des1, des2)
            if not matches:
                return 0.0

            possible = min(len(des1), len(des2))
            if possible == 0:
                return 0.0

            ratio = len(matches) / possible
            return float(min(100.0, ratio * 100.0))
        except Exception:
            return 0.0

    def histogram_similarity(
        self, reference: Dict[str, Any], current: Dict[str, Any]
    ) -> float:
        """Compute HSV histogram correlation between two backgrounds (0-100)."""
        try:
            hist1 = reference.get("histogram")
            hist2 = current.get("histogram")

            if hist1 is None or hist2 is None:
                return 0.0

            hist1 = np.array(hist1, dtype=np.float32)
            hist2 = np.array(hist2, dtype=np.float32)

            score = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
            return float(max(0.0, score) * 100.0)
        except Exception:
            return 0.0

    def edge_similarity(
        self, reference: Dict[str, Any], current: Dict[str, Any]
    ) -> float:
        """Compute edge-map Intersection-over-Union between backgrounds (0-100)."""
        try:
            edges1 = reference.get("edges")
            edges2 = current.get("edges")

            if edges1 is None or edges2 is None:
                return 0.0

            edges1 = np.array(edges1, dtype=np.uint8)
            edges2 = np.array(edges2, dtype=np.uint8)

            if edges1.size == 0 or edges2.size == 0:
                return 0.0

            if edges1.shape != edges2.shape:
                edges2 = cv2.resize(edges2, (edges1.shape[1], edges1.shape[0]))

            mask1 = edges1 > 0
            mask2 = edges2 > 0

            union = np.logical_or(mask1, mask2).sum()
            if union == 0:
                return 100.0

            intersection = np.logical_and(mask1, mask2).sum()
            return float((intersection / union) * 100.0)
        except Exception:
            return 0.0

    def overall_similarity(
        self, feature_score: float, histogram_score: float, edge_score: float
    ) -> float:
        """Combine sub-scores into a single weighted similarity score."""
        return float(
            feature_score * self.FEATURE_WEIGHT
            + histogram_score * self.HISTOGRAM_WEIGHT
            + edge_score * self.EDGE_WEIGHT
        )

    def feedback(
        self, feature_score: float, histogram_score: float, edge_score: float
    ) -> str:
        """Return a human-readable explanation for the lowest sub-score."""
        if feature_score < self.FEEDBACK_THRESHOLD:
            return "Camera moved."
        if histogram_score < self.FEEDBACK_THRESHOLD:
            return "Lighting changed."
        if edge_score < self.FEEDBACK_THRESHOLD:
            return "Scene changed."
        return "Camera position matches."

    def _unavailable_result(self) -> Dict[str, Any]:
        """Standard fallback result when a comparison cannot be performed."""
        return {"similarity": 0, "feedback": "Background unavailable."}

    # ------------------------------------------------------------------
    # Realtime API
    # ------------------------------------------------------------------
    def compare_frame(
        self,
        reference_background: Optional[Dict[str, Any]],
        current_background: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Compare a single current frame against the cached reference background.

        This is the realtime entry point. It performs no file I/O.

        Args:
            reference_background: Cached reference dict (frame, keypoints,
                descriptors, histogram, edges), produced once from the
                reference video.
            current_background: The current frame's dict, produced by
                ``BackgroundDetector.process_frame()``.

        Returns:
            A dictionary with "similarity", "feature_score",
            "histogram_score", "edge_score", and "feedback". Never raises.
        """
        try:
            if not reference_background or not current_background:
                return self._unavailable_result()
                
            if "background" in reference_background:
                reference_background = reference_background["background"]
            if "background" in current_background:
                current_background = current_background["background"]

            feature_score = self.orb_similarity(reference_background, current_background)
            histogram_score = self.histogram_similarity(reference_background, current_background)
            edge_score = self.edge_similarity(reference_background, current_background)

            similarity = self.overall_similarity(feature_score, histogram_score, edge_score)
            fb = self.feedback(feature_score, histogram_score, edge_score)

            return {
                "similarity": round(similarity, 2),
                "feature_score": round(feature_score, 2),
                "histogram_score": round(histogram_score, 2),
                "edge_score": round(edge_score, 2),
                "feedback": fb,
            }
        except Exception:
            return self._unavailable_result()

    # ------------------------------------------------------------------
    # Drawing / visualization
    # ------------------------------------------------------------------
    def draw_matches(
        self,
        reference_background: Dict[str, Any],
        current_background: Dict[str, Any],
        max_matches: int = 50,
    ) -> Optional[np.ndarray]:
        """Draw ORB matches between the reference and current frames.

        Args:
            reference_background: Reference background dict with "frame",
                "keypoints", "descriptors".
            current_background: Current background dict with the same keys.
            max_matches: Maximum number of best matches to draw.

        Returns:
            A BGR image with matches drawn, or ``None`` if drawing is not
            possible (e.g. missing frames or descriptors).
        """
        try:
            ref_frame = reference_background.get("frame")
            cur_frame = current_background.get("frame")
            kp1 = reference_background.get("keypoints")
            kp2 = current_background.get("keypoints")
            des1 = reference_background.get("descriptors")
            des2 = current_background.get("descriptors")

            if ref_frame is None or cur_frame is None:
                return None
            if des1 is None or des2 is None or len(des1) == 0 or len(des2) == 0:
                return None

            matches = self._matcher.match(des1, des2)
            matches = sorted(matches, key=lambda m: m.distance)[:max_matches]

            output = cv2.drawMatches(
                ref_frame,
                kp1,
                cur_frame,
                kp2,
                matches,
                None,
                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
            )
            return output
        except Exception:
            return None

    def draw_overlay(
        self,
        reference_background: Dict[str, Any],
        current_background: Dict[str, Any],
        threshold: int = 30,
    ) -> Optional[np.ndarray]:
        """Highlight changed regions between reference and current backgrounds.

        Args:
            reference_background: Reference background dict with "edges".
            current_background: Current background dict with "edges" and
                "frame" (the frame to overlay onto).
            threshold: Pixel-difference threshold used to build the change mask.

        Returns:
            The current frame with changed regions highlighted in red, or
            ``None`` if the overlay cannot be built.
        """
        try:
            edges1 = reference_background.get("edges")
            edges2 = current_background.get("edges")
            cur_frame = current_background.get("frame")

            if edges1 is None or edges2 is None or cur_frame is None:
                return None

            edges1 = np.array(edges1, dtype=np.uint8)
            edges2 = np.array(edges2, dtype=np.uint8)

            if edges1.shape != edges2.shape:
                edges1 = cv2.resize(edges1, (edges2.shape[1], edges2.shape[0]))

            diff = cv2.absdiff(edges1, edges2)
            _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)

            overlay = cur_frame.copy()
            overlay[mask > 0] = [0, 0, 255]

            blended = cv2.addWeighted(cur_frame, 0.7, overlay, 0.3, 0)
            return blended
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Offline API (backward compatible)
    # ------------------------------------------------------------------
    def compare(
        self,
        previous_json: str,
        current_json: str,
        output_folder: str = "output",
    ) -> Dict[str, Any]:
        """Compare two offline background profiles (JSON files) frame-by-frame.

        Internally reuses ``compare_frame()`` for each frame pair so the
        scoring logic is never duplicated between offline and realtime paths.

        Args:
            previous_json: Path to the previous/reference profile JSON.
            current_json: Path to the current profile JSON.
            output_folder: Root folder under which
                "similarity/background_similarity.json" is written.

        Returns:
            The aggregated similarity result dictionary. Never raises.
        """
        try:
            with open(previous_json) as f:
                previous = json.load(f)
            with open(current_json) as f:
                current = json.load(f)
        except Exception:
            result = self._unavailable_result()
            self._write_output(result, output_folder)
            return result

        previous_frames: List[Dict[str, Any]] = previous.get("frames", [])
        current_frames: List[Dict[str, Any]] = current.get("frames", [])
        frame_count = min(len(previous_frames), len(current_frames))

        if frame_count == 0:
            result = self._unavailable_result()
            self._write_output(result, output_folder)
            return result

        similarities: List[float] = []
        feature_scores: List[float] = []
        histogram_scores: List[float] = []
        edge_scores: List[float] = []

        for i in range(frame_count):
            frame_result = self.compare_frame(previous_frames[i], current_frames[i])
            similarities.append(frame_result.get("similarity", 0))
            feature_scores.append(frame_result.get("feature_score", 0))
            histogram_scores.append(frame_result.get("histogram_score", 0))
            edge_scores.append(frame_result.get("edge_score", 0))

        overall = float(np.mean(similarities)) if similarities else 0.0
        avg_feature = float(np.mean(feature_scores)) if feature_scores else 0.0
        avg_histogram = float(np.mean(histogram_scores)) if histogram_scores else 0.0
        avg_edge = float(np.mean(edge_scores)) if edge_scores else 0.0

        result = {
            "similarity": round(overall, 2),
            "feature_score": round(avg_feature, 2),
            "histogram_score": round(avg_histogram, 2),
            "edge_score": round(avg_edge, 2),
            "feedback": self.feedback(avg_feature, avg_histogram, avg_edge),
        }

        self._write_output(result, output_folder)

        print()
        print(f"Background Similarity : {overall:.2f}%")

        return result

    def _write_output(self, result: Dict[str, Any], output_folder: str) -> None:
        """Write the offline comparison result to
        ``<output_folder>/similarity/background_similarity.json``.
        """
        try:
            out_dir = os.path.join(output_folder, "similarity")
            os.makedirs(out_dir, exist_ok=True)
            output_path = os.path.join(out_dir, "background_similarity.json")
            with open(output_path, "w") as f:
                json.dump(result, f, indent=4)
        except Exception:
            # Writing the debug artifact must never crash the pipeline.
            pass