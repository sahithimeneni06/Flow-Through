"""
Production-grade Background Continuity Detector.

Supports both offline batch video processing and realtime frame-by-frame
processing suitable for integration into a Flask + SocketIO pipeline.
"""

from __future__ import annotations

import os
import json
import hashlib
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


class BackgroundMatcher:
    """Detects and describes scene background characteristics.

    Designed to sit at the end of a realtime pipeline:
        Pose -> Face -> Hand -> Expression -> Background.process_frame()
        -> BackgroundSimilarity -> Continuity

    Two modes are supported:
        * Offline: process_video() - preserves legacy external behavior
          (writes a JSON profile to disk), but internally delegates all
          feature extraction to process_frame() so logic is never
          duplicated.
        * Realtime: process_frame() - NEW API. Never touches disk, always
          returns a JSON-serializable dict describing background features
          for a single BGR frame.
    """

    DEFAULT_ORB_FEATURES = 500
    DEFAULT_HIST_BINS = 64
    HASH_SIZE = 8  # 8x8 perceptual hash grid

    def __init__(
        self,
        orb_features: int = DEFAULT_ORB_FEATURES,
        hist_bins: int = DEFAULT_HIST_BINS,
        stable_threshold: int = 5,
    ) -> None:
        """Initialize reusable CV primitives.

        Args:
            orb_features: Max ORB keypoints to detect per frame.
            hist_bins: Number of bins for the grayscale histogram.
            stable_threshold: Max hamming distance between consecutive
                perceptual hashes for the background to be considered
                "stable".
        """
        self._orb = cv2.ORB_create(orb_features)
        self._hist_bins = hist_bins
        self._stable_threshold = stable_threshold
        self._prev_hash: Optional[str] = None

    # ------------------------------------------------------------------
    # Feature extraction helpers
    # ------------------------------------------------------------------

    def extract_histogram(self, gray: np.ndarray) -> List[float]:
        """Compute a normalized grayscale histogram.

        Args:
            gray: Single-channel grayscale image.

        Returns:
            List of floats representing the histogram bins. Returns an
            all-zero list on failure so callers never crash.
        """
        try:
            hist = cv2.calcHist([gray], [0], None, [self._hist_bins], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            return hist.tolist()
        except cv2.error:
            return [0.0] * self._hist_bins

    def extract_hash(self, gray: np.ndarray) -> str:
        """Compute a simple perceptual (average) hash of the frame.

        Args:
            gray: Single-channel grayscale image.

        Returns:
            Hex string hash usable for quick similarity comparison.
            Returns an empty string on failure.
        """
        try:
            resized = cv2.resize(
                gray, (self.HASH_SIZE, self.HASH_SIZE), interpolation=cv2.INTER_AREA
            )
            avg = resized.mean()
            bits = (resized > avg).flatten()
            bit_string = "".join("1" if b else "0" for b in bits)
            return hashlib.md5(bit_string.encode("utf-8")).hexdigest()
        except cv2.error:
            return ""

    def extract_edges(self, gray: np.ndarray) -> float:
        """Compute edge density using Canny edge detection.

        Args:
            gray: Single-channel grayscale image.

        Returns:
            Fraction of pixels detected as edges (0.0 - 1.0).
        """
        try:
            edges = cv2.Canny(gray, 100, 200)
            return float(np.count_nonzero(edges)) / float(edges.size)
        except cv2.error:
            return 0.0

    def extract_orb(self, gray: np.ndarray) -> Tuple[int, Optional[np.ndarray]]:
        """Detect ORB keypoints/descriptors using the shared ORB instance.

        Args:
            gray: Single-channel grayscale image.

        Returns:
            Tuple of (keypoint_count, descriptors_or_None). Descriptors
            is None if ORB found nothing, never raises.
        """
        try:
            keypoints, descriptors = self._orb.detectAndCompute(gray, None)
            return len(keypoints), descriptors
        except cv2.error:
            return 0, None

    def extract_blur(self, gray: np.ndarray) -> float:
        """Estimate blur via variance of the Laplacian.

        Args:
            gray: Single-channel grayscale image.

        Returns:
            Blur score - lower means blurrier. 0.0 on failure.
        """
        try:
            return float(cv2.Laplacian(gray, cv2.CV_64F).var())
        except cv2.error:
            return 0.0

    # ------------------------------------------------------------------
    # Internal utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _to_gray(frame: np.ndarray) -> Optional[np.ndarray]:
        """Safely convert a frame to grayscale.

        Handles already-grayscale images, BGRA frames, empty frames, and
        invalid input without raising.

        Args:
            frame: Input image, expected BGR but tolerant of other formats.

        Returns:
            Grayscale image, or None if the frame is unusable.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return None

        if frame.ndim == 2:
            return frame

        if frame.ndim == 3 and frame.shape[2] == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if frame.ndim == 3 and frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)

        return None

    @staticmethod
    def _hamming(a: str, b: str) -> int:
        """Hamming distance between two equal-length hex hash strings."""
        if not a or not b or len(a) != len(b):
            return 999
        return sum(c1 != c2 for c1, c2 in zip(a, b))

    def _is_stable(self, current_hash: str) -> bool:
        """Determine whether background is stable relative to prior frame.

        Updates internal previous-hash state as a side effect, so this
        must be called at most once per frame in sequence.
        """
        if self._prev_hash is None:
            stable = True
        else:
            stable = self._hamming(self._prev_hash, current_hash) <= self._stable_threshold
        self._prev_hash = current_hash
        return stable

    @staticmethod
    def _empty_result() -> Dict[str, Any]:
        """Return a safe, empty background result for invalid frames."""
        return {
            "background": {
                "histogram": [],
                "brightness": 0.0,
                "edge_density": 0.0,
                "edges": None,
                "orb_descriptors": [],
                "descriptors": None,
                "num_keypoints": 0,
                "image_hash": "",
                "blur": 0.0,
                "stable": True,
            }
        }

    # ------------------------------------------------------------------
    # Public realtime API
    # ------------------------------------------------------------------

    def process_frame(
        self,
        frame: np.ndarray,
        draw: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Analyze a single BGR frame and return background descriptors.

        Never writes anything to disk. This is the entry point the
        realtime Flask + SocketIO pipeline should call after
        Pose -> Face -> Hand -> Expression stages.

        Args:
            frame: OpenCV BGR frame (grayscale/BGRA also tolerated).
            draw: If True, overlay a "Background Stable" / "Background
                Changed" label on a copy of the frame.

        Returns:
            If draw=False: (frame, background_result)
            If draw=True: (annotated_frame, background_result)
        """
        gray = self._to_gray(frame)

        if gray is None:
            return frame, self._empty_result()

        histogram = self.extract_histogram(gray)
        image_hash = self.extract_hash(gray)
        edge_density = self.extract_edges(gray)
        num_keypoints, descriptors = self.extract_orb(gray)
        blur = self.extract_blur(gray)
        brightness = float(np.mean(gray))
        
        try:
            edges = cv2.Canny(gray, 100, 200)
        except cv2.error:
            edges = None

        orb_descriptors = descriptors.tolist() if descriptors is not None else []
        stable = self._is_stable(image_hash)

        result: Dict[str, Any] = {
            "background": {
                "histogram": histogram,
                "brightness": brightness,
                "edge_density": edge_density,
                "edges": edges,
                "orb_descriptors": orb_descriptors,
                "descriptors": descriptors,
                "num_keypoints": num_keypoints,
                "image_hash": image_hash,
                "blur": blur,
                "stable": stable,
            }
        }

        if not draw:
            return frame, result

        return self._draw_overlay(frame, stable), result

    def _draw_overlay(self, frame: np.ndarray, stable: bool) -> np.ndarray:
        """Draw the stability label on a copy of the frame.

        Args:
            frame: Original BGR frame (not mutated).
            stable: Whether the background is currently considered stable.

        Returns:
            Annotated copy of the frame. Returns the original frame
            unchanged if drawing fails for any reason.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return frame

        annotated = frame.copy()
        label = "Background Stable" if stable else "Background Changed"
        color = (0, 200, 0) if stable else (0, 0, 255)

        try:
            cv2.putText(
                annotated,
                label,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
                cv2.LINE_AA,
            )
        except cv2.error:
            return frame

        return annotated

    # ------------------------------------------------------------------
    # Public offline API (backward compatible)
    # ------------------------------------------------------------------

    def process_video(
        self,
        video_path: str,
        output_folder: str = "output",
    ) -> Dict[str, Any]:
        """Process an entire video file, preserving legacy behavior.

        Signature is unchanged from the original implementation. Every
        frame's features are computed by calling process_frame(), so
        extraction logic lives in exactly one place.

        Args:
            video_path: Path to the input video file.
            output_folder: Root folder under which the JSON profile is
                saved (written to `<output_folder>/background/`).

        Returns:
            The full background profile dictionary (also saved to disk).

        Raises:
            Exception: If the video file cannot be opened.
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise Exception(f"Cannot open {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        background_profile: Dict[str, Any] = {
            "video_info": {
                "fps": fps,
                "frame_count": frame_count,
                "width": width,
                "height": height,
                "duration": frame_count / fps if fps else 0.0,
            },
            "frames": [],
        }

        frame_id = 0

        while True:
            success, frame = cap.read()

            if not success:
                break

            background_profile["frames"].append(
                self._build_frame_record(frame_id, fps, frame)
            )

            frame_id += 1

        cap.release()

        self._save_profile(background_profile, output_folder)

        print("\u2705 Background Profile Saved")

        return background_profile

    def _build_frame_record(
        self, frame_id: int, fps: float, frame: np.ndarray
    ) -> Dict[str, Any]:
        """Build one offline-profile record by delegating to process_frame().

        Args:
            frame_id: Sequential index of this frame in the video.
            fps: Video frame rate, used to compute the timestamp.
            frame: The raw BGR frame read from the video.

        Returns:
            Dict describing this frame's background features plus
            positional metadata (frame_id, timestamp).
        """
        _, frame_result = self.process_frame(frame, draw=False)
        background_data = frame_result["background"]

        return {
            "frame_id": frame_id,
            "timestamp": round(frame_id / fps, 3) if fps else 0.0,
            "brightness": background_data["brightness"],
            "num_keypoints": background_data["num_keypoints"],
            "histogram": background_data["histogram"],
            "image_hash": background_data["image_hash"],
            "edge_density": background_data["edge_density"],
            "blur": background_data["blur"],
            "stable": background_data["stable"],
        }

    @staticmethod
    def _save_profile(profile: Dict[str, Any], output_folder: str) -> None:
        """Persist the background profile JSON to disk.

        Args:
            profile: The background profile dictionary to serialize.
            output_folder: Root folder; JSON is written under
                `<output_folder>/background/background_profile.json`.
        """
        target_dir = os.path.join(output_folder, "background")
        os.makedirs(target_dir, exist_ok=True)

        output_path = os.path.join(target_dir, "background_profile.json")

        with open(output_path, "w") as f:
            json.dump(profile, f, indent=4)

    def create_video(
        self,
        video_path: str,
        output_folder: str = "output",
        draw: bool = True,
    ) -> str:
        """Generate an annotated output video using process_frame() overlays.

        Args:
            video_path: Path to the input video.
            output_folder: Root folder to save the output video under
                (written to `<output_folder>/background/`).
            draw: Whether to draw stability overlays on each frame.

        Returns:
            Path to the generated output video file.

        Raises:
            Exception: If the video file cannot be opened.
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise Exception(f"Cannot open {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        target_dir = os.path.join(output_folder, "background")
        os.makedirs(target_dir, exist_ok=True)
        output_path = os.path.join(target_dir, "background_output.mp4")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        while True:
            success, frame = cap.read()

            if not success:
                break

            annotated_frame, _ = self.process_frame(frame, draw=draw)
            writer.write(annotated_frame)

        cap.release()
        writer.release()

        print("\u2705 Background Output Video Saved")

        return output_path