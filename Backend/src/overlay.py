"""
Realtime-first overlay rendering for the continuity pipeline.

OverlayGenerator is ONLY responsible for drawing. It does not capture
camera frames, run detection, calculate similarity/continuity, record
video, or send WebSocket messages. All of that data is passed in.
"""

import os
import json
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np


# =============================================================
# Constants
# =============================================================

# YOLO 17-keypoint skeleton connections
POSE_CONNECTIONS: List[Tuple[int, int]] = [
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]

NUM_POSE_LANDMARKS = 17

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

# Standard MediaPipe 21-point hand connections
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (0, 9), (9, 10), (10, 11), (11, 12),     # middle
    (0, 13), (13, 14), (14, 15), (15, 16),   # ring
    (0, 17), (17, 18), (18, 19), (19, 20),   # pinky
    (5, 9), (9, 13), (13, 17),               # palm
]

# Colors (BGR, OpenCV convention)
COLOR_REFERENCE = (190, 190, 190)   # light gray ghost
COLOR_GREEN = (0, 200, 0)
COLOR_YELLOW = (0, 220, 220)
COLOR_RED = (0, 0, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_HUD_BG = (30, 30, 30)

GHOST_ALPHA = 0.45  # transparency of reference/ghost layer

# Joint mismatch thresholds, in pixels, used when no explicit
# per-joint similarity is supplied and a reference pose is
# available for a rough distance-based comparison.
JOINT_MATCH_THRESHOLD = 25
JOINT_MODERATE_THRESHOLD = 55

PoseLike = Union[List[Dict[str, Any]], Dict[str, Any], None]


class OverlayGenerator:
    """Renders continuity overlays on top of camera frames.

    Supports two modes:
        - render_frame(): realtime, single-frame, no file I/O.
        - generate_video(): offline, backward-compatible video
          generation built entirely on top of render_frame().
    """

    def __init__(
        self,
        show_pose: bool = True,
        show_face: bool = True,
        show_hands: bool = True,
        show_hud: bool = True,
    ):
        self.show_pose = show_pose
        self.show_face = show_face
        self.show_hands = show_hands
        self.show_hud = show_hud

    # -----------------------------------------------------------
    # Coordinate helpers
    # -----------------------------------------------------------

    @staticmethod
    def _is_finite(value: Any) -> bool:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return False
        return not (math.isnan(value) or math.isinf(value))

    @staticmethod
    def _clamp_point(
        x: float, y: float, width: int, height: int
    ) -> Optional[Tuple[int, int]]:
        """Clamp a coordinate into frame bounds. Returns None if invalid."""
        if not OverlayGenerator._is_finite(x) or not OverlayGenerator._is_finite(y):
            return None

        x = max(0, min(int(round(x)), max(width - 1, 0)))
        y = max(0, min(int(round(y)), max(height - 1, 0)))
        return x, y

    # -----------------------------------------------------------
    # Pose extraction
    # -----------------------------------------------------------

    def extract_pose_points(
        self, pose: PoseLike
    ) -> Optional[List[Optional[Tuple[float, float]]]]:
        """Extract raw (x, y) points from either supported pose format.

        Supports:
          A) a bare list of 17 keypoint dicts: [{"x":..,"y":..}, ...]
          B) a person object: {"bbox": {...}, "landmarks": [...]}

        Missing/malformed individual points become None rather than
        raising. Returns None if the pose itself is unusable.
        """
        if pose is None:
            return None

        if isinstance(pose, dict):
            landmarks = pose.get("landmarks")
            if landmarks is None:
                landmarks = pose.get("keypoints")
        elif isinstance(pose, list):
            landmarks = pose
        else:
            return None

        if not landmarks or not isinstance(landmarks, list):
            return None

        points: List[Optional[Tuple[float, float]]] = []

        for landmark in landmarks:
            if not isinstance(landmark, dict):
                points.append(None)
                continue

            x = landmark.get("x")
            y = landmark.get("y")

            if not self._is_finite(x) or not self._is_finite(y):
                points.append(None)
                continue

            points.append((float(x), float(y)))

        if not points:
            return None

        return points

    def _align_points_to_frame(
        self,
        points: List[Optional[Tuple[float, float]]],
        pose_source: PoseLike,
        frame_width: int,
        frame_height: int,
    ) -> List[Optional[Tuple[float, float]]]:
        """Align reference points to the current frame resolution.

        Supports normalized coordinates (0..1) and pixel coordinates
        captured at a different reference resolution. Metadata, when
        present, is read from an optional dict-form pose source:
            "normalized": bool
            "width" / "frame_width" / "source_width": int
            "height" / "frame_height" / "source_height": int
        """
        normalized: Optional[bool] = None
        ref_width: Optional[float] = None
        ref_height: Optional[float] = None

        if isinstance(pose_source, dict):
            normalized = pose_source.get("normalized")
            ref_width = (
                pose_source.get("width")
                or pose_source.get("frame_width")
                or pose_source.get("source_width")
            )
            ref_height = (
                pose_source.get("height")
                or pose_source.get("frame_height")
                or pose_source.get("source_height")
            )

        valid_points = [p for p in points if p is not None]

        if normalized is None:
            # Heuristic: if every coordinate lies within [0, 1], it's
            # almost certainly normalized rather than a 1-2px pose.
            normalized = bool(valid_points) and all(
                0.0 <= px <= 1.0 and 0.0 <= py <= 1.0 for px, py in valid_points
            )

        aligned: List[Optional[Tuple[float, float]]] = []

        for point in points:
            if point is None:
                aligned.append(None)
                continue

            x, y = point

            if normalized:
                x = x * frame_width
                y = y * frame_height
            elif ref_width and ref_height and (
                ref_width != frame_width or ref_height != frame_height
            ):
                x = x * (frame_width / ref_width)
                y = y * (frame_height / ref_height)

            aligned.append((x, y))

        return aligned

    def _joint_colors_from_distance(
        self,
        reference_points: Optional[List[Optional[Tuple[float, float]]]],
        current_points: List[Optional[Tuple[float, float]]],
    ) -> Dict[int, Tuple[int, int, int]]:
        """Rough per-joint match coloring using reference/current distance.

        Used only when explicit joint-level similarity isn't supplied.
        """
        colors: Dict[int, Tuple[int, int, int]] = {}

        if not reference_points:
            return colors

        for i, current in enumerate(current_points):
            if current is None or i >= len(reference_points):
                continue

            reference = reference_points[i]
            if reference is None:
                continue

            distance = math.hypot(
                current[0] - reference[0], current[1] - reference[1]
            )

            if distance < JOINT_MATCH_THRESHOLD:
                colors[i] = COLOR_GREEN
            elif distance < JOINT_MODERATE_THRESHOLD:
                colors[i] = COLOR_YELLOW
            else:
                colors[i] = COLOR_RED

        return colors

    # -----------------------------------------------------------
    # Drawing: pose
    # -----------------------------------------------------------

    def draw_pose(
        self,
        frame: np.ndarray,
        pose: PoseLike,
        color: Tuple[int, int, int],
        label: Optional[str] = None,
        joint_colors: Optional[Dict[int, Tuple[int, int, int]]] = None,
        aligned_points: Optional[List[Optional[Tuple[float, float]]]] = None,
    ) -> None:
        """Draw a pose skeleton onto frame in-place.

        Silently skips drawing if pose data is missing or unusable.
        joint_colors, when supplied, overrides `color` per landmark
        index to highlight weak joints (e.g. a mismatched wrist).
        """
        if pose is None:
            return

        height, width = frame.shape[:2]

        points = aligned_points
        if points is None:
            raw_points = self.extract_pose_points(pose)
            if raw_points is None:
                return
            points = self._align_points_to_frame(raw_points, pose, width, height)

        clamped: List[Optional[Tuple[int, int]]] = [
            self._clamp_point(p[0], p[1], width, height) if p is not None else None
            for p in points
        ]

        if not any(clamped):
            return

        for a, b in POSE_CONNECTIONS:
            if a >= len(clamped) or b >= len(clamped):
                continue
            if clamped[a] is None or clamped[b] is None:
                continue
            cv2.line(frame, clamped[a], clamped[b], color, 2)

        for i, point in enumerate(clamped):
            if point is None:
                continue
            joint_color = (joint_colors or {}).get(i, color)
            cv2.circle(frame, point, 5, joint_color, -1)

        if label:
            anchor = next((p for p in clamped if p is not None), None)
            if anchor is not None:
                text_pos = (max(anchor[0] - 10, 0), max(anchor[1] - 15, 15))
                cv2.putText(
                    frame, label, text_pos, cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA,
                )

    # -----------------------------------------------------------
    # Drawing: face
    # -----------------------------------------------------------

    def draw_face(
        self,
        frame: np.ndarray,
        face: Optional[Union[List[Any], Dict[str, Any]]],
        color: Tuple[int, int, int],
    ) -> None:
        """Draw supplied face landmarks onto frame in-place.

        Accepts a list of {"x":..,"y":..} points, a list of [x, y]
        pairs, or a dict wrapping "landmarks". Skips silently if the
        data is missing or unusable. Does not perform face detection.
        """
        if not face:
            return

        landmarks = face.get("landmarks") if isinstance(face, dict) else face
        if not landmarks or not isinstance(landmarks, list):
            return

        height, width = frame.shape[:2]
        points: List[Tuple[int, int]] = []

        for landmark in landmarks:
            x = y = None

            if isinstance(landmark, dict):
                x, y = landmark.get("x"), landmark.get("y")
            elif isinstance(landmark, (list, tuple)) and len(landmark) >= 2:
                x, y = landmark[0], landmark[1]

            if x is None or y is None:
                continue

            if isinstance(face, dict) and face.get("normalized"):
                x = x * width
                y = y * height

            clamped = self._clamp_point(x, y, width, height)
            if clamped is not None:
                points.append(clamped)

        if not points:
            return

        for point in points:
            cv2.circle(frame, point, 2, color, -1)

    # -----------------------------------------------------------
    # Drawing: hands
    # -----------------------------------------------------------

    def draw_hands(
        self,
        frame: np.ndarray,
        hands: Optional[List[Any]],
        color: Tuple[int, int, int],
    ) -> None:
        """Draw one or more supplied hands onto frame in-place.

        `hands` is a list of hands, each a list of ~21 landmark
        points (dict {"x","y"} or [x, y] pairs). Uses MediaPipe hand
        connections for drawing but never instantiates MediaPipe.
        """
        if not hands or not isinstance(hands, list):
            return

        height, width = frame.shape[:2]

        for hand in hands:
            landmarks = hand.get("landmarks") if isinstance(hand, dict) else hand
            if not landmarks or not isinstance(landmarks, list):
                continue

            normalized = isinstance(hand, dict) and hand.get("normalized")

            clamped: List[Optional[Tuple[int, int]]] = []
            for landmark in landmarks:
                x = y = None

                if isinstance(landmark, dict):
                    x, y = landmark.get("x"), landmark.get("y")
                elif isinstance(landmark, (list, tuple)) and len(landmark) >= 2:
                    x, y = landmark[0], landmark[1]

                if x is None or y is None or not self._is_finite(x) or not self._is_finite(y):
                    clamped.append(None)
                    continue

                if normalized:
                    x = x * width
                    y = y * height

                clamped.append(self._clamp_point(x, y, width, height))

            if not any(clamped):
                continue

            for a, b in HAND_CONNECTIONS:
                if a >= len(clamped) or b >= len(clamped):
                    continue
                if clamped[a] is None or clamped[b] is None:
                    continue
                cv2.line(frame, clamped[a], clamped[b], color, 1)

            for point in clamped:
                if point is not None:
                    cv2.circle(frame, point, 3, color, -1)

    # -----------------------------------------------------------
    # Drawing: HUD
    # -----------------------------------------------------------

    @staticmethod
    def _status_color(status: Optional[str]) -> Tuple[int, int, int]:
        if status in ("EXCELLENT", "READY"):
            return COLOR_GREEN
        if status == "ALMOST_READY":
            return COLOR_YELLOW
        return COLOR_RED

    def draw_score_bar(self, frame: np.ndarray, score: float) -> None:
        """Draw a horizontal score bar in the top-left of the frame."""
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = 0.0

        score = max(0.0, min(score, 100.0))

        x, y, w, h = 20, 20, 220, 14
        cv2.rectangle(frame, (x, y), (x + w, y + h), (70, 70, 70), -1)

        fill_w = int(w * (score / 100.0))
        bar_color = self._status_color(
            "READY" if score >= 95 else "ALMOST_READY" if score >= 90 else "NEEDS_ADJUSTMENT"
        )
        if fill_w > 0:
            cv2.rectangle(frame, (x, y), (x + fill_w, y + h), bar_color, -1)

        cv2.rectangle(frame, (x, y), (x + w, y + h), COLOR_WHITE, 1)

        cv2.putText(
            frame, f"Score: {score:.1f}%", (x, y - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_WHITE, 1, cv2.LINE_AA,
        )

    def draw_status(self, frame: np.ndarray, status: Optional[str]) -> None:
        """Draw the continuity status label."""
        if not status:
            return

        color = self._status_color(status)
        cv2.putText(
            frame, f"Status: {status}", (20, 55),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA,
        )

    def draw_feedback(self, frame: np.ndarray, feedback: Optional[str]) -> None:
        """Draw feedback text near the bottom-left of the frame."""
        if not feedback:
            return

        height = frame.shape[0]
        cv2.putText(
            frame, feedback, (20, height - 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_WHITE, 1, cv2.LINE_AA,
        )

    def draw_recording_state(
        self, frame: np.ndarray, recording_state: Optional[str]
    ) -> None:
        """Draw a recording / waiting indicator in the top-right corner."""
        if not recording_state:
            return

        width = frame.shape[1]

        if recording_state == "recording":
            text, color = "RECORDING", COLOR_RED
        elif recording_state == "waiting":
            text, color = "WAITING FOR ALIGNMENT", COLOR_YELLOW
        else:
            text, color = str(recording_state).upper(), COLOR_WHITE

        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
        x = max(width - text_size[0] - 40, 10)

        cv2.circle(frame, (x - 12, 26), 6, color, -1)
        cv2.putText(
            frame, text, (x, 32), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, color, 1, cv2.LINE_AA,
        )

    def draw_hud(
        self,
        frame: np.ndarray,
        continuity_result: Optional[Dict[str, Any]],
        recording_state: Optional[str],
    ) -> None:
        """Draw the full continuity HUD: score, status, quality, feedback."""
        if not continuity_result:
            return

        score = continuity_result.get("continuity_score", 0.0)
        status = continuity_result.get("status")
        quality = continuity_result.get("quality")
        weakest = continuity_result.get("weakest_component")
        feedback = continuity_result.get("feedback")

        self.draw_score_bar(frame, score)
        self.draw_status(frame, status)

        if quality:
            cv2.putText(
                frame, f"Quality: {quality}", (20, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1, cv2.LINE_AA,
            )

        if weakest:
            cv2.putText(
                frame, f"Weakest: {weakest}", (20, 99),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1, cv2.LINE_AA,
            )

        self.draw_feedback(frame, feedback)

    # -----------------------------------------------------------
    # Realtime API
    # -----------------------------------------------------------

    def render_frame(
        self,
        frame: np.ndarray,
        reference_pose: PoseLike = None,
        current_pose: PoseLike = None,
        reference_face: Optional[Any] = None,
        current_face: Optional[Any] = None,
        reference_hands: Optional[List[Any]] = None,
        current_hands: Optional[List[Any]] = None,
        continuity_result: Optional[Dict[str, Any]] = None,
        recording_state: Optional[str] = None,
    ) -> np.ndarray:
        """Render one annotated camera frame.

        Never writes to disk, never resizes the input frame, and
        never crashes on missing/malformed inputs -- any component
        that can't be drawn is simply skipped.
        """
        if frame is None:
            return frame

        output = frame.copy()
        height, width = output.shape[:2]

        # ---- Reference / ghost layer (steps 2-4) ----
        ghost_layer = output.copy()
        drew_ghost = False

        reference_pose_points = None
        if self.show_pose and reference_pose is not None:
            raw = self.extract_pose_points(reference_pose)
            if raw is not None:
                reference_pose_points = self._align_points_to_frame(
                    raw, reference_pose, width, height
                )
                self.draw_pose(
                    ghost_layer, reference_pose, COLOR_REFERENCE,
                    label="REFERENCE", aligned_points=reference_pose_points,
                )
                drew_ghost = True

        if self.show_face and reference_face is not None:
            self.draw_face(ghost_layer, reference_face, COLOR_REFERENCE)
            drew_ghost = True

        if self.show_hands and reference_hands is not None:
            self.draw_hands(ghost_layer, reference_hands, COLOR_REFERENCE)
            drew_ghost = True

        if drew_ghost:
            output = cv2.addWeighted(
                ghost_layer, GHOST_ALPHA, output, 1 - GHOST_ALPHA, 0
            )

        # ---- Live layer (steps 5-7), drawn opaque on top ----
        if self.show_pose and current_pose is not None:
            raw = self.extract_pose_points(current_pose)
            if raw is not None:
                current_pose_points = self._align_points_to_frame(
                    raw, current_pose, width, height
                )
                joint_colors = self._joint_colors_from_distance(
                    reference_pose_points, current_pose_points
                )
                self.draw_pose(
                    output, current_pose, COLOR_GREEN, label="LIVE",
                    joint_colors=joint_colors, aligned_points=current_pose_points,
                )

        if self.show_face and current_face is not None:
            self.draw_face(output, current_face, COLOR_GREEN)

        if self.show_hands and current_hands is not None:
            self.draw_hands(output, current_hands, COLOR_GREEN)

        # ---- HUD (step 8) ----
        if self.show_hud and continuity_result is not None:
            self.draw_hud(output, continuity_result, recording_state)

        # ---- Recording indicator (step 9) ----
        self.draw_recording_state(output, recording_state)

        return output

    # -----------------------------------------------------------
    # Offline API
    # -----------------------------------------------------------

    @staticmethod
    def _legacy_frame_to_pose(frame_data: Optional[Dict[str, Any]]) -> Optional[List[Dict[str, float]]]:
        """Convert the legacy per-frame profile format into pose points.

        Legacy format: {"people": [{"keypoints": {body_part: {x,y}}}]}
        """
        if not frame_data:
            return None

        people = frame_data.get("people")
        if not people:
            return None

        keypoints = people[0].get("keypoints", {})
        points: List[Dict[str, float]] = []

        for part in BODY_PARTS:
            kp = keypoints.get(part)
            if not kp:
                points.append({"x": float("nan"), "y": float("nan")})
                continue
            points.append({"x": kp.get("x"), "y": kp.get("y")})

        return points

    def generate_video(
        self,
        video_path: str,
        previous_pose_profile: str,
        current_pose_profile: str,
        output_folder: str = "output",
    ) -> str:
        """Offline video generation, built on render_frame() -- no
        overlay drawing logic is duplicated here.
        """
        with open(previous_pose_profile) as f:
            previous = json.load(f)

        with open(current_pose_profile) as f:
            current = json.load(f)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Could not open video: {video_path}")

        fps = previous.get("video_info", {}).get("fps", 30)

        output_dir = os.path.join(output_folder, "overlay")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "overlay_video.mp4")

        writer = None
        previous_frames = previous.get("frames", [])
        current_frames = current.get("frames", [])
        frame_id = 0

        try:
            while True:
                success, frame = cap.read()
                if not success:
                    break

                if frame_id >= len(previous_frames) or frame_id >= len(current_frames):
                    break

                reference_pose = self._legacy_frame_to_pose(previous_frames[frame_id])
                current_pose = self._legacy_frame_to_pose(current_frames[frame_id])

                annotated = self.render_frame(
                    frame,
                    reference_pose=reference_pose,
                    current_pose=current_pose,
                )

                if writer is None:
                    h, w = annotated.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

                writer.write(annotated)
                frame_id += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        return output_path