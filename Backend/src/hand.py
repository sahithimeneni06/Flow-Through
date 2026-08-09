"""
hand.py

Hand detection module built on MediaPipe Hands.

Provides two complementary APIs:

    * process_frame(frame, draw=False)
        Realtime, in-memory, single-frame detection. No disk I/O.
        Intended for use inside a Flask + SocketIO backend (or any
        other realtime pipeline).

    * process_video(video_path, output_folder="output")
        Offline, whole-video processing. Preserves the original
        behaviour: writes annotated frames, a JSON hand profile, and
        an output video. Internally calls process_frame() for every
        frame so detection logic is never duplicated.

The HandDetector class name and the process_video() signature are
kept fully backward compatible with the original implementation.
"""

import os
import json
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import imageio.v2 as imageio
import mediapipe as mp


class HandDetector:
    """Realtime + offline hand landmark detector backed by MediaPipe Hands.

    The MediaPipe model is created once in __init__ and reused for every
    frame, both in realtime (process_frame) and offline (process_video)
    modes.
    """

    def __init__(
        self,
        max_num_hands: int = 4,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        """Initialize the MediaPipe Hands model.

        Args:
            max_num_hands: Maximum number of hands to detect per frame.
            min_detection_confidence: Minimum confidence for hand detection.
            min_tracking_confidence: Minimum confidence for landmark tracking.
        """
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.model = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    # ------------------------------------------------------------------
    # Realtime API
    # ------------------------------------------------------------------

    def process_frame(
        self,
        frame: Optional[np.ndarray],
        draw: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run hand detection on a single BGR frame.

        This is the realtime entry point. It performs no file writing,
        no folder creation, and no JSON/video generation -- it only
        returns Python objects (plus, optionally, an annotated copy of
        the frame).

        Args:
            frame: A single OpenCV BGR frame (numpy array). If None or
                empty, an empty result is returned instead of raising.
            draw: If True, draw bounding boxes, landmarks, MediaPipe
                connections, and the Left/Right label on a copy of the
                frame and return that annotated frame. If False, the
                original frame is returned untouched.

        Returns:
            A tuple of (frame_to_return, result) where result has the
            shape:
                {
                    "hands": [
                        {
                            "hand_id": int,
                            "label": str,
                            "confidence": float,
                            "bbox": {"x1": int, "y1": int, "x2": int, "y2": int},
                            "landmarks": [{"x": float, "y": float, "z": float}, ...]
                        },
                        ...
                    ]
                }
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return frame, {"hands": []}

        height, width = frame.shape[:2]

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.model.process(rgb_frame)

        output_frame = frame.copy() if draw else frame

        hands: List[Dict[str, Any]] = []

        if results.multi_hand_landmarks:
            for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                landmarks = self._extract_landmarks(
                    hand_landmarks, width, height
                )
                bbox = self._compute_bbox(landmarks)
                label, confidence = self._extract_handedness(
                    results.multi_handedness, i
                )

                hand = {
                    "hand_id": i,
                    "label": label,
                    "confidence": confidence,
                    "bbox": bbox,
                    "landmarks": landmarks,
                }
                hands.append(hand)

                if draw:
                    self._draw_hand(
                        output_frame, hand_landmarks, bbox, label
                    )

        return output_frame, {"hands": hands}

    # ------------------------------------------------------------------
    # Offline API (unchanged signature, now built on process_frame)
    # ------------------------------------------------------------------

    def process_video(
        self,
        video_path: str,
        output_folder: str = "output",
    ) -> Dict[str, Any]:
        """Process a full video offline: annotate frames, save a JSON
        hand profile, and generate an output video.

        Behaviour is preserved from the original implementation. All
        per-frame detection now goes through process_frame() so the
        detection logic is never duplicated between realtime and
        offline paths.

        Args:
            video_path: Path to the input video file.
            output_folder: Root folder under which frames/, video/, and
                the JSON profile are written.

        Returns:
            The hand_profile dict that was also written to disk.
        """
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise Exception(f"Cannot open {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        frame_folder = os.path.join(output_folder, "hand_frames")
        video_folder = os.path.join(output_folder, "hand_video")
        profile_folder = os.path.join(output_folder, "hand")

        os.makedirs(frame_folder, exist_ok=True)
        os.makedirs(video_folder, exist_ok=True)
        os.makedirs(profile_folder, exist_ok=True)

        hand_profile: Dict[str, Any] = {
            "video_info": {
                "fps": fps,
                "frame_count": frame_count,
                "width": width,
                "height": height,
                "duration": frame_count / fps if fps else 0,
            },
            "frames": [],
        }

        frame_id = 0

        while True:
            success, frame = cap.read()

            if not success:
                break

            annotated_frame, result = self.process_frame(frame, draw=True)

            frame_data = {
                "frame_id": frame_id,
                "timestamp": round(frame_id / fps, 3) if fps else 0.0,
                "hands": result["hands"],
            }

            hand_profile["frames"].append(frame_data)

            cv2.imwrite(
                os.path.join(frame_folder, f"frame_{frame_id:05d}.jpg"),
                annotated_frame,
            )

            frame_id += 1

        cap.release()

        profile_path = os.path.join(profile_folder, "hand_profile.json")

        with open(profile_path, "w") as f:
            json.dump(hand_profile, f, indent=4)

        self.create_video(
            frame_folder,
            os.path.join(video_folder, "output.mp4"),
            fps,
        )

        print("✅ Hand Detection Completed")

        return hand_profile

    def create_video(
        self,
        frame_folder: str,
        output_path: str,
        fps: float,
    ) -> None:
        """Stitch a folder of annotated frames into an output video.

        Kept exactly as before.

        Args:
            frame_folder: Folder containing frame_XXXXX.jpg images.
            output_path: Path to write the resulting video to.
            fps: Frames per second for the output video.
        """
        frames = sorted(os.listdir(frame_folder))

        writer = imageio.get_writer(
            output_path,
            fps=fps,
            codec="libx264",
        )

        for frame in frames:
            img = cv2.imread(os.path.join(frame_folder, frame))

            if img is None:
                continue

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            writer.append_data(img)

        writer.close()

        print("✅ Hand Video Saved")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_landmarks(
        hand_landmarks: Any,
        width: int,
        height: int,
    ) -> List[Dict[str, float]]:
        """Convert MediaPipe's normalized landmarks into pixel-space dicts.

        Args:
            hand_landmarks: A single hand's landmark_list from MediaPipe.
            width: Frame width in pixels.
            height: Frame height in pixels.

        Returns:
            A list of {"x": float, "y": float, "z": float} dicts in
            pixel coordinates (z stays in MediaPipe's relative scale).
        """
        landmarks: List[Dict[str, float]] = []

        for lm in hand_landmarks.landmark:
            px = lm.x * width
            py = lm.y * height

            landmarks.append({
                "x": float(px),
                "y": float(py),
                "z": float(lm.z),
            })

        return landmarks

    @staticmethod
    def _compute_bbox(
        landmarks: List[Dict[str, float]],
    ) -> Dict[str, int]:
        """Compute an integer bounding box that encloses a set of landmarks.

        Args:
            landmarks: List of {"x", "y", "z"} landmark dicts.

        Returns:
            {"x1": int, "y1": int, "x2": int, "y2": int}. Returns a
            zeroed box if landmarks is empty.
        """
        if not landmarks:
            return {"x1": 0, "y1": 0, "x2": 0, "y2": 0}

        xs = [point["x"] for point in landmarks]
        ys = [point["y"] for point in landmarks]

        return {
            "x1": int(min(xs)),
            "y1": int(min(ys)),
            "x2": int(max(xs)),
            "y2": int(max(ys)),
        }

    @staticmethod
    def _extract_handedness(
        multi_handedness: Any,
        hand_index: int,
    ) -> Tuple[str, float]:
        """Look up the Left/Right label and confidence for a detected hand.

        Args:
            multi_handedness: The results.multi_handedness list from
                MediaPipe (may be None).
            hand_index: Index of the hand within multi_hand_landmarks.

        Returns:
            (label, confidence). Defaults to ("Unknown", 0.0) if
            handedness information is unavailable.
        """
        if not multi_handedness:
            return "Unknown", 0.0

        handedness = multi_handedness[hand_index]
        label = handedness.classification[0].label
        confidence = float(handedness.classification[0].score)

        return label, confidence

    def _draw_hand(
        self,
        image: np.ndarray,
        hand_landmarks: Any,
        bbox: Dict[str, int],
        label: str,
    ) -> None:
        """Draw MediaPipe connections, a bounding box, and a label onto image.

        Args:
            image: The frame to draw on (mutated in place).
            hand_landmarks: The raw MediaPipe hand_landmarks object, used
                to draw the standard connection skeleton.
            bbox: {"x1", "y1", "x2", "y2"} bounding box.
            label: "Left", "Right", or "Unknown".
        """
        self.mp_drawing.draw_landmarks(
            image,
            hand_landmarks,
            self.mp_hands.HAND_CONNECTIONS,
            self.mp_drawing_styles.get_default_hand_landmarks_style(),
            self.mp_drawing_styles.get_default_hand_connections_style(),
        )

        cv2.rectangle(
            image,
            (bbox["x1"], bbox["y1"]),
            (bbox["x2"], bbox["y2"]),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            image,
            label,
            (bbox["x1"], max(bbox["y1"] - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )