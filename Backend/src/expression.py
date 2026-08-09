"""
expression.py

Rule-based facial expression classifier built directly on the 468
MediaPipe FaceMesh landmarks already produced by face.py
(FaceDetector.process_frame() / process_video()). No separate face
detector or landmark model is loaded here -- ExpressionDetector only
classifies, it never re-detects faces.

Provides two complementary APIs:

    * process_frame(frame, face_result, draw=False)
        Realtime, in-memory, single-frame classification. Consumes the
        `face_result` dict already produced by
        FaceDetector.process_frame() for this same frame -- it reuses
        those bounding boxes and landmarks instead of running another
        detector. No disk I/O. Intended for use inside a Flask +
        SocketIO backend realtime pipeline:

            FaceDetector.process_frame()
                -> ExpressionDetector.process_frame(frame, face_result)
                -> Similarity -> Continuity -> Overlay -> Frontend

    * process_video(video_path, face_profile_path, output_folder)
        Offline, whole-video processing. Preserves the original
        behaviour: writes annotated frames, a JSON expression profile,
        and an output video. Internally calls process_frame() for
        every frame so the classification logic is never duplicated.

The ExpressionDetector class name and the process_video() signature
are kept fully backward compatible with the original implementation.
The rule-based predict_emotion() logic and its thresholds are
unchanged.
"""

import os
import json
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import imageio.v2 as imageio


class ExpressionDetector:
    """Rule-based expression classifier operating on FaceMesh landmarks.

    Facial geometry rules built entirely on the 468 MediaPipe FaceMesh
    landmarks already produced by face.py (person["landmarks"] in
    face_profile.json / in a FaceDetector.process_frame() result). No
    extra model, no .task file, no onnxruntime.
    """

    # --- FaceMesh landmark indices used ---

    LEFT_EYE_OUTER = 33
    RIGHT_EYE_OUTER = 263

    LEFT_EYE_TOP = 159
    LEFT_EYE_BOTTOM = 145

    RIGHT_EYE_TOP = 386
    RIGHT_EYE_BOTTOM = 374

    LEFT_BROW = 105
    RIGHT_BROW = 334

    MOUTH_LEFT = 61
    MOUTH_RIGHT = 291

    MOUTH_TOP = 13
    MOUTH_BOTTOM = 14

    # --- Tunable thresholds (normalized by interocular distance) ---
    # These are heuristic starting points; adjust per camera /
    # subject distance if results feel off.

    SMILE_THRESHOLD = 0.02
    FROWN_THRESHOLD = -0.02

    MOUTH_OPEN_THRESHOLD = 0.10

    BROW_RAISE_THRESHOLD = 0.32
    BROW_LOWER_THRESHOLD = 0.22

    def __init__(self) -> None:
        """No model to load -- classification is pure landmark geometry."""
        pass

    # ------------------------------------------------------------------
    # Emotion classifier (unchanged rules)
    # ------------------------------------------------------------------

    def _point(
        self,
        landmarks: List[Dict[str, float]],
        idx: int,
    ) -> np.ndarray:
        """Fetch a landmark by index as a 2D numpy point (x, y).

        Args:
            landmarks: List of {"x", "y", "z"} landmark dicts.
            idx: FaceMesh landmark index.

        Returns:
            A 2-element numpy array [x, y].
        """
        p = landmarks[idx]

        return np.array([p["x"], p["y"]])

    def predict_emotion(
        self,
        landmarks: Optional[List[Dict[str, float]]],
    ) -> Tuple[str, float]:
        """Classify an emotion from a single face's FaceMesh landmarks.

        Args:
            landmarks: List of {"x", "y", "z"} landmark dicts for one
                face, as produced by FaceDetector.

        Returns:
            (emotion_label, confidence). Returns ("Unknown", 0.0) if
            landmarks are missing or degenerate.
        """
        if landmarks is None or len(landmarks) == 0:
            return "Unknown", 0.0

        left_eye_outer = self._point(landmarks, self.LEFT_EYE_OUTER)
        right_eye_outer = self._point(landmarks, self.RIGHT_EYE_OUTER)

        scale = np.linalg.norm(left_eye_outer - right_eye_outer)

        if scale == 0:
            return "Unknown", 0.0

        mouth_left = self._point(landmarks, self.MOUTH_LEFT)
        mouth_right = self._point(landmarks, self.MOUTH_RIGHT)

        mouth_top = self._point(landmarks, self.MOUTH_TOP)
        mouth_bottom = self._point(landmarks, self.MOUTH_BOTTOM)

        left_brow = self._point(landmarks, self.LEFT_BROW)
        right_brow = self._point(landmarks, self.RIGHT_BROW)

        left_eye_top = self._point(landmarks, self.LEFT_EYE_TOP)
        right_eye_top = self._point(landmarks, self.RIGHT_EYE_TOP)

        # Mouth openness (vertical gap between lips)

        mouth_open = float((mouth_bottom[1] - mouth_top[1]) / scale)

        # Mouth corner lift: positive => corners raised (happy),
        # negative => corners drooped (sad). Image y grows downward.

        mouth_mid_y = (mouth_top[1] + mouth_bottom[1]) / 2
        corner_y = (mouth_left[1] + mouth_right[1]) / 2

        smile_metric = float((mouth_mid_y - corner_y) / scale)

        # Eyebrow-to-eye distance: smaller => brows lowered (angry),
        # larger => brows raised (surprise/fear).

        brow_eye_left = (left_eye_top[1] - left_brow[1]) / scale
        brow_eye_right = (right_eye_top[1] - right_brow[1]) / scale

        brow_eye_dist = float((brow_eye_left + brow_eye_right) / 2)

        # --- Decision rules (priority order matters) ---

        if (
            mouth_open > self.MOUTH_OPEN_THRESHOLD
            and brow_eye_dist > self.BROW_RAISE_THRESHOLD
        ):
            confidence = min(
                1.0,
                (mouth_open - self.MOUTH_OPEN_THRESHOLD)
                + (brow_eye_dist - self.BROW_RAISE_THRESHOLD),
            )

            return "Surprise", float(confidence)

        if brow_eye_dist < self.BROW_LOWER_THRESHOLD:
            confidence = min(
                1.0,
                (self.BROW_LOWER_THRESHOLD - brow_eye_dist) * 5,
            )

            return "Angry", float(confidence)

        if smile_metric > self.SMILE_THRESHOLD:
            confidence = min(1.0, smile_metric * 10)

            return "Happy", float(confidence)

        if smile_metric < self.FROWN_THRESHOLD:
            confidence = min(1.0, abs(smile_metric) * 10)

            return "Sad", float(confidence)

        return "Neutral", float(1.0 - min(abs(smile_metric) * 10, 1.0))

    # ------------------------------------------------------------------
    # Realtime API
    # ------------------------------------------------------------------

    def process_frame(
        self,
        frame: Optional[np.ndarray],
        face_result: Optional[Dict[str, Any]],
        draw: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Classify expressions for every face already detected upstream.

        This is the realtime entry point. It never runs its own face
        detector -- it reuses the bounding boxes and landmarks supplied
        in `face_result` (the output of FaceDetector.process_frame()
        for this same frame). It performs no file writing, no folder
        creation, and no JSON/video generation.

        Args:
            frame: A single OpenCV BGR frame (numpy array). If None or
                empty, an empty result is returned instead of raising.
            face_result: The dict returned by
                FaceDetector.process_frame(), shaped
                {"people": [{"person_id", "bbox", "landmarks"}, ...]}.
                If None or empty, an empty result is returned.
            draw: If True, draw bounding boxes, the emotion label, and
                confidence on a copy of the frame and return that
                annotated frame. If False, the original frame is
                returned untouched.

        Returns:
            A tuple of (frame_to_return, result) where result has the
            shape:
                {
                    "people": [
                        {
                            "person_id": int,
                            "emotion": str,
                            "confidence": float,
                            "bbox": {"x1": int, "y1": int, "x2": int, "y2": int}
                        },
                        ...
                    ]
                }
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return frame, {"people": []}

        if not face_result or not face_result.get("people"):
            return frame, {"people": []}

        height, width = frame.shape[:2]

        output_frame = frame.copy() if draw else frame

        people: List[Dict[str, Any]] = []

        for person in face_result["people"]:
            box = person.get("bbox")

            if box is None:
                continue

            x1 = max(0, box["x1"])
            y1 = max(0, box["y1"])
            x2 = min(width, box["x2"])
            y2 = min(height, box["y2"])

            if x2 <= x1 or y2 <= y1:
                continue

            emotion, confidence = self.predict_emotion(
                person.get("landmarks")
            )

            result_entry = {
                "person_id": person["person_id"],
                "emotion": emotion,
                "confidence": confidence,
                "bbox": box,
            }
            people.append(result_entry)

            if draw:
                self._draw_expression(
                    output_frame, box, emotion, confidence
                )

        return output_frame, {"people": people}

    # ------------------------------------------------------------------
    # Offline API (unchanged signature, now built on process_frame)
    # ------------------------------------------------------------------

    def process_video(
        self,
        video_path: str,
        face_profile_path: str = "output/face_profile.json",
        output_folder: str = "output",
    ) -> Dict[str, Any]:
        """Process a full video offline: annotate frames, save a JSON
        expression profile, and generate an output video.

        Behaviour is preserved from the original implementation. All
        per-frame classification now goes through process_frame() so
        the logic is never duplicated between realtime and offline
        paths.

        Args:
            video_path: Path to the input video file.
            face_profile_path: Path to the face_profile.json produced
                by FaceDetector.process_video() for the same video.
            output_folder: Root folder under which frames/, video/, and
                the JSON profile are written.

        Returns:
            The expression_profile dict that was also written to disk.
        """
        with open(face_profile_path, "r") as f:
            face_profile = json.load(f)

        cap = cv2.VideoCapture(video_path)

        fps = face_profile["video_info"]["fps"]

        frame_folder = os.path.join(output_folder, "expression_frames")
        video_folder = os.path.join(output_folder, "expression_video")
        profile_folder = os.path.join(output_folder, "expression")

        os.makedirs(frame_folder, exist_ok=True)
        os.makedirs(video_folder, exist_ok=True)
        os.makedirs(profile_folder, exist_ok=True)

        expression_profile: Dict[str, Any] = {
            "video_info": face_profile["video_info"],
            "frames": [],
        }

        frame_id = 0

        while True:
            success, frame = cap.read()

            if not success:
                break

            face_frame = (
                face_profile["frames"][frame_id]
                if frame_id < len(face_profile["frames"])
                else {"people": []}
            )

            annotated_frame, result = self.process_frame(
                frame, face_frame, draw=True
            )

            frame_data = {
                "frame_id": frame_id,
                "timestamp": round(frame_id / fps, 3) if fps else 0.0,
                "people": result["people"],
            }

            expression_profile["frames"].append(frame_data)

            cv2.imwrite(
                os.path.join(frame_folder, f"frame_{frame_id:05d}.jpg"),
                annotated_frame,
            )

            frame_id += 1

        cap.release()

        profile_path = os.path.join(
            profile_folder, "expression_profile.json"
        )

        with open(profile_path, "w") as f:
            json.dump(expression_profile, f, indent=4)

        self.create_video(
            frame_folder,
            os.path.join(video_folder, "output.mp4"),
            fps,
        )

        self.print_statistics(expression_profile)

        print("✅ Expression Profile Saved")

        return expression_profile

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

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            writer.append_data(img)

        writer.close()

        print("✅ Expression Video Saved")

    def print_statistics(
        self,
        expression_profile: Dict[str, Any],
    ) -> None:
        """Print a simple emotion-frequency distribution for a video.

        Kept exactly as before.

        Args:
            expression_profile: The dict returned by process_video().
        """
        counts: Dict[str, int] = {}

        for frame in expression_profile["frames"]:
            for person in frame["people"]:
                emotion = person["emotion"]

                counts[emotion] = counts.get(emotion, 0) + 1

        print()
        print("Emotion Distribution")
        print("----------------------")

        for emotion, count in counts.items():
            print(f"{emotion:<12}: {count}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _draw_expression(
        image: np.ndarray,
        bbox: Dict[str, int],
        emotion: str,
        confidence: float,
    ) -> None:
        """Draw a bounding box and an emotion/confidence label, in place.

        Args:
            image: The frame to draw on (mutated in place).
            bbox: {"x1", "y1", "x2", "y2"} bounding box.
            emotion: Predicted emotion label.
            confidence: Predicted emotion confidence in [0, 1].
        """
        x1, y1, x2, y2 = bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            image,
            f"{emotion} {confidence:.2f}",
            (x1, max(y1 - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )