"""
face.py

Face detection module built on MediaPipe FaceMesh.

Provides two complementary APIs:

    * process_frame(frame, draw=False)
        Realtime, in-memory, single-frame detection. No disk I/O.
        Intended for use inside a Flask + SocketIO backend (or any
        other realtime pipeline).

    * process_video(video_path, output_folder="output")
        Offline, whole-video processing. Preserves the original
        behaviour: writes annotated frames, a JSON face profile, and
        an output video. Internally calls process_frame() for every
        frame so detection logic is never duplicated.

The FaceDetector class name and the process_video() signature are
kept fully backward compatible with the original implementation.
"""

import os
import json
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm
import mediapipe as mp


class FaceDetector:
    """Realtime + offline face landmark detector backed by MediaPipe FaceMesh.

    The MediaPipe model is created once in __init__ and reused for every
    frame, both in realtime (process_frame) and offline (process_video)
    modes.
    """

    def __init__(
        self,
        max_num_faces: int = 5,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        """Initialize the MediaPipe FaceMesh model.

        Args:
            max_num_faces: Maximum number of faces to detect per frame.
            min_detection_confidence: Minimum confidence for face detection.
            min_tracking_confidence: Minimum confidence for landmark tracking.
        """
        self.mp_face_mesh = mp.solutions.face_mesh

        self.model = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_num_faces,
            refine_landmarks=True,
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
        """Run face detection on a single BGR frame.

        This is the realtime entry point. It performs no file writing,
        no folder creation, and no JSON/video generation -- it only
        returns Python objects (plus, optionally, an annotated copy of
        the frame).

        Args:
            frame: A single OpenCV BGR frame (numpy array). If None or
                empty, an empty result is returned instead of raising.
            draw: If True, draw bounding boxes and landmarks on a copy
                of the frame and return that annotated frame. If False,
                the original frame is returned untouched.

        Returns:
            A tuple of (frame_to_return, result) where result has the
            shape:
                {
                    "people": [
                        {
                            "person_id": int,
                            "bbox": {"x1": int, "y1": int, "x2": int, "y2": int},
                            "landmarks": [{"x": float, "y": float, "z": float}, ...]
                        },
                        ...
                    ]
                }
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return frame, {"people": []}

        height, width = frame.shape[:2]

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.model.process(rgb_frame)

        output_frame = frame.copy() if draw else frame

        people: List[Dict[str, Any]] = []

        if results.multi_face_landmarks:
            for idx, face_landmarks in enumerate(results.multi_face_landmarks):
                landmarks = self._extract_landmarks(
                    face_landmarks, width, height
                )
                bbox = self._compute_bbox(landmarks)

                person = {
                    "person_id": idx,
                    "bbox": bbox,
                    "landmarks": landmarks,
                }
                people.append(person)

                if draw:
                    self._draw_face(output_frame, bbox, landmarks)

        return output_frame, {"people": people}

    # ------------------------------------------------------------------
    # Offline API (unchanged signature, now built on process_frame)
    # ------------------------------------------------------------------

    def process_video(
        self,
        video_path: str,
        output_folder: str = "output",
    ) -> Dict[str, Any]:
        """Process a full video offline: annotate frames, save a JSON
        face profile, and generate an output video.

        Behaviour is preserved from the original implementation. All
        per-frame detection now goes through process_frame() so the
        detection logic is never duplicated between realtime and
        offline paths.

        Args:
            video_path: Path to the input video file.
            output_folder: Root folder under which frames/, video/, and
                the JSON profile are written.

        Returns:
            The face_profile dict that was also written to disk.
        """
        frame_folder = os.path.join(output_folder, "face_frames")
        video_folder = os.path.join(output_folder, "face_video")

        os.makedirs(frame_folder, exist_ok=True)
        os.makedirs(video_folder, exist_ok=True)

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise Exception(f"Cannot open {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        face_profile: Dict[str, Any] = {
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
                "people": result["people"],
            }

            face_profile["frames"].append(frame_data)

            cv2.imwrite(
                os.path.join(frame_folder, f"frame_{frame_id:05d}.jpg"),
                annotated_frame,
            )

            frame_id += 1

        cap.release()

        with open(
            os.path.join(output_folder, "face_profile.json"), "w"
        ) as f:
            json.dump(face_profile, f, indent=4)

        self.create_video(
            frame_folder,
            os.path.join(video_folder, "output.mp4"),
            fps,
        )

        print("✅ Face Profile Saved")
        print("✅ Face Video Saved")

        return face_profile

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
            output_path: Path to write the resulting .mp4 to.
            fps: Frames per second for the output video.
        """
        frames = sorted(os.listdir(frame_folder))

        if len(frames) == 0:
            return

        first = cv2.imread(os.path.join(frame_folder, frames[0]))
        h, w, _ = first.shape

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (w, h),
        )

        for frame in tqdm(frames):
            img = cv2.imread(os.path.join(frame_folder, frame))
            writer.write(img)

        writer.release()

        print("✅ Face video saved successfully")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_landmarks(
        face_landmarks: Any,
        width: int,
        height: int,
    ) -> List[Dict[str, float]]:
        """Convert MediaPipe's normalized landmarks into pixel-space dicts.

        Args:
            face_landmarks: A single face's landmark_list from MediaPipe.
            width: Frame width in pixels.
            height: Frame height in pixels.

        Returns:
            A list of {"x": float, "y": float, "z": float} dicts in
            pixel coordinates (z stays in MediaPipe's relative scale).
        """
        landmarks: List[Dict[str, float]] = []

        for lm in face_landmarks.landmark:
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
    def _draw_face(
        image: np.ndarray,
        bbox: Dict[str, int],
        landmarks: List[Dict[str, float]],
    ) -> None:
        """Draw a bounding box and landmark points onto image, in place.

        Args:
            image: The frame to draw on (mutated in place).
            bbox: {"x1", "y1", "x2", "y2"} bounding box.
            landmarks: List of {"x", "y", "z"} landmark dicts.
        """
        cv2.rectangle(
            image,
            (bbox["x1"], bbox["y1"]),
            (bbox["x2"], bbox["y2"]),
            (0, 255, 0),
            2,
        )

        for point in landmarks:
            cv2.circle(
                image,
                (int(point["x"]), int(point["y"])),
                1,
                (255, 0, 0),
                -1,
            )