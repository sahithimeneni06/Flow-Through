"""
Production-grade Motion Continuity Tracker.

Supports both offline batch processing of a saved pose profile and
realtime frame-by-frame processing suitable for integration into a
Flask + SocketIO pipeline.
"""

from __future__ import annotations

import os
import json
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Union

import numpy as np

BODY_PARTS = [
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

NUM_JOINTS = len(BODY_PARTS)


class MotionTracker:
    """Tracks joint-level motion (velocity, acceleration, speed, trajectory).

    Designed to sit in the realtime pipeline:
        Camera Frame -> PoseDetector.process_frame() ->
        MotionTracker.process_frame() -> MotionSimilarity -> Continuity

    Two modes are supported:
        * Offline: process_pose_profile(...) - preserves the legacy
          signature and disk-writing behavior, but internally delegates
          per-frame motion math to process_frame() so logic lives in one
          place.
        * Realtime: process_frame(pose_result) - NEW API. Consumes the
          dict produced by PoseDetector.process_frame() directly (never a
          video, image, or JSON file) and maintains temporal history
          internally across calls.

    The tracker is stateful: create one instance and call process_frame()
    repeatedly. Call reset() to clear history (e.g. when switching videos).
    """

    def __init__(self, history_size: int = 30, fps: float = 30.0) -> None:
        """Initialize temporal history buffers and reusable arrays.

        Args:
            history_size: Max number of past frames to retain. Older
                frames are discarded automatically once this is exceeded.
            fps: Frame rate used to convert positional deltas into
                per-second velocity/acceleration. Overridable per offline
                profile via process_pose_profile().
        """
        self._history_size = history_size
        self._fps = fps

        # Each entry is an (NUM_JOINTS, 2) float32 array of joint positions.
        self.history: Deque[np.ndarray] = deque(maxlen=history_size)

        # Most recent velocity, kept to compute acceleration without
        # recomputing from full history.
        self._prev_velocity: Optional[np.ndarray] = None

        self._frame_index: int = 0

    # ------------------------------------------------------------------
    # Public control
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear all temporal history and counters.

        Call this when switching to a new video/stream so motion from
        the previous sequence does not leak into the next.
        """
        self.history.clear()
        self._prev_velocity = None
        self._frame_index = 0

    # ------------------------------------------------------------------
    # Input parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_positions(pose_result: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
        """Extract a (NUM_JOINTS, 2) position array from a pose_result dict.

        Accepts the realtime PoseDetector output format:
            {"people": [{"person_id": 0, "keypoints": [...]}]}
        where each keypoint entry may be a [x, y] pair, an (x, y) tuple,
        or a {"x": ..., "y": ...} dict. Also tolerates a legacy dict of
        named keypoints (e.g. {"left_wrist": {"x": .., "y": ..}, ...}).

        Args:
            pose_result: Output of PoseDetector.process_frame(), or None.

        Returns:
            (NUM_JOINTS, 2) float32 array, or None if no usable person /
            keypoints are present.
        """
        if not pose_result or not isinstance(pose_result, dict):
            return None

        people = pose_result.get("people")

        if not people:
            return None

        person = people[0]
        keypoints = person.get("keypoints") if isinstance(person, dict) else None

        if not keypoints:
            return None

        positions = np.zeros((NUM_JOINTS, 2), dtype=np.float32)

        if isinstance(keypoints, dict):
            for idx, part in enumerate(BODY_PARTS):
                kp = keypoints.get(part)
                if kp is None:
                    continue
                positions[idx] = MotionTracker._coerce_point(kp)
            return positions

        if isinstance(keypoints, (list, tuple)):
            count = min(len(keypoints), NUM_JOINTS)
            for idx in range(count):
                positions[idx] = MotionTracker._coerce_point(keypoints[idx])
            return positions

        return None

    @staticmethod
    def _coerce_point(kp: Union[Dict[str, float], List[float], tuple]) -> np.ndarray:
        """Coerce a single keypoint entry into an [x, y] float array.

        Args:
            kp: Either a {"x": .., "y": ..} dict or an [x, y]-like sequence.

        Returns:
            2-element float array. [0.0, 0.0] if the entry is malformed.
        """
        try:
            if isinstance(kp, dict):
                return np.array([float(kp.get("x", 0.0)), float(kp.get("y", 0.0))])
            if isinstance(kp, (list, tuple)) and len(kp) >= 2:
                return np.array([float(kp[0]), float(kp[1])])
        except (TypeError, ValueError):
            pass
        return np.array([0.0, 0.0])

    # ------------------------------------------------------------------
    # History management
    # ------------------------------------------------------------------

    def update_history(self, positions: np.ndarray) -> None:
        """Append a new frame's joint positions to history.

        Older frames beyond `history_size` are discarded automatically
        by the underlying deque.

        Args:
            positions: (NUM_JOINTS, 2) array of joint positions.
        """
        self.history.append(positions)

    # ------------------------------------------------------------------
    # Motion computation helpers
    # ------------------------------------------------------------------

    def compute_velocity(
        self,
        current: np.ndarray,
        previous: Optional[np.ndarray],
        fps: Optional[float] = None,
    ) -> np.ndarray:
        """Compute per-joint velocity between two consecutive frames.

        Args:
            current: (NUM_JOINTS, 2) current joint positions.
            previous: (NUM_JOINTS, 2) previous joint positions, or None
                if this is the first frame.
            fps: Frame rate to scale the positional delta into a
                per-second rate. Defaults to the tracker's configured fps.

        Returns:
            (NUM_JOINTS, 2) velocity array. Zeros if there is no
            previous frame.
        """
        if previous is None:
            return np.zeros_like(current)

        rate = fps if fps is not None else self._fps
        return (current - previous) * rate

    def compute_acceleration(
        self,
        velocity: np.ndarray,
        prev_velocity: Optional[np.ndarray],
        fps: Optional[float] = None,
    ) -> np.ndarray:
        """Compute per-joint acceleration between two consecutive velocities.

        Args:
            velocity: (NUM_JOINTS, 2) current velocity array.
            prev_velocity: (NUM_JOINTS, 2) previous velocity array, or
                None if insufficient history is available.
            fps: Frame rate to scale the velocity delta. Defaults to the
                tracker's configured fps.

        Returns:
            (NUM_JOINTS, 2) acceleration array. Zeros if there is no
            previous velocity.
        """
        if prev_velocity is None:
            return np.zeros_like(velocity)

        rate = fps if fps is not None else self._fps
        return (velocity - prev_velocity) * rate

    @staticmethod
    def compute_speed(velocity: np.ndarray) -> np.ndarray:
        """Compute per-joint scalar speed (motion magnitude) from velocity.

        Args:
            velocity: (NUM_JOINTS, 2) velocity array.

        Returns:
            (NUM_JOINTS,) array of speed magnitudes.
        """
        return np.linalg.norm(velocity, axis=-1)

    @staticmethod
    def compute_active_joint(speed: np.ndarray) -> str:
        """Identify the joint with the highest current speed.

        Args:
            speed: (NUM_JOINTS,) array of per-joint speeds.

        Returns:
            Name of the most active joint, or "none" if speed is empty
            or entirely non-finite.
        """
        if speed is None or speed.size == 0 or not np.any(np.isfinite(speed)):
            return "none"

        safe_speed = np.nan_to_num(speed, nan=0.0, posinf=0.0, neginf=0.0)
        index = int(np.argmax(safe_speed))
        return BODY_PARTS[index] if index < len(BODY_PARTS) else "none"

    def _trajectory_for_joint(self, joint_index: int) -> List[List[float]]:
        """Return the stored positional trajectory for a single joint.

        Args:
            joint_index: Index into BODY_PARTS / the history arrays.

        Returns:
            List of [x, y] positions across retained history, oldest
            first. Empty list if history is empty or index is invalid.
        """
        if not self.history or not (0 <= joint_index < NUM_JOINTS):
            return []
        return [frame[joint_index].tolist() for frame in self.history]

    @staticmethod
    def _empty_motion_result(frame_index: int) -> Dict[str, Any]:
        """Build a zeroed-out motion result for missing/invalid input.

        Args:
            frame_index: Current frame counter to report back.

        Returns:
            Dict matching the standard process_frame() output shape,
            with zero velocity/acceleration/speed and no active joint.
        """
        return {
            "motion": {
                "velocity": np.zeros((NUM_JOINTS, 2)).tolist(),
                "speed": np.zeros(NUM_JOINTS).tolist(),
                "acceleration": np.zeros((NUM_JOINTS, 2)).tolist(),
                "trajectory": [],
                "active_joint": "none",
                "average_speed": 0.0,
                "frame_index": frame_index,
            }
        }

    # ------------------------------------------------------------------
    # Public realtime API
    # ------------------------------------------------------------------

    def process_frame(self, pose_result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Process a single realtime pose result and update motion state.

        Consumes the direct output of PoseDetector.process_frame() and
        maintains temporal history internally across calls. Never reads
        from or writes to disk.

        Args:
            pose_result: {"people": [{"person_id": 0, "keypoints": [...]}]}
                as produced by the pose stage of the pipeline. May be
                None or empty if no person was detected this frame.

        Returns:
            {"motion": {"velocity", "speed", "acceleration", "trajectory",
             "active_joint", "average_speed", "frame_index"}}
        """
        positions = self._extract_positions(pose_result)

        if positions is None:
            result = self._empty_motion_result(self._frame_index)
            self._frame_index += 1
            return result

        previous_positions = self.history[-1] if self.history else None

        velocity = self.compute_velocity(positions, previous_positions)
        acceleration = self.compute_acceleration(velocity, self._prev_velocity)
        speed = self.compute_speed(velocity)
        active_joint = self.compute_active_joint(speed)
        average_speed = float(np.mean(speed)) if speed.size else 0.0

        self.update_history(positions)
        self._prev_velocity = velocity

        active_index = BODY_PARTS.index(active_joint) if active_joint in BODY_PARTS else -1
        trajectory = self._trajectory_for_joint(active_index)

        result: Dict[str, Any] = {
            "motion": {
                "velocity": velocity.tolist(),
                "speed": speed.tolist(),
                "acceleration": acceleration.tolist(),
                "trajectory": trajectory,
                "active_joint": active_joint,
                "average_speed": average_speed,
                "frame_index": self._frame_index,
            }
        }

        self._frame_index += 1

        return result

    # ------------------------------------------------------------------
    # Public offline API (backward compatible)
    # ------------------------------------------------------------------

    def process_pose_profile(
        self,
        pose_profile_path: str = "output/pose_profile.json",
        output_folder: str = "output",
    ) -> Dict[str, Any]:
        """Process a saved pose profile JSON, preserving legacy behavior.

        Signature is unchanged from the original implementation. Motion
        math is delegated entirely to process_frame() so no logic is
        duplicated between offline and realtime paths. History is reset
        before and after this call so it does not interfere with any
        concurrent realtime usage of this same instance.

        Args:
            pose_profile_path: Path to the pose profile JSON produced by
                the pose detection stage.
            output_folder: Root folder under which the motion profile is
                saved (written to `<output_folder>/motion/`).

        Returns:
            The full motion profile dictionary (also saved to disk).
        """
        with open(pose_profile_path, "r") as f:
            pose_profile = json.load(f)

        fps = pose_profile.get("video_info", {}).get("fps", self._fps) or self._fps

        original_fps = self._fps
        self._fps = fps
        self.reset()

        frames = pose_profile.get("frames", [])
        per_frame_motion: List[Dict[str, Any]] = []

        for frame in frames:
            pose_result = {"people": frame.get("people", [])}
            frame_result = self.process_frame(pose_result)
            per_frame_motion.append(frame_result["motion"])

        motion_profile = self._build_offline_profile(pose_profile, per_frame_motion)

        self._save_profile(motion_profile, output_folder)

        print("\u2705 Motion Profile Saved")

        self.reset()
        self._fps = original_fps

        return motion_profile

    @staticmethod
    def _build_offline_profile(
        pose_profile: Dict[str, Any],
        per_frame_motion: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Assemble the full offline motion profile dict.

        Args:
            pose_profile: The loaded source pose profile (for video_info).
            per_frame_motion: List of per-frame "motion" dicts produced
                by process_frame().

        Returns:
            Dict containing video_info, total_frames, and aggregated
            velocity/speed/acceleration/average_speed series.
        """
        velocity = [m["velocity"] for m in per_frame_motion]
        speed = [m["speed"] for m in per_frame_motion]
        acceleration = [m["acceleration"] for m in per_frame_motion]
        average_speed = [m["average_speed"] for m in per_frame_motion]
        active_joint = [m["active_joint"] for m in per_frame_motion]

        return {
            "video_info": pose_profile.get("video_info", {}),
            "total_frames": len(per_frame_motion),
            "velocity": velocity,
            "speed": speed,
            "acceleration": acceleration,
            "average_speed": average_speed,
            "active_joint": active_joint,
        }

    @staticmethod
    def _save_profile(profile: Dict[str, Any], output_folder: str) -> None:
        """Persist the motion profile JSON to disk.

        Args:
            profile: The motion profile dictionary to serialize.
            output_folder: Root folder; JSON is written under
                `<output_folder>/motion/motion_profile.json`.
        """
        target_dir = os.path.join(output_folder, "motion")
        os.makedirs(target_dir, exist_ok=True)

        output_path = os.path.join(target_dir, "motion_profile.json")

        with open(output_path, "w") as f:
            json.dump(profile, f, indent=4)

    def most_active_joint(self, motion_profile: Dict[str, Any]) -> str:
        """Report the overall most active joint across an offline profile.

        Args:
            motion_profile: Output of process_pose_profile().

        Returns:
            Name of the joint with the highest mean average_speed across
            all frames.
        """
        average_speed = np.array(motion_profile.get("average_speed", []))

        if average_speed.size == 0:
            print("Most Active Joint : none (no data)")
            return "none"

        # average_speed here is a scalar-per-frame series; fall back to
        # per-joint speed series for a true per-joint ranking if present.
        speed_series = motion_profile.get("speed", [])

        if speed_series:
            per_joint_mean = np.mean(np.array(speed_series), axis=0)
            index = int(np.argmax(per_joint_mean))
            joint = BODY_PARTS[index] if index < len(BODY_PARTS) else "none"
            print("Most Active Joint :")
            print(joint)
            print(f"Average Speed : {per_joint_mean[index]:.2f}")
            return joint

        print("Most Active Joint : none (no per-joint data)")
        return "none"