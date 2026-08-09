from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple, Callable

import numpy as np
import cv2

from src.pose import PoseDetector
from src.face import FaceDetector
from src.hand import HandDetector
from src.background import BackgroundMatcher
from src.motion import MotionTracker
from src.expression import ExpressionDetector

from src.pose_similarity import PoseSimilarity
from src.motion_similarity import MotionSimilarity
from src.face_similarity import FaceSimilarity
from src.hand_similarity import HandSimilarity
from src.background_similarity import BackgroundSimilarity
from src.expression_similarity import ExpressionSimilarity

from src.continuity import ContinuityScorer
from src.auto_recorder import AutoRecorder
from src.overlay import OverlayGenerator


logger = logging.getLogger(__name__)


# Conceptual weights, documented per spec. If ContinuityScorer exposes its
# own ``weights`` attribute, that is treated as authoritative and this is
# only used as a fallback (e.g. if calculate() cannot be invoked in-memory).
ACTIVE_FEATURES: List[str] = ["pose", "motion", "face"]
INACTIVE_FEATURES: List[str] = ["hand", "expression", "lighting", "background"]

ACTIVE_WEIGHTS: Dict[str, float] = {
    "pose": 0.30 / 0.70,     # ~0.4286
    "motion": 0.25 / 0.70,   # ~0.3571
    "face": 0.15 / 0.70,     # ~0.2143
}

DEFAULT_READY_THRESHOLD = 85.0

FEEDBACK_MESSAGES: Dict[str, str] = {
    "pose": "Match your body position.",
    "motion": "Match the movement timing.",
    "face": "Match your facial expression.",
}

RECORDER_DRIVEN_STATES = {"COUNTDOWN", "RECORDING", "COMPLETED"}



class ContinuityPipeline:
    """Realtime, thread-safe continuity scoring pipeline."""

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config: Dict[str, Any] = config or {}

        # ---- components, initialized ONCE ----
        self.pose = PoseDetector()
        self.face = FaceDetector()
        self.hand = HandDetector()
        self.background = BackgroundMatcher()
        self.motion = MotionTracker()
        self.expression = ExpressionDetector()

        self.pose_similarity = PoseSimilarity()
        self.motion_similarity = MotionSimilarity()
        self.face_similarity = FaceSimilarity()
        self.hand_similarity = HandSimilarity()
        self.background_similarity = BackgroundSimilarity()
        self.expression_similarity = ExpressionSimilarity()

        self.continuity = ContinuityScorer(weights=ACTIVE_WEIGHTS, ready_threshold=DEFAULT_READY_THRESHOLD)
        self.recorder = AutoRecorder()
        self.overlay = OverlayGenerator()


        # ---- reference state (populated once by prepare_reference) ----
        self.reference: Dict[str, Optional[List[Any]]] = {
            "pose": None,
            "face": None,
            "hand": None,
            "background": None,
            "expression": None,
            "motion": None,
        }
        self.reference_meta: Dict[str, Any] = {}
        self.reference_ready: bool = False

        # ---- realtime state ----
        self.frame_id: int = 0
        self.previous_current_features: Dict[str, Any] = {}
        self.last_result: Optional[Dict[str, Any]] = None
        self.last_continuity_score: float = 0.0

        perf_window = int(self.config.get("perf_window", 60))
        self.processing_times: deque = deque(maxlen=perf_window)

        self.ready_threshold: float = float(
            self.config.get("ready_threshold", DEFAULT_READY_THRESHOLD)
        )

        self._lock = threading.Lock()

        logger.info("ContinuityPipeline initialized (models loaded once).")

    # ------------------------------------------------------------------
    # Reference preparation
    # ------------------------------------------------------------------

    def prepare_reference(
        self, 
        reference_video: str,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> Dict[str, Any]:
        """
        Process the reference video exactly once and store its feature
        sequence in memory. Must be called before ``process_frame``.
        """
        if not reference_video:
            raise ValueError("reference_video path must be provided.")

        logger.info("Preparing reference from: %s", reference_video)

        cap = cv2.VideoCapture(reference_video)
        if not cap.isOpened():
            raise ValueError(f"Could not open reference video: {reference_video}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count_prop = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        
        target_fps = int(self.config.get("reference_analysis_fps", 10))
        duration = frame_count_prop / fps if fps else 0.0
        
        target_frame_count = int(duration * target_fps) if fps else frame_count_prop
        if target_frame_count <= 0 or target_frame_count > frame_count_prop:
            target_frame_count = frame_count_prop
            
        import numpy as np
        sampled_indices = set(np.linspace(0, frame_count_prop - 1, target_frame_count).astype(int))

        logger.info("[REFERENCE] video loaded: %d frames", frame_count_prop)
        logger.info("[REFERENCE] sampling: %d -> %d frames", frame_count_prop, len(sampled_indices))

        pose_seq: List[Any] = []
        face_seq: List[Any] = []
        hand_seq: List[Any] = []
        background_seq: List[Any] = []
        expression_seq: List[Any] = []
        motion_seq: List[Any] = []
        sampled_timestamps: List[float] = []

        prev_features: Dict[str, Any] = {}
        frames_read = 0
        processed_frames = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                
                if frames_read in sampled_indices:
                    features = self._extract_features(frame, prev_features)
    
                    pose_seq.append(features.get("pose"))
                    face_seq.append(features.get("face"))
                    hand_seq.append(features.get("hand"))
                    background_seq.append(features.get("background"))
                    expression_seq.append(features.get("expression"))
                    motion_seq.append(features.get("motion"))
                    sampled_timestamps.append(frames_read / fps if fps else 0.0)
    
                    prev_features = features
                    processed_frames += 1
                    
                    if progress_callback:
                        progress_callback(processed_frames, len(sampled_indices))
                
                frames_read += 1
        finally:
            cap.release()

        if frames_read == 0:
            raise ValueError(f"Reference video has no readable frames: {reference_video}")

        with self._lock:
            self.reference = {
                "pose": pose_seq,
                "face": face_seq,
                "hand": hand_seq,
                "background": background_seq,
                "expression": expression_seq,
                "motion": motion_seq,
            }
            self.reference_meta = {
                "fps": fps,
                "frame_count": frames_read,
                "duration": duration,
                "sampled_frame_indices": sorted(list(sampled_indices)),
                "sampled_timestamps": sampled_timestamps,
                "target_fps": target_fps
            }
            self.reference_ready = True

        features_present = {
            "pose": any(v is not None for v in pose_seq),
            "face": any(v is not None for v in face_seq),
            "hand": any(v is not None for v in hand_seq),
            "background": any(v is not None for v in background_seq),
            "expression": any(v is not None for v in expression_seq),
            "motion": any(v is not None for v in motion_seq),
        }

        missing = [k for k, present in features_present.items() if not present]
        if missing:
            logger.warning("Reference video missing usable features for: %s", missing)

        summary = {
            "ready": True,
            "fps": fps,
            "frame_count": frames_read,
            "duration": self.reference_meta["duration"],
            "features": features_present,
            "sampled_frames": len(sampled_indices)
        }
        return summary

    def save_reference(self, filepath: str) -> None:
        import pickle
        with self._lock:
            if not self.reference_ready:
                raise ValueError("Reference not ready to save.")
            data = {
                "reference": self.reference,
                "reference_meta": self.reference_meta
            }
            with open(filepath, "wb") as f:
                pickle.dump(data, f)
        logger.info("Reference saved to %s", filepath)

    def load_reference(self, filepath: str) -> Dict[str, Any]:
        import pickle
        import os
        if not os.path.isfile(filepath):
            raise ValueError(f"Reference file not found: {filepath}")
            
        with open(filepath, "rb") as f:
            data = pickle.load(f)
            
        with self._lock:
            self.reference = data["reference"]
            self.reference_meta = data["reference_meta"]
            self.reference_ready = True
            
        fps = self.reference_meta.get("fps", 0.0)
        frames_read = self.reference_meta.get("frame_count", 0)
        duration = self.reference_meta.get("duration", 0.0)
        
        features_present = {
            k: any(v is not None for v in seq) 
            for k, seq in self.reference.items() if seq
        }
        
        summary = {
            "ready": True,
            "fps": fps,
            "frame_count": frames_read,
            "duration": duration,
            "features": features_present,
        }
        logger.info("Reference loaded from %s", filepath)
        return summary

    # ------------------------------------------------------------------
    # Realtime processing
    # ------------------------------------------------------------------

    def process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Process a single realtime camera frame against the in-memory
        reference. Must never raise — all failures are converted into a
        controlled error payload so the websocket/Flask server keeps
        running.
        """
        start = time.perf_counter()

        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return {
                "error": True,
                "error_component": "frame",
                "message": "Invalid frame received.",
                "frame_id": self.frame_id,
            }

        with self._lock:
            if not self.reference_ready:
                return {
                    "error": True,
                    "error_component": "reference",
                    "message": "Reference not prepared. Call prepare_reference() first.",
                    "frame_id": self.frame_id,
                }
            prev_features = self.previous_current_features
            frame_id = self.frame_id

        try:
            current_features = self._extract_features(frame, prev_features)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Feature extraction crashed on frame %s", frame_id)
            return {
                "error": True,
                "error_component": "extraction",
                "message": "Feature extraction failed.",
                "frame_id": frame_id,
            }

        try:
            comparison = self._compare_features(current_features)
            policy = self._apply_missing_policy(comparison, current_features)
            component_scores = policy["scores"]
            feature_missing = policy["feature_missing"]

            continuity_score, _weights = self._calculate_continuity(component_scores)
            recorder_state = self._update_recorder(continuity_score)

            weakest = self._get_weakest_component(component_scores, feature_missing)
            feedback = self._get_feedback(weakest)

            status = self._resolve_status(continuity_score, recorder_state)
            recording = bool(recorder_state.get("recording", status == "RECORDING"))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Continuity computation crashed on frame %s", frame_id)
            return {
                "error": True,
                "error_component": "continuity",
                "message": "Continuity calculation failed.",
                "frame_id": frame_id,
            }

        elapsed_ms = (time.perf_counter() - start) * 1000.0

        with self._lock:
            self.processing_times.append(elapsed_ms)
            self.previous_current_features = current_features
            self.frame_id += 1
            self.last_continuity_score = continuity_score
            processing_fps = self._current_fps()

        payload: Dict[str, Any] = {
            "frame_id": frame_id,
            "continuity_score": round(continuity_score, 2),
            "status": status,
            "ready": status == "READY",
            "recording": recording,
            "components": {k: round(v, 2) for k, v in component_scores.items()},
            "feature_missing": feature_missing,
            "weakest_component": weakest,
            "feedback": feedback,
            "recorder": recorder_state,
            "active_features": {
                "pose": True,
                "motion": True,
                "face": True,
                "hand": False,
                "expression": False,
                "lighting": False,
                "background": False,
            },
            "processing_time_ms": round(elapsed_ms, 2),
            "processing_fps": round(processing_fps, 2),
        }

        try:
            payload["frame"] = self._generate_overlay(frame, payload)
        except Exception:  # noqa: BLE001
            logger.exception("Overlay generation failed on frame %s", frame_id)
            payload["frame"] = frame

        with self._lock:
            self.last_result = payload

        return payload

    # ------------------------------------------------------------------
    # Feature extraction (frame-level adapters)
    # ------------------------------------------------------------------

    def _extract_features(
        self, frame: np.ndarray, prev_features: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        features: Dict[str, Any] = {
            "pose": self._safe_extract("pose", self.pose, frame),
            "face": self._safe_extract("face", self.face, frame),
            "hand": self._safe_extract("hand", self.hand, frame),
            "background": self._safe_extract("background", self.background, frame),
        }

        features["expression"] = self._safe_extract_expression(frame, features.get("face"))

        prev_pose = (prev_features or {}).get("pose")
        features["motion"] = self._safe_motion(prev_pose, features.get("pose"))

        return features

    def _safe_extract(self, name: str, detector: Any, frame: np.ndarray) -> Any:
        try:
            return self._call_detector(detector, frame)
        except Exception as exc:  # noqa: BLE001
            logger.error("%s extraction unavailable this frame: %s", name, exc, exc_info=True)
            return None

    def _safe_extract_expression(self, frame: np.ndarray, face_feature: Any) -> Any:
        fn = getattr(self.expression, "process_frame", None)
        if callable(fn):
            try:
                result = fn(frame, face_feature)
            except TypeError:
                try:
                    result = fn(frame)
                except Exception as exc:  # noqa: BLE001
                    logger.error("Expression extraction unavailable this frame: %s", exc, exc_info=True)
                    return None
            except Exception as exc:  # noqa: BLE001
                logger.error("Expression extraction unavailable this frame: %s", exc, exc_info=True)
                return None
            return self._normalize_detector_output(result)

        try:
            return self._call_detector(self.expression, frame)
        except Exception as exc:  # noqa: BLE001
            logger.error("Expression extraction unavailable this frame: %s", exc, exc_info=True)
            return None

    def _safe_motion(self, prev_pose: Any, current_pose: Any) -> Any:
        if prev_pose is None or current_pose is None:
            return None
        try:
            pair_fn = getattr(self.motion, "update", None) or getattr(
                self.motion, "process_frame_pair", None
            )
            if callable(pair_fn):
                return pair_fn(prev_pose, current_pose)

            single_fn = getattr(self.motion, "process_frame", None)
            if callable(single_fn):
                return single_fn(current_pose)
        except Exception as exc:  # noqa: BLE001
            logger.error("Motion update failed this frame: %s", exc, exc_info=True)
        return None

    def _call_detector(
        self,
        detector: Any,
        frame: np.ndarray,
        method_names: Tuple[str, ...] = ("process_frame",),
    ) -> Any:
        """
        Call a detector against a single frame, tolerating detectors that
        were originally designed around ``process_video()``.

        Tries, in order: the preferred ``process_frame``, then any extra
        names supplied, then generic ``process``/``detect`` fallbacks.
        Normalizes ``(feature, annotated_frame)`` tuples down to the
        feature payload.
        """
        candidates = list(method_names)
        for extra in ("process", "detect"):
            if extra not in candidates:
                candidates.append(extra)

        last_exc: Optional[Exception] = None
        for name in candidates:
            fn = getattr(detector, name, None)
            if not callable(fn):
                continue
            try:
                result = fn(frame)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                continue
            return self._normalize_detector_output(result)

        if last_exc is not None:
            raise last_exc
        raise AttributeError(f"{detector.__class__.__name__} exposes none of {candidates}")

    @staticmethod
    def _normalize_detector_output(result: Any) -> Any:
        if isinstance(result, tuple) and len(result) == 2:
            # Detectors usually return (annotated_frame, dictionary)
            if isinstance(result[1], dict):
                return result[1]
            if isinstance(result[0], dict):
                return result[0]
            # Fallback to the second element if neither is a dict (unlikely)
            return result[1]
        return result

    # ------------------------------------------------------------------
    # Reference-sequence lookup
    # ------------------------------------------------------------------

    def _reference_length(self) -> int:
        lengths = [len(v) for v in self.reference.values() if isinstance(v, list)]
        return max(lengths) if lengths else 0

    def _select_reference_index(self) -> int:
        """
        Map the current realtime frame position onto the reference
        sequence, clamping so a longer/shorter camera session never
        indexes out of range (normalized timeline mapping).
        """
        ref_len = self._reference_length()
        if ref_len == 0:
            return 0
        return min(self.frame_id, ref_len - 1)

    def _reference_at(self, key: str, index: int) -> Any:
        seq = self.reference.get(key)
        if not seq:
            return None
        idx = min(max(index, 0), len(seq) - 1)
        return seq[idx]

    # ------------------------------------------------------------------
    # Comparison layer
    # ------------------------------------------------------------------

    def _compare_features(self, current_features: Dict[str, Any]) -> Dict[str, Any]:
        ref_index = self._select_reference_index()

        component_map = (
            ("pose", self.pose_similarity),
            ("motion", self.motion_similarity),
            ("face", self.face_similarity),
            ("hand", self.hand_similarity),
            ("background", self.background_similarity),
            ("expression", self.expression_similarity),
        )

        scores: Dict[str, Optional[float]] = {}
        for name, similarity_obj in component_map:
            reference_feature = self._reference_at(name, ref_index)
            current_feature = current_features.get(name)
            scores[name] = self._safe_compare(name, similarity_obj, reference_feature, current_feature)

        return {"scores": scores, "reference_index": ref_index}

    def _safe_compare(
        self,
        component: str,
        similarity_obj: Any,
        reference_feature: Any,
        current_feature: Any,
    ) -> Optional[float]:
        if reference_feature is None or current_feature is None:
            return None

        # Prefer the module's own compare() (and close variants) invoked
        # directly on in-memory feature payloads. This preserves the
        # existing similarity math whenever the module supports it.
        for method_name in ("compare_frame", "compare_window", "compare", "compare_profiles", "score", "similarity"):

            fn = getattr(similarity_obj, method_name, None)
            if not callable(fn):
                continue
            try:
                result = fn(reference_feature, current_feature)
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "%s.%s could not run on in-memory features (%s); trying next option.",
                    similarity_obj.__class__.__name__, method_name, exc,
                )
                continue
            score = self._coerce_score(result)
            if score is not None:
                return score

        # Fallback only: the similarity module is strictly file/profile
        # oriented and could not be invoked in-memory. This generic
        # numeric similarity keeps the realtime loop alive without
        # writing temporary files; it does not replace the module's math.
        logger.debug("%s: using generic in-memory similarity fallback.", component)
        return self._generic_numeric_similarity(reference_feature, current_feature)

    @staticmethod
    def _coerce_score(result: Any) -> Optional[float]:
        if isinstance(result, bool):
            return None
        if isinstance(result, (int, float)):
            return float(np.clip(result, 0.0, 100.0))
        if isinstance(result, dict):
            for key in ("score", "similarity", "continuity", "value"):
                val = result.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    return float(np.clip(val, 0.0, 100.0))
        return None

    @staticmethod
    def _generic_numeric_similarity(ref: Any, cur: Any) -> Optional[float]:
        """Fallback 0-100 similarity based on normalized vector distance."""
        ref_vec = ContinuityPipeline._flatten_numeric(ref)
        cur_vec = ContinuityPipeline._flatten_numeric(cur)
        if ref_vec is None or cur_vec is None or len(ref_vec) == 0 or len(cur_vec) == 0:
            return None
        n = min(len(ref_vec), len(cur_vec))
        ref_vec, cur_vec = ref_vec[:n], cur_vec[:n]
        denom = float(np.linalg.norm(ref_vec) + np.linalg.norm(cur_vec)) or 1.0
        distance = float(np.linalg.norm(ref_vec - cur_vec))
        similarity = 1.0 - (distance / denom)
        return float(np.clip(similarity * 100.0, 0.0, 100.0))

    @staticmethod
    def _flatten_numeric(payload: Any) -> Optional[np.ndarray]:
        try:
            if isinstance(payload, np.ndarray):
                return payload.astype(float).flatten()
            if isinstance(payload, dict):
                values: List[float] = []
                for v in payload.values():
                    flat = ContinuityPipeline._flatten_numeric(v)
                    if flat is not None:
                        values.extend(flat.tolist())
                return np.array(values, dtype=float) if values else None
            if isinstance(payload, (list, tuple)):
                values = []
                for v in payload:
                    flat = ContinuityPipeline._flatten_numeric(v)
                    if flat is not None:
                        values.extend(flat.tolist())
                return np.array(values, dtype=float) if values else None
            if isinstance(payload, (int, float)) and not isinstance(payload, bool):
                return np.array([float(payload)])
        except Exception:  # noqa: BLE001
            return None
        return None

    # ------------------------------------------------------------------
    # Missing-feature policy
    # ------------------------------------------------------------------

    def _apply_missing_policy(
        self, comparison: Dict[str, Any], current_features: Dict[str, Any]
    ) -> Dict[str, Any]:
        scores = comparison["scores"]

        pose_missing = current_features.get("pose") is None or scores.get("pose") is None
        motion_missing = current_features.get("motion") is None or scores.get("motion") is None
        face_missing = current_features.get("face") is None or scores.get("face") is None
        
        # Hand is missing if the feature is None OR if the hands array is empty
        cur_hand_obj = current_features.get("hand")
        hand_missing = cur_hand_obj is None or scores.get("hand") is None or len(cur_hand_obj.get("hands", [])) == 0

        expression_missing = (
            current_features.get("expression") is None or scores.get("expression") is None
        )
        background_missing = (
            current_features.get("background") is None or scores.get("background") is None
        )
        
        # Lighting is computed from brightness difference if background is present
        lighting_missing = background_missing
        lighting_score = 0.0
        
        if not background_missing:
            ref_idx = comparison.get("reference_index", 0)
            reference_background = self._reference_at("background", ref_idx)
            current_background = current_features.get("background")
            if reference_background and current_background:
                ref_b = reference_background.get("background", {}).get("brightness", 128)
                cur_b = current_background.get("background", {}).get("brightness", 128)
                lighting_score = 100.0 - (abs(ref_b - cur_b) / 255.0 * 100.0)

        # Explicit policy: missing features fall back to 0, never to 100.
        # (Face missing -> 0, hand missing -> 0, not silently perfect.)
        result_scores = {
            "pose": self._clamp(scores.get("pose"), pose_missing),
            "motion": self._clamp(scores.get("motion"), motion_missing),
            "face": self._clamp(scores.get("face"), face_missing),
            "hand": self._clamp(scores.get("hand"), hand_missing),
            "expression": self._clamp(scores.get("expression"), expression_missing),
            "lighting": self._clamp(lighting_score, lighting_missing),
            "background": self._clamp(scores.get("background"), background_missing),
        }

        feature_missing = {
            "pose": pose_missing,
            "motion": motion_missing,
            "face": face_missing,
            "hand": hand_missing,
            "expression": expression_missing,
            "lighting": lighting_missing,
            "background": background_missing,
        }

        return {"scores": result_scores, "feature_missing": feature_missing}

    @staticmethod
    def _clamp(value: Optional[float], missing: bool) -> float:
        if missing or value is None:
            return 0.0
        return float(np.clip(value, 0.0, 100.0))

    # ------------------------------------------------------------------
    # Continuity scoring
    # ------------------------------------------------------------------

    def _calculate_continuity(self, component_scores: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
        weights = self._get_weights()
        calc_fn = getattr(self.continuity, "calculate", None)

        if callable(calc_fn):
            # 1) calculate(scores_dict)
            try:
                result = calc_fn(component_scores)
                score = self._coerce_score(result)
                if score is not None:
                    return score, weights
            except TypeError:
                pass
            except Exception as exc:  # noqa: BLE001
                logger.debug("ContinuityScorer.calculate(dict) failed: %s", exc)

            # 2) calculate(**scores) for scorers with named component args
            try:
                result = calc_fn(**component_scores)
                score = self._coerce_score(result)
                if score is not None:
                    return score, weights
            except TypeError:
                pass
            except Exception as exc:  # noqa: BLE001
                logger.debug("ContinuityScorer.calculate(**scores) failed: %s", exc)

            # 3) set_scores/update(scores) then calculate()
            setter = getattr(self.continuity, "set_scores", None) or getattr(
                self.continuity, "update", None
            )
            if callable(setter):
                try:
                    setter(component_scores)
                    result = calc_fn()
                    score = self._coerce_score(result)
                    if score is not None:
                        return score, weights
                except Exception as exc:  # noqa: BLE001
                    logger.debug("ContinuityScorer setter+calculate() failed: %s", exc)

        total_weight = sum(ACTIVE_WEIGHTS.values()) or 1.0
        weighted_sum = sum(component_scores.get(k, 0.0) * w for k, w in ACTIVE_WEIGHTS.items())
        return float(np.clip(weighted_sum / total_weight, 0.0, 100.0)), ACTIVE_WEIGHTS

    def _get_weights(self) -> Dict[str, float]:
        return ACTIVE_WEIGHTS

    # ------------------------------------------------------------------
    # Weakest component / feedback / status
    # ------------------------------------------------------------------

    def _get_weakest_component(
        self, scores: Dict[str, float], feature_missing: Dict[str, bool]
    ) -> str:
        valid_active = {
            k: scores.get(k, 0.0)
            for k in ACTIVE_FEATURES
            if not feature_missing.get(k)
        }
        pool = valid_active if valid_active else {k: scores.get(k, 0.0) for k in ACTIVE_FEATURES}
        return min(pool, key=lambda k: pool[k])

    def _get_feedback(self, component: str) -> str:
        return FEEDBACK_MESSAGES.get(component, "Adjust to better match the reference.")

    def _get_status(self, continuity_score: float) -> str:
        if continuity_score < 70.0:
            return "ALIGNING"
        if continuity_score < self.ready_threshold:
            return "ALMOST_READY"
        return "READY"

    def _resolve_status(self, continuity_score: float, recorder_state: Dict[str, Any]) -> str:
        """AutoRecorder remains authoritative for countdown/recording/completed."""
        state = str(recorder_state.get("state", "")).upper()
        if state in RECORDER_DRIVEN_STATES:
            return state
        return self._get_status(continuity_score)

    # ------------------------------------------------------------------
    # Auto recorder
    # ------------------------------------------------------------------

    def _update_recorder(self, continuity_score: float) -> Dict[str, Any]:
        try:
            self.recorder.update(continuity_score)
        except Exception as exc:  # noqa: BLE001
            logger.error("AutoRecorder.update failed: %s", exc)
            return {"error": True, "message": "Recorder update failed."}

        for getter_name in ("get_state", "state", "to_dict", "status"):
            attr = getattr(self.recorder, getter_name, None)
            if callable(attr):
                try:
                    state = attr()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("AutoRecorder.%s() failed: %s", getter_name, exc)
                    continue
                if isinstance(state, dict):
                    return state
            elif isinstance(attr, dict):
                return attr
        return {}

    # ------------------------------------------------------------------
    # Overlay
    # ------------------------------------------------------------------

    def _generate_overlay(self, frame: np.ndarray, payload: Dict[str, Any]) -> np.ndarray:
        gen_fn = getattr(self.overlay, "generate_frame", None)
        if callable(gen_fn):
            try:
                annotated = gen_fn(frame, payload)
                if annotated is not None:
                    return annotated
            except Exception as exc:  # noqa: BLE001
                logger.debug("OverlayGenerator.generate_frame failed: %s", exc)

        return self._draw_minimal_overlay(frame, payload)

    @staticmethod
    def _draw_minimal_overlay(frame: np.ndarray, payload: Dict[str, Any]) -> np.ndarray:
        """Minimal in-memory adapter used only if OverlayGenerator has no
        per-frame API. Draws directly onto the received frame (no copy)."""
        annotated = frame
        font = cv2.FONT_HERSHEY_SIMPLEX

        score = payload.get("continuity_score", 0.0)
        status = payload.get("status", "")
        recorder = payload.get("recorder", {}) or {}
        components = payload.get("components", {}) or {}

        cv2.putText(annotated, f"CONTINUITY {score:.1f}%", (20, 30), font, 0.8, (0, 255, 0), 2)
        cv2.putText(annotated, status, (20, 60), font, 0.8, (0, 255, 255), 2)

        y = 90
        for label, key in (("Pose", "pose"), ("Motion", "motion"), ("Face", "face"), ("Hands", "hand")):
            comp_score = components.get(key)
            if comp_score is not None:
                cv2.putText(annotated, f"{label} {comp_score:.0f}%", (20, y), font, 0.6, (255, 255, 255), 1)
                y += 25

        if status == "COUNTDOWN":
            countdown = recorder.get("countdown", "")
            cv2.putText(annotated, str(countdown), (20, y + 20), font, 1.2, (0, 0, 255), 2)
        elif status == "RECORDING":
            elapsed = recorder.get("elapsed", recorder.get("duration", 0))
            cv2.putText(annotated, f"REC {elapsed}", (20, y + 20), font, 0.8, (0, 0, 255), 2)
        else:
            feedback = payload.get("feedback")
            if feedback:
                cv2.putText(annotated, str(feedback), (20, y + 20), font, 0.6, (200, 200, 0), 1)

        return annotated

    # ------------------------------------------------------------------
    # Performance tracking
    # ------------------------------------------------------------------

    def _current_fps(self) -> float:
        if not self.processing_times:
            return 0.0
        avg_ms = sum(self.processing_times) / len(self.processing_times)
        return 1000.0 / avg_ms if avg_ms > 0 else 0.0

    # ------------------------------------------------------------------
    # Public status / lifecycle API
    # ------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            last = self.last_result or {}
            state = last.get("status")
            if state is None:
                state = "WAITING" if self.reference_ready else "IDLE"
            return {
                "reference_ready": self.reference_ready,
                "frame_id": self.frame_id,
                "continuity_score": round(self.last_continuity_score, 2),
                "state": state,
                "recording": bool(last.get("recording", False)),
                "processing_fps": round(self._current_fps(), 2),
            }

    def reset(self) -> None:
        """Reset frame counter, motion state, and recorder state. Models
        and the prepared reference are NOT reloaded/cleared."""
        with self._lock:
            self.frame_id = 0
            self.previous_current_features = {}
            self.last_result = None
            self.last_continuity_score = 0.0
            self.processing_times.clear()

        for obj in (self.motion, self.recorder):
            for method_name in ("reset", "clear"):
                fn = getattr(obj, method_name, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("%s.%s failed: %s", obj.__class__.__name__, method_name, exc)
                    break

        logger.info("ContinuityPipeline realtime state reset (models retained).")

    def release(self) -> None:
        """Release detector/overlay/recorder resources. Does not touch
        the camera (owned by app.py/camera.py) or terminate Flask."""
        for obj in (
            self.pose, self.face, self.hand, self.background,
            self.motion, self.expression, self.overlay, self.recorder,
        ):
            for method_name in ("release", "close"):
                fn = getattr(obj, method_name, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("%s.%s failed: %s", obj.__class__.__name__, method_name, exc)
                    break

        with self._lock:
            self.reference = {k: None for k in self.reference}
            self.reference_ready = False

        logger.info("ContinuityPipeline resources released.")

    # ------------------------------------------------------------------
    # Backward-compatible offline entry point
    # ------------------------------------------------------------------

    def run(self, previous_video: str, current_video: str) -> Dict[str, Any]:
        """
        Backward-compatible offline API for existing callers (e.g.
        app.py). Internally delegates to ``prepare_reference`` +
        repeated ``process_frame`` calls, so offline and realtime paths
        share identical scoring logic. Returns the payload from the
        final processed frame of ``current_video``.
        """
        logger.info("Running compatibility offline pipeline: %s -> %s", previous_video, current_video)

        self.prepare_reference(previous_video)
        self.reset()

        cap = cv2.VideoCapture(current_video)
        if not cap.isOpened():
            raise ValueError(f"Could not open current video: {current_video}")

        last_payload: Dict[str, Any] = {}
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                last_payload = self.process_frame(frame)
        finally:
            cap.release()

        return last_payload