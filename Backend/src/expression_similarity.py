"""
expression_similarity.py

Continuity detection module that scores how similar a "current" facial
expression is to a "reference" expression.

Prefers comparing MediaPipe FaceLandmarker blendshape (action-unit) score
vectors when available, and falls back to discrete emotion-label +
confidence comparison otherwise.

Supports two usage modes:

1. Offline batch comparison of two previously-generated JSON profiles
   via ``ExpressionSimilarity.compare()``.

2. Realtime, per-frame comparison against a cached in-RAM reference
   expression via ``ExpressionSimilarity.compare_frame()``. This method
   performs no file I/O and is safe to call continuously from a webcam
   loop.

Both modes share the same scoring logic so there is a single source of
truth for how similarity is computed.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


class ExpressionSimilarity:
    """Computes similarity between a reference and a current facial expression.

    An "expression" is a dictionary shaped like:

        {
            "emotion": "Happy",
            "confidence": 0.91,
            "blendshapes": {              # optional
                "mouthSmileLeft": 0.82,
                "mouthSmileRight": 0.79,
                ...
            }
        }

    ``blendshapes`` is optional. When present on both the reference and
    current expression, blendshape vector comparison drives most of the
    score. When absent, comparison falls back to emotion label + confidence.
    """

    #: Weighting of blendshape similarity vs. emotion consistency when
    #: blendshape data is available on both sides.
    BLENDSHAPE_WEIGHT: float = 0.70
    EMOTION_WEIGHT: float = 0.30

    #: Weighting inside blendshape_similarity itself (cosine vs euclidean).
    COSINE_WEIGHT: float = 0.6
    EUCLIDEAN_WEIGHT: float = 0.4

    #: Below this confidence value, feedback flags the expression as unclear.
    LOW_CONFIDENCE_THRESHOLD: float = 0.4

    #: Similarity at/above this threshold is reported as a plain match.
    FEEDBACK_HIGH_THRESHOLD: float = 85.0

    #: Small, configurable table of related-emotion similarity scores.
    #: Keys are sorted lowercase emotion-name tuples so lookup is symmetric.
    EMOTION_SIMILARITY_MATRIX: Dict[Tuple[str, str], float] = {
        tuple(sorted(("happy", "neutral"))): 75.0,
        tuple(sorted(("surprise", "fear"))): 65.0,
        tuple(sorted(("sad", "neutral"))): 70.0,
        tuple(sorted(("angry", "disgust"))): 70.0,
    }

    #: Fallback score for emotion pairs not listed in the matrix above.
    DEFAULT_EMOTION_SIMILARITY: float = 30.0

    #: Specific feedback copy for common reference -> current transitions.
    #: Keys are (reference_emotion_lower, current_emotion_lower).
    FEEDBACK_TRANSITIONS: Dict[Tuple[str, str], str] = {
        ("happy", "neutral"): "Match the previous smile.",
        ("neutral", "happy"): "Relax your facial expression.",
        ("sad", "happy"): "Match the previous facial expression.",
        ("angry", "neutral"): "Match the previous facial expression.",
    }

    def __init__(self, smoothing_alpha: Optional[float] = 0.35) -> None:
        """Initialize the comparator.

        Args:
            smoothing_alpha: Exponential smoothing factor in (0, 1] applied
                by ``smooth_score()``. Pass ``None`` or ``0`` to disable
                temporal smoothing entirely.
        """
        self._smoothing_alpha: Optional[float] = smoothing_alpha
        self._smoothing_enabled: bool = bool(smoothing_alpha) and smoothing_alpha > 0
        self._last_score: Optional[float] = None

    # ------------------------------------------------------------------
    # Blendshape extraction
    # ------------------------------------------------------------------
    def extract_blendshapes(
        self, expression: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, float]]:
        """Extract and sanitize a blendshape score dict from an expression.

        Args:
            expression: An expression dict, possibly containing a
                "blendshapes" key.

        Returns:
            A dict of blendshape_name -> float score with NaN/Inf values
            replaced by 0.0, or ``None`` if no usable blendshape data is
            present.
        """
        try:
            if not expression or not isinstance(expression, dict):
                return None

            blendshapes = expression.get("blendshapes")
            if not blendshapes or not isinstance(blendshapes, dict):
                return None

            cleaned: Dict[str, float] = {}
            for name, value in blendshapes.items():
                try:
                    score = float(value)
                    if not np.isfinite(score):
                        score = 0.0
                except (TypeError, ValueError):
                    score = 0.0
                cleaned[name] = score

            return cleaned if cleaned else None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Sub-scores
    # ------------------------------------------------------------------
    def calculate_blendshape_similarity(
        self,
        reference_blendshapes: Dict[str, float],
        current_blendshapes: Dict[str, float],
    ) -> float:
        """Compare two blendshape vectors using cosine + normalized Euclidean.

        Args:
            reference_blendshapes: Sanitized reference blendshape dict.
            current_blendshapes: Sanitized current blendshape dict.

        Returns:
            Combined similarity in [0, 100]. Only blendshape names common
            to both dicts are used.
        """
        try:
            common_keys = sorted(
                set(reference_blendshapes.keys()) & set(current_blendshapes.keys())
            )
            if not common_keys:
                return 0.0

            ref_vec = np.array(
                [reference_blendshapes[k] for k in common_keys], dtype=np.float64
            )
            cur_vec = np.array(
                [current_blendshapes[k] for k in common_keys], dtype=np.float64
            )

            # Safety net: blendshape scores should already be sanitized by
            # extract_blendshapes(), but guard again defensively.
            ref_vec = np.nan_to_num(ref_vec, nan=0.0, posinf=1.0, neginf=0.0)
            cur_vec = np.nan_to_num(cur_vec, nan=0.0, posinf=1.0, neginf=0.0)

            # Blendshape scores fall approximately within 0.0 -> 1.0.
            ref_vec = np.clip(ref_vec, 0.0, 1.0)
            cur_vec = np.clip(cur_vec, 0.0, 1.0)

            ref_norm = float(np.linalg.norm(ref_vec))
            cur_norm = float(np.linalg.norm(cur_vec))

            if ref_norm == 0.0 and cur_norm == 0.0:
                cosine_score = 1.0
            elif ref_norm == 0.0 or cur_norm == 0.0:
                cosine_score = 0.0
            else:
                cosine_similarity = float(
                    np.dot(ref_vec, cur_vec) / (ref_norm * cur_norm)
                )
                cosine_similarity = max(-1.0, min(1.0, cosine_similarity))
                # Map cosine similarity from [-1, 1] into a [0, 1] score.
                cosine_score = (cosine_similarity + 1.0) / 2.0

            dimensions = len(common_keys)
            euclidean_distance = float(np.linalg.norm(ref_vec - cur_vec))
            # Maximum possible distance given values clipped to [0, 1].
            max_distance = float(np.sqrt(dimensions)) if dimensions > 0 else 0.0
            if max_distance > 0.0:
                euclidean_score = 1.0 - (euclidean_distance / max_distance)
            else:
                euclidean_score = 1.0
            euclidean_score = max(0.0, min(1.0, euclidean_score))

            blendshape_similarity = (
                self.COSINE_WEIGHT * cosine_score
                + self.EUCLIDEAN_WEIGHT * euclidean_score
            ) * 100.0

            return float(max(0.0, min(100.0, blendshape_similarity)))
        except Exception:
            return 0.0

    def calculate_emotion_similarity(
        self, reference_emotion: Optional[str], current_emotion: Optional[str]
    ) -> float:
        """Score how consistent two emotion labels are, using a small matrix
        of related-emotion scores for partial credit.

        Args:
            reference_emotion: Reference emotion label.
            current_emotion: Current emotion label.

        Returns:
            A score in [0, 100]. 100 for an exact match, a matrix-defined
            partial score for related emotions, and a low default score
            for unrelated emotions.
        """
        try:
            if not reference_emotion or not current_emotion:
                return 0.0

            ref_e = str(reference_emotion).strip().lower()
            cur_e = str(current_emotion).strip().lower()

            if ref_e == cur_e:
                return 100.0

            key = tuple(sorted((ref_e, cur_e)))
            return float(
                self.EMOTION_SIMILARITY_MATRIX.get(key, self.DEFAULT_EMOTION_SIMILARITY)
            )
        except Exception:
            return 0.0

    def calculate_confidence(
        self, reference_confidence: Any, current_confidence: Any
    ) -> float:
        """Turn a pair of confidence values into a bounded scaling factor.

        The factor is floored at 0.5 so that low or missing confidence can
        never zero out an otherwise perfectly matching expression -- it can
        only pull the score down by up to half.

        Args:
            reference_confidence: Reference detection confidence (0-1).
            current_confidence: Current detection confidence (0-1).

        Returns:
            A factor in [0.5, 1.0].
        """
        try:
            ref_c = float(reference_confidence) if reference_confidence is not None else 0.0
            cur_c = float(current_confidence) if current_confidence is not None else 0.0

            ref_c = 0.0 if not np.isfinite(ref_c) else max(0.0, min(1.0, ref_c))
            cur_c = 0.0 if not np.isfinite(cur_c) else max(0.0, min(1.0, cur_c))

            average_confidence = (ref_c + cur_c) / 2.0
            return float(0.5 + 0.5 * average_confidence)
        except Exception:
            return 0.5

    # ------------------------------------------------------------------
    # Feedback
    # ------------------------------------------------------------------
    def generate_feedback(
        self,
        reference_emotion: Optional[str],
        current_emotion: Optional[str],
        similarity: float,
        low_confidence: bool = False,
    ) -> str:
        """Produce a short, human-readable feedback string.

        Args:
            reference_emotion: Reference emotion label, if any.
            current_emotion: Current emotion label, if any.
            similarity: Final similarity score (0-100).
            low_confidence: Whether either side had low detection confidence.

        Returns:
            A feedback sentence.
        """
        if not reference_emotion:
            return "Reference expression unavailable."
        if not current_emotion:
            return "Face expression not detected."
        if low_confidence:
            return "Face expression is unclear."
        if similarity >= self.FEEDBACK_HIGH_THRESHOLD:
            return "Expression matches."

        ref_e = str(reference_emotion).strip().lower()
        cur_e = str(current_emotion).strip().lower()

        specific = self.FEEDBACK_TRANSITIONS.get((ref_e, cur_e))
        if specific:
            return specific

        return "Match the previous facial expression."

    # ------------------------------------------------------------------
    # Temporal smoothing
    # ------------------------------------------------------------------
    def smooth_score(self, current_score: float) -> float:
        """Apply exponential smoothing to reduce frame-to-frame jitter.

        No-op when smoothing is disabled (``smoothing_alpha`` was ``None``
        or ``0`` at construction time).

        Args:
            current_score: The raw similarity score for this frame.

        Returns:
            The smoothed score, or ``current_score`` unchanged if smoothing
            is disabled.
        """
        if not self._smoothing_enabled or self._smoothing_alpha is None:
            return current_score

        if self._last_score is None:
            self._last_score = current_score
            return current_score

        alpha = self._smoothing_alpha
        smoothed = alpha * current_score + (1.0 - alpha) * self._last_score
        self._last_score = smoothed
        return smoothed

    def reset_smoothing(self) -> None:
        """Clear smoothing state, e.g. when starting a new reference/session."""
        self._last_score = None

    def _unavailable_result(self, feedback: str) -> Dict[str, Any]:
        """Standard fallback result shape for missing/invalid input."""
        return {
            "similarity": 0,
            "reference_emotion": None,
            "current_emotion": None,
            "emotion_match": False,
            "expression_distance": None,
            "feedback": feedback,
        }

    # ------------------------------------------------------------------
    # Realtime API
    # ------------------------------------------------------------------
    def compare_frame(
        self,
        reference_expression: Optional[Dict[str, Any]],
        current_expression: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Compare a single current expression against the cached reference.

        This is the realtime entry point. It performs no file I/O and never
        raises.

        Args:
            reference_expression: The cached reference expression dict.
            current_expression: The current frame's expression dict, as
                produced by ``ExpressionDetector.process_frame()``.

        Returns:
            A dictionary with "similarity", "reference_emotion",
            "current_emotion", "emotion_match", "expression_distance", and
            "feedback". Includes "blendshape_similarity" when blendshape
            data was available on both sides.
        """
        try:
            if not reference_expression or not isinstance(reference_expression, dict):
                return self._unavailable_result("Reference expression unavailable.")
            if not current_expression or not isinstance(current_expression, dict):
                return self._unavailable_result("Face expression not detected.")
                
            if "people" in reference_expression:
                people = reference_expression.get("people", [])
                reference_expression = self._person_to_expression(people[0]) if people else {}
            
            if "people" in current_expression:
                people = current_expression.get("people", [])
                current_expression = self._person_to_expression(people[0]) if people else {}

            if not reference_expression or not current_expression:
                return self._unavailable_result("Face expression not detected.")

            reference_emotion = reference_expression.get("emotion")
            current_emotion = current_expression.get("emotion")

            reference_confidence = reference_expression.get("confidence", 0.0)
            current_confidence = current_expression.get("confidence", 0.0)

            reference_blendshapes = self.extract_blendshapes(reference_expression)
            current_blendshapes = self.extract_blendshapes(current_expression)

            emotion_match = bool(
                reference_emotion
                and current_emotion
                and str(reference_emotion).strip().lower()
                == str(current_emotion).strip().lower()
            )

            confidence_factor = self.calculate_confidence(
                reference_confidence, current_confidence
            )
            emotion_consistency = self.calculate_emotion_similarity(
                reference_emotion, current_emotion
            )

            blendshape_similarity: Optional[float] = None

            if reference_blendshapes and current_blendshapes:
                blendshape_similarity = self.calculate_blendshape_similarity(
                    reference_blendshapes, current_blendshapes
                )
                raw_score = (
                    blendshape_similarity * self.BLENDSHAPE_WEIGHT
                    + emotion_consistency * self.EMOTION_WEIGHT
                )
            else:
                raw_score = emotion_consistency

            similarity = raw_score * confidence_factor
            similarity = float(max(0.0, min(100.0, similarity)))

            if self._smoothing_enabled:
                similarity = self.smooth_score(similarity)
                similarity = float(max(0.0, min(100.0, similarity)))

            expression_distance = round(max(0.0, 1.0 - similarity / 100.0), 4)

            try:
                ref_conf_val = float(reference_confidence)
            except (TypeError, ValueError):
                ref_conf_val = 0.0
            try:
                cur_conf_val = float(current_confidence)
            except (TypeError, ValueError):
                cur_conf_val = 0.0

            low_confidence = (
                not np.isfinite(ref_conf_val)
                or not np.isfinite(cur_conf_val)
                or ref_conf_val < self.LOW_CONFIDENCE_THRESHOLD
                or cur_conf_val < self.LOW_CONFIDENCE_THRESHOLD
            )

            feedback = self.generate_feedback(
                reference_emotion, current_emotion, similarity, low_confidence
            )

            result: Dict[str, Any] = {
                "similarity": round(similarity, 2),
                "reference_emotion": reference_emotion,
                "current_emotion": current_emotion,
                "emotion_match": emotion_match,
                "expression_distance": expression_distance,
                "feedback": feedback,
            }

            if blendshape_similarity is not None:
                result["blendshape_similarity"] = round(blendshape_similarity, 2)

            return result
        except Exception:
            return self._unavailable_result("Face expression not detected.")

    # ------------------------------------------------------------------
    # Drawing / visualization
    # ------------------------------------------------------------------
    def draw_overlay(
        self,
        frame: np.ndarray,
        reference_expression: Optional[Dict[str, Any]],
        current_expression: Optional[Dict[str, Any]],
        result: Optional[Dict[str, Any]],
    ) -> np.ndarray:
        """Draw reference/current emotion labels and similarity onto a frame.

        Performs no detection; purely a visualization helper.

        Args:
            frame: BGR image to annotate. Not mutated; a copy is returned.
            reference_expression: Reference expression dict.
            current_expression: Current expression dict.
            result: The dict returned by ``compare_frame()``.

        Returns:
            An annotated copy of ``frame``, or the original ``frame`` if
            annotation fails.
        """
        try:
            if frame is None:
                return frame

            annotated = frame.copy()

            reference_emotion = (
                (reference_expression or {}).get("emotion") or "N/A"
            )
            current_emotion = (
                (current_expression or {}).get("emotion") or "N/A"
            )
            similarity = (result or {}).get("similarity", 0) or 0

            lines = [
                f"Reference Expression: {reference_emotion}",
                f"Current Expression: {current_emotion}",
                f"Similarity: {float(similarity):.1f}%",
            ]

            x, y = 10, 30
            for line in lines:
                cv2.putText(
                    annotated,
                    line,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    annotated,
                    line,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
                y += 28

            return annotated
        except Exception:
            return frame

    # ------------------------------------------------------------------
    # Offline API (backward compatible)
    # ------------------------------------------------------------------
    def _person_to_expression(
        self, person: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Convert a raw "people[i]" JSON entry into an expression dict."""
        if not person or not isinstance(person, dict):
            return None

        expression: Dict[str, Any] = {
            "emotion": person.get("emotion"),
            "confidence": person.get("confidence", 0.0),
        }

        blendshapes = person.get("blendshapes")
        if isinstance(blendshapes, dict) and blendshapes:
            expression["blendshapes"] = blendshapes

        return expression

    def compare(
        self,
        previous_json: str,
        current_json: str,
        output_folder: str = "output",
    ) -> Dict[str, Any]:
        """Compare two offline expression profiles (JSON files) frame-by-frame.

        Internally reuses ``compare_frame()`` for each frame pair so the
        scoring logic is never duplicated between offline and realtime paths.

        Args:
            previous_json: Path to the previous/reference profile JSON.
            current_json: Path to the current profile JSON.
            output_folder: Root folder under which
                "similarity/expression_similarity.json" is written.

        Returns:
            The aggregated similarity result dictionary. Never raises.
        """
        try:
            with open(previous_json) as f:
                previous = json.load(f)
            with open(current_json) as f:
                current = json.load(f)
        except Exception:
            result = {
                "similarity": 0,
                "frames_compared": 0,
                "emotion_match_rate": 0.0,
                "feedback": "Reference expression unavailable.",
            }
            self._write_output(result, output_folder)
            return result

        previous_frames: List[Dict[str, Any]] = previous.get("frames", [])
        current_frames: List[Dict[str, Any]] = current.get("frames", [])
        total_frames = min(len(previous_frames), len(current_frames))

        similarities: List[float] = []
        emotion_matches: List[int] = []
        last_feedback = "Face expression not detected."

        # Reset smoothing so offline aggregation isn't biased by any prior
        # realtime session's smoothing state.
        self.reset_smoothing()

        for frame_id in range(total_frames):
            previous_frame = previous_frames[frame_id]
            current_frame = current_frames[frame_id]

            previous_people = (
                previous_frame.get("people", [])
                if isinstance(previous_frame, dict)
                else []
            )
            current_people = (
                current_frame.get("people", [])
                if isinstance(current_frame, dict)
                else []
            )

            if not previous_people or not current_people:
                continue

            reference_expression = self._person_to_expression(previous_people[0])
            current_expression = self._person_to_expression(current_people[0])

            frame_result = self.compare_frame(reference_expression, current_expression)

            similarities.append(frame_result.get("similarity", 0))
            emotion_matches.append(1 if frame_result.get("emotion_match") else 0)
            last_feedback = frame_result.get("feedback", last_feedback)

        frames_compared = len(similarities)
        overall = float(np.mean(similarities)) if similarities else 0.0
        emotion_match_rate = float(np.mean(emotion_matches)) if emotion_matches else 0.0

        result = {
            "similarity": round(overall, 2),
            "frames_compared": frames_compared,
            "emotion_match_rate": round(emotion_match_rate, 2),
            "feedback": last_feedback if frames_compared > 0 else "Face expression not detected.",
        }

        self._write_output(result, output_folder)

        print()
        print(f"Expression Similarity : {overall:.2f}%")

        return result

    def _write_output(self, result: Dict[str, Any], output_folder: str) -> None:
        """Write the offline comparison result to
        ``<output_folder>/similarity/expression_similarity.json``.
        """
        try:
            out_dir = os.path.join(output_folder, "similarity")
            os.makedirs(out_dir, exist_ok=True)
            output_path = os.path.join(out_dir, "expression_similarity.json")
            with open(output_path, "w") as f:
                json.dump(result, f, indent=4)
        except Exception:
            # Writing the debug artifact must never crash the pipeline.
            pass