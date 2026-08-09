import os
import json
import math
import threading


class ContinuityScorer:
    """
    Realtime-first continuity scoring engine.

    Responsibilities (ONLY):
        - Sanitize / clamp per-component similarity scores
        - Calculate a weighted continuity score
        - Apply optional exponential smoothing across frames
        - Classify status / quality
        - Identify the weakest component
        - Generate human-readable feedback

    NOT responsible for:
        camera capture, video recording, WebSockets, OpenCV,
        MediaPipe, pose/face/hand detection, overlay rendering,
        or stability/frame-counting logic (that belongs to
        AutoRecorder).
    """

    DEFAULT_WEIGHTS = {
        "pose": 0.30 / 0.70,
        "motion": 0.25 / 0.70,
        "face": 0.15 / 0.70,
    }



    READY_THRESHOLD = 85.0

    # (filename, json_key) for each module's offline similarity output
    MODULE_FILES = {
        "pose": ("pose_similarity.json", "similarity"),
        "motion": ("motion_similarity.json", "overall_motion_similarity"),
        "face": ("face_similarity.json", "similarity"),
        "expression": ("expression_similarity.json", "similarity"),
        "hand": ("hand_similarity.json", "similarity"),
        "lighting": ("lighting_similarity.json", "similarity"),
        "background": ("background_similarity.json", "similarity"),
    }

    FEEDBACK = {
        "pose": "Adjust your body posture.",
        "motion": "Match the previous body movement.",
        "face": "Match your face position.",
        "expression": "Match the previous facial expression.",
        "hand": "Adjust your hand position.",
        "lighting": "Match the previous lighting.",
        "background": "Camera framing changed.",
    }

    EXCELLENT_FEEDBACK = "Excellent continuity."
    GOOD_OVERALL_FEEDBACK = "Continuity is good."
    UNAVAILABLE_FEEDBACK = "Continuity data unavailable."

    def __init__(
        self,
        weights=None,
        smoothing_alpha=0.25,
        ready_threshold=95.0,
    ):
        self.weights = dict(weights) if weights else dict(self.DEFAULT_WEIGHTS)
        self.validate_weights()

        self.smoothing_alpha = smoothing_alpha
        self.ready_threshold = ready_threshold

        # Minimal realtime state: only the previous smoothed score.
        # No frame history, no images, no video frames are stored.
        self._previous_smoothed_score = None
        self._state_lock = threading.Lock()

    # -----------------------------------------------------------
    # Validation
    # -----------------------------------------------------------

    def validate_weights(self):
        total = sum(self.weights.values())

        if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"ContinuityScorer weights must sum to 1.0, got {total:.6f}"
            )

        return True

    # -----------------------------------------------------------
    # Sanitization / Clamping
    # -----------------------------------------------------------

    def sanitize_score(self, value):
        """Safely clamp a single score into the 0..100 range.

        Handles None, NaN, Infinity, negative values, values > 100,
        and non-numeric garbage without ever raising.
        """
        try:
            value = float(value)
        except (TypeError, ValueError):
            return 0.0

        if math.isnan(value) or math.isinf(value):
            return 0.0

        if value < 0:
            return 0.0

        if value > 100:
            return 100.0

        return value

    def sanitize_scores(self, scores):
        """Return a clean dict with every known component present.

        Missing components default to 0.0 so they remain visible
        (and penalize the weighted average) rather than being
        silently skipped.
        """
        scores = scores or {}

        return {
            component: self.sanitize_score(scores.get(component))
            for component in self.weights
        }

    # -----------------------------------------------------------
    # Scoring
    # -----------------------------------------------------------

    def calculate_weighted_score(self, scores):
        total = 0.0

        for component, weight in self.weights.items():
            total += scores.get(component, 0.0) * weight

        return self.sanitize_score(total)

    def smooth_score(self, score):
        """Exponential smoothing over the previous smoothed score.

        smoothed = alpha * current + (1 - alpha) * previous

        If smoothing_alpha is None, smoothing is disabled and the
        raw score is returned (and stored) unchanged.
        """
        if self.smoothing_alpha is None:
            with self._state_lock:
                self._previous_smoothed_score = score
            return score

        with self._state_lock:
            previous = self._previous_smoothed_score

            if previous is None:
                smoothed = score
            else:
                smoothed = (
                    self.smoothing_alpha * score
                    + (1 - self.smoothing_alpha) * previous
                )

            self._previous_smoothed_score = smoothed

        return self.sanitize_score(smoothed)

    # -----------------------------------------------------------
    # Classification
    # -----------------------------------------------------------

    def get_status(self, score):
        if score >= 98:
            return "EXCELLENT"
        elif score >= 95:
            return "READY"
        elif score >= 90:
            return "ALMOST_READY"
        else:
            return "NEEDS_ADJUSTMENT"

    def get_quality(self, score):
        if score >= 98:
            return "Excellent"
        elif score >= 95:
            return "Very Good"
        elif score >= 90:
            return "Good"
        else:
            return "Poor"

    def is_ready(self, score):
        return score >= self.ready_threshold

    def get_weakest_component(self, scores):
        component = min(scores, key=scores.get)
        return component, scores[component]

    # -----------------------------------------------------------
    # Feedback
    # -----------------------------------------------------------

    def generate_feedback(self, score, weakest_component):
        if score >= 98:
            return self.EXCELLENT_FEEDBACK

        # Smart feedback: don't always surface the weakest
        # component -- once things are generally good, say so.
        if score >= 95:
            return self.GOOD_OVERALL_FEEDBACK

        return self.FEEDBACK.get(weakest_component, self.GOOD_OVERALL_FEEDBACK)

    # -----------------------------------------------------------
    # Realtime API
    # -----------------------------------------------------------

    def calculate_realtime(self, scores):
        """Compute a continuity result for a single camera frame.

        Pure in-memory computation: no file I/O, safe to call once
        per frame.
        """
        raw_scores = scores or {}

        if not any(component in raw_scores for component in self.weights):
            empty_scores = {component: 0.0 for component in self.weights}
            return {
                "continuity_score": 0.0,
                "status": self.get_status(0.0),
                "quality": self.get_quality(0.0),
                "ready": False,
                "weakest_component": "pose",
                "weakest_score": 0.0,
                "feedback": self.UNAVAILABLE_FEEDBACK,
                "scores": empty_scores,
            }

        clean_scores = self.sanitize_scores(raw_scores)

        weighted_score = self.calculate_weighted_score(clean_scores)
        smoothed_score = self.smooth_score(weighted_score)
        smoothed_score = round(smoothed_score, 2)

        status = self.get_status(smoothed_score)
        quality = self.get_quality(smoothed_score)
        ready = self.is_ready(smoothed_score)

        weakest_component, weakest_score = self.get_weakest_component(clean_scores)

        feedback = self.generate_feedback(smoothed_score, weakest_component)

        return {
            "continuity_score": smoothed_score,
            "status": status,
            "quality": quality,
            "ready": ready,
            "weakest_component": weakest_component,
            "weakest_score": weakest_score,
            "feedback": feedback,
            "scores": clean_scores,
        }

    # -----------------------------------------------------------
    # Offline API
    # -----------------------------------------------------------

    def _load_json(self, path):
        if not os.path.exists(path):
            return None

        try:
            with open(path, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None

    def _load_offline_score(self, component, similarity_folder):
        filename, key = self.MODULE_FILES[component]
        path = os.path.join(similarity_folder, filename)

        data = self._load_json(path)

        if data is None:
            return None

        if key not in data:
            return None

        return data[key]

    def calculate(
        self,
        similarity_folder="output/similarity",
        output_folder="output",
    ):
        """Offline pipeline entry point.

        Loads per-component similarity JSON files, builds a score
        dictionary, and delegates all scoring logic to
        calculate_realtime() so scoring logic is never duplicated.
        """
        scores = {}

        for component in self.weights:
            value = self._load_offline_score(component, similarity_folder)
            scores[component] = value if value is not None else 0.0

        result = self.calculate_realtime(scores)

        final_dir = os.path.join(output_folder, "final")
        os.makedirs(final_dir, exist_ok=True)

        output_path = os.path.join(final_dir, "continuity_score.json")

        with open(output_path, "w") as f:
            json.dump(result, f, indent=4)

        return result