from __future__ import annotations

import base64
import logging
import os
import threading
import time
from typing import Any, Dict, Optional

import numpy as np
import cv2

from flask import request
from flask_socketio import SocketIO, emit

from src.pipeline import ContinuityPipeline


logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Configuration (environment-overridable, safe defaults)
# ----------------------------------------------------------------------

UPLOAD_DIR = os.path.abspath(os.environ.get("FLOW_THROUGH_UPLOAD_DIR", "uploads"))
JPEG_QUALITY = int(os.environ.get("FLOW_THROUGH_JPEG_QUALITY", "80"))
TARGET_PROCESSING_FPS = float(os.environ.get("FLOW_THROUGH_TARGET_FPS", "15"))
MAX_FRAME_SIZE_MB = float(os.environ.get("FLOW_THROUGH_MAX_FRAME_MB", "5"))
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "*")

_MIN_FRAME_INTERVAL_S = 1.0 / TARGET_PROCESSING_FPS if TARGET_PROCESSING_FPS > 0 else 0.0
_MAX_FRAME_BYTES = int(MAX_FRAME_SIZE_MB * 1024 * 1024)

os.makedirs(UPLOAD_DIR, exist_ok=True)


# ----------------------------------------------------------------------
# SocketIO instance (app.py owns init_app / the Flask app itself)
# ----------------------------------------------------------------------

socketio = SocketIO(
    cors_allowed_origins=CORS_ORIGINS,
    async_mode="threading",
)


# ----------------------------------------------------------------------
# Error codes
# ----------------------------------------------------------------------

ERR_REFERENCE_NOT_READY = "REFERENCE_NOT_READY"
ERR_INVALID_FRAME = "INVALID_FRAME"
ERR_INVALID_PAYLOAD = "INVALID_PAYLOAD"
ERR_REFERENCE_ERROR = "REFERENCE_ERROR"
ERR_PROCESSING_ERROR = "PROCESSING_ERROR"
ERR_SESSION_NOT_FOUND = "SESSION_NOT_FOUND"
ERR_SERVER_ERROR = "SERVER_ERROR"


# ----------------------------------------------------------------------
# Session store
# ----------------------------------------------------------------------
#
# Each connected browser gets its own pipeline instance, its own lock,
# and its own counters. Sessions are never shared between users.

sessions: Dict[str, Dict[str, Any]] = {}
_sessions_guard = threading.Lock()  # protects add/remove from `sessions` only


def _new_session() -> Dict[str, Any]:
    return {
        "pipeline": ContinuityPipeline(),
        "reference_ready": False,
        "lock": threading.Lock(),
        "last_processed_time": 0.0,
        "last_recording_state": False,
        "frames_received": 0,
        "frames_processed": 0,
        "frames_dropped": 0,
    }


def _get_session(sid: str) -> Optional[Dict[str, Any]]:
    with _sessions_guard:
        return sessions.get(sid)


def cleanup_session(sid: str) -> None:
    """Release a session's pipeline resources and remove it from the store."""
    with _sessions_guard:
        session = sessions.pop(sid, None)

    if session is None:
        return

    try:
        session["pipeline"].release()
    except Exception:  # noqa: BLE001
        logger.exception("Error releasing pipeline for session %s", sid)

    logger.info("Session %s cleaned up.", sid)


# ----------------------------------------------------------------------
# JSON-safety helpers
# ----------------------------------------------------------------------

def _json_safe(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays and other non-JSON types
    into plain Python types so results are safe to emit over SocketIO."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (int, float, bool, str)) or value is None:
        return value
    # Fallback: stringify anything unexpected rather than fail to emit.
    return str(value)


# ----------------------------------------------------------------------
# Frame decode / encode helpers
# ----------------------------------------------------------------------

def decode_frame(data: str) -> np.ndarray:
    """
    Decode a base64-encoded JPEG (optionally prefixed with a data URL
    header) into an OpenCV BGR numpy array.

    Raises ValueError on any invalid input. Never raises other exception
    types so callers can treat this as a controlled validation step.
    """
    if not data or not isinstance(data, str):
        raise ValueError("Frame payload must be a non-empty string.")

    payload = data
    if "," in payload and payload.strip().lower().startswith("data:"):
        payload = payload.split(",", 1)[1]

    # Reject absurdly large payloads before doing any decode work.
    # Base64 expands data by ~4/3, so this is a conservative pre-check.
    approx_bytes = (len(payload) * 3) // 4
    if approx_bytes > _MAX_FRAME_BYTES:
        raise ValueError(
            f"Frame exceeds maximum allowed size ({MAX_FRAME_SIZE_MB} MB)."
        )

    try:
        raw_bytes = base64.b64decode(payload, validate=False)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Frame payload is not valid base64 data.") from exc

    if len(raw_bytes) > _MAX_FRAME_BYTES:
        raise ValueError(
            f"Frame exceeds maximum allowed size ({MAX_FRAME_SIZE_MB} MB)."
        )

    np_buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    if np_buffer.size == 0:
        raise ValueError("Decoded frame buffer is empty.")

    frame = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("OpenCV could not decode the frame data.")

    return frame


def encode_frame(frame: np.ndarray, quality: int = JPEG_QUALITY) -> str:
    """Encode an OpenCV BGR frame as a base64 JPEG data URL string."""
    if frame is None:
        raise ValueError("Cannot encode an empty frame.")

    ok, buffer = cv2.imencode(
        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise ValueError("Failed to encode frame as JPEG.")

    b64_str = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64_str}"


# ----------------------------------------------------------------------
# Reference path validation
# ----------------------------------------------------------------------

def _resolve_reference_path(video_path: str) -> str:
    """
    Resolve a frontend-supplied reference video reference against the
    configured upload directory only. Rejects traversal, absolute paths,
    and anything that would resolve outside UPLOAD_DIR.
    """
    if not video_path or not isinstance(video_path, str):
        raise ValueError("video_path must be a non-empty string.")

    if os.path.isabs(video_path):
        raise ValueError("Absolute paths are not allowed.")

    candidate = os.path.abspath(os.path.join(UPLOAD_DIR, video_path))

    # Ensure the resolved path is still inside UPLOAD_DIR.
    if os.path.commonpath([candidate, UPLOAD_DIR]) != UPLOAD_DIR:
        raise ValueError("Resolved path escapes the allowed upload directory.")

    if not os.path.isfile(candidate):
        raise ValueError("Reference video was not found.")

    return candidate


# ----------------------------------------------------------------------
# Emit helpers
# ----------------------------------------------------------------------

def _emit_error(code: str, message: str) -> None:
    emit("message", {"type": "error", "code": code, "message": message})


def _emit(event_type: str, payload: Dict[str, Any]) -> None:
    body = dict(payload)
    body["type"] = event_type
    emit("message", _json_safe(body))


# ----------------------------------------------------------------------
# Connection lifecycle
# ----------------------------------------------------------------------

@socketio.on("connect")
def handle_connect() -> None:
    """Create a fresh, isolated pipeline + session for the new client."""
    sid = request.sid

    try:
        session = _new_session()
        with _sessions_guard:
            sessions[sid] = session
    except Exception:  # noqa: BLE001
        logger.exception("Failed to initialize session %s", sid)
        _emit_error(ERR_SERVER_ERROR, "Failed to initialize session.")
        return

    logger.info("Client connected: %s", sid)
    _emit(
        "connected",
        {
            "session_id": sid,
            "reference_ready": False,
        },
    )


@socketio.on("disconnect")
def handle_disconnect() -> None:
    sid = request.sid
    try:
        cleanup_session(sid)
    except Exception:  # noqa: BLE001
        logger.exception("Error during disconnect cleanup for %s", sid)
    logger.info("Client disconnected: %s", sid)


# ----------------------------------------------------------------------
# Reference preparation
# ----------------------------------------------------------------------

@socketio.on("prepare_reference")
def handle_prepare_reference(data: Any) -> None:
    """
    Prepare the reference video for this session's pipeline.

    Expected payload: {"video_path": "reference.mp4"}
    The path is resolved against UPLOAD_DIR only.
    """
    sid = request.sid
    session = _get_session(sid)
    if session is None:
        _emit_error(ERR_SESSION_NOT_FOUND, "Session not found.")
        return

    if not isinstance(data, dict):
        _emit_error(ERR_INVALID_PAYLOAD, "Payload must be a JSON object.")
        return

    video_path = data.get("video_path")
    profile_path = data.get("profile_path")

    try:
        resolved_path = _resolve_reference_path(profile_path or video_path)
    except ValueError as exc:
        _emit_error(ERR_INVALID_PAYLOAD, str(exc))
        return

    try:
        if not profile_path:
            raise ValueError("profile_path is required. Realtime cannot process raw video.")
        summary = session["pipeline"].load_reference(resolved_path)
    except ValueError as exc:
        logger.warning("Reference preparation rejected for %s: %s", sid, exc)
        _emit_error(ERR_REFERENCE_ERROR, str(exc))
        return
    except Exception:  # noqa: BLE001
        logger.exception("Reference preparation failed for session %s", sid)
        _emit_error(ERR_REFERENCE_ERROR, "Failed to load cached reference profile.")
        return

    reference_id = data.get("reference_id")
    if not reference_id and profile_path:
        # Infer reference_id from profile filename like <ref_id>_profile.pkl
        fname = os.path.basename(profile_path)
        if "_profile.pkl" in fname:
            reference_id = fname.split("_profile.pkl")[0]

    last_frame_filename = f"{reference_id}_last_frame.jpg" if reference_id else None
    last_frame_path = os.path.join(UPLOAD_DIR, last_frame_filename) if last_frame_filename else None

    if not last_frame_path or not os.path.isfile(last_frame_path):
        logger.error("Reference preparation failed for %s: missing last_frame at %s", sid, last_frame_path)
        _emit_error(ERR_REFERENCE_ERROR, "Reference frame unavailable. Last frame file missing.")
        return

    # Load last frame metadata if present
    import json
    meta_path = os.path.join(UPLOAD_DIR, f"{reference_id}_last_frame_meta.json")
    last_frame_meta = {}
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r") as mf:
                last_frame_meta = json.load(mf)
        except Exception:
            pass

    session["reference_ready"] = True
    session["last_processed_time"] = 0.0
    session["last_recording_state"] = False

    last_frame_url = f"/api/reference/{reference_id}/last-frame"

    payload = {
        "success": True,
        "reference_id": reference_id,
        "last_frame_url": last_frame_url,
        "last_frame_timestamp": last_frame_meta.get("last_frame_timestamp", 0.0),
        "last_frame_index": last_frame_meta.get("last_frame_index", -1),
        "width": last_frame_meta.get("width", 0),
        "height": last_frame_meta.get("height", 0),
        "profile_ready": True,
        "reference": _json_safe(summary),
    }

    logger.info("[REFERENCE] reference_ready:\n%s", json.dumps({
        "reference_id": reference_id,
        "last_frame_url": last_frame_url,
        "last_frame_timestamp": last_frame_meta.get("last_frame_timestamp", 0.0),
        "last_frame_index": last_frame_meta.get("last_frame_index", -1),
        "width": last_frame_meta.get("width", 0),
        "height": last_frame_meta.get("height", 0)
    }, indent=2))

    _emit("reference_ready", payload)
    logger.info("Reference prepared for session %s (last_frame_url: %s)", sid, last_frame_url)




# ----------------------------------------------------------------------
# Realtime frame processing
# ----------------------------------------------------------------------

@socketio.on("frame")
def handle_frame(data: Any) -> None:
    """
    Receive a single camera frame, throttle/drop as needed, run it
    through the session's pipeline, and emit the result.

    Latest-frame-wins policy: if a frame for this session is already
    being processed, or if the target processing FPS hasn't elapsed
    yet, the incoming frame is dropped rather than queued.
    """
    sid = request.sid
    session = _get_session(sid)
    if session is None:
        _emit_error(ERR_SESSION_NOT_FOUND, "Session not found.")
        return

    session["frames_received"] += 1

    if not session["reference_ready"]:
        _emit_error(
            ERR_REFERENCE_NOT_READY,
            "Prepare a reference video before starting the camera.",
        )
        return

    if not isinstance(data, dict) or "frame" not in data:
        _emit_error(ERR_INVALID_PAYLOAD, "Payload must include a 'frame' field.")
        return

    # Throttle to TARGET_PROCESSING_FPS using timestamps (no sleeping).
    now = time.perf_counter()
    if _MIN_FRAME_INTERVAL_S > 0 and (now - session["last_processed_time"]) < _MIN_FRAME_INTERVAL_S:
        session["frames_dropped"] += 1
        return

    # Latest-frame-wins: never let two frames process concurrently for
    # the same session, and never queue a backlog.
    lock: threading.Lock = session["lock"]
    if not lock.acquire(blocking=False):
        session["frames_dropped"] += 1
        return

    logger.info("[REALTIME] frame received")

    try:
        try:
            frame = decode_frame(data["frame"])
        except ValueError as exc:
            _emit_error(ERR_INVALID_FRAME, str(exc))
            return

        try:
            result = session["pipeline"].process_frame(frame)
        except Exception:  # noqa: BLE001
            logger.exception("Pipeline crashed while processing a frame for %s", sid)
            _emit_error(ERR_PROCESSING_ERROR, "Unable to process frame.")
            return

        session["last_processed_time"] = time.perf_counter()
        if isinstance(result, dict) and result.get("error"):
            logger.warning(
                "Pipeline reported an error for session %s: %s",
                sid, result.get("message"),
            )
            return
        
        session["pipeline"].frame_id += 1

        logger.info("[REALTIME] frame analyzed")

        session["last_processed_time"] = time.perf_counter()
        session["frames_processed"] += 1

        _handle_processed_result(sid, session, result)
        logger.info("[REALTIME] result emitted")

    finally:
        lock.release()


def _handle_processed_result(sid: str, session: Dict[str, Any], result: Dict[str, Any]) -> None:
    """Encode the annotated frame, emit frame_result / continuity_update,
    and emit recording start/stop transitions only on state change."""
    annotated_frame = result.get("frame")

    try:
        encoded_frame = encode_frame(annotated_frame) if annotated_frame is not None else None
    except Exception:  # noqa: BLE001
        logger.exception("Failed to encode annotated frame for session %s", sid)
        encoded_frame = None

    components = result.get("components", {}) or {}

    frame_result_payload = {
        "frame_id": result.get("frame_id"),
        "continuity_score": result.get("continuity_score"),
        "status": result.get("status"),
        "ready": result.get("ready"),
        "recording": result.get("recording"),
        "components": components,
        "weakest_component": result.get("weakest_component"),
        "feedback": result.get("feedback"),
        "processing_time_ms": result.get("processing_time_ms"),
        "processing_fps": result.get("processing_fps"),
        "recorder": result.get("recorder", {}),
        "frame": encoded_frame,
    }
    _emit("frame_result", frame_result_payload)

    _emit(
        "continuity_update",
        {
            "score": result.get("continuity_score"),
            "status": result.get("status"),
            "components": components,
            "feedback": result.get("feedback"),
            "weakest_component": result.get("weakest_component"),
        },
    )

    recording_now = bool(result.get("recording", False))
    if recording_now != session["last_recording_state"]:
        session["last_recording_state"] = recording_now
        if recording_now:
            _emit("recording_started", {"frame_id": result.get("frame_id")})
        else:
            _emit("recording_stopped", {"frame_id": result.get("frame_id")})


# ----------------------------------------------------------------------
# Reset
# ----------------------------------------------------------------------

@socketio.on("reset")
def handle_reset() -> None:
    """Reset realtime state (frame counter, motion, recorder) without
    destroying the pipeline or its prepared reference."""
    sid = request.sid
    session = _get_session(sid)
    if session is None:
        _emit_error(ERR_SESSION_NOT_FOUND, "Session not found.")
        return

    with session["lock"]:
        try:
            session["pipeline"].reset()
        except Exception:  # noqa: BLE001
            logger.exception("Pipeline reset failed for session %s", sid)
            _emit_error(ERR_SERVER_ERROR, "Failed to reset pipeline.")
            return

        session["last_processed_time"] = 0.0
        session["last_recording_state"] = False
        session["frames_received"] = 0
        session["frames_processed"] = 0
        session["frames_dropped"] = 0

    _emit("reset_complete", {"success": True})
    logger.info("Session %s reset.", sid)


# ----------------------------------------------------------------------
# Status
# ----------------------------------------------------------------------

@socketio.on("get_status")
def handle_get_status() -> None:
    sid = request.sid
    session = _get_session(sid)
    if session is None:
        _emit_error(ERR_SESSION_NOT_FOUND, "Session not found.")
        return

    try:
        pipeline_status = session["pipeline"].get_status()
    except Exception:  # noqa: BLE001
        logger.exception("get_status failed for session %s", sid)
        _emit_error(ERR_SERVER_ERROR, "Failed to retrieve status.")
        return

    payload = dict(pipeline_status)
    payload.update(
        {
            "frames_received": session["frames_received"],
            "frames_processed": session["frames_processed"],
            "frames_dropped": session["frames_dropped"],
        }
    )
    _emit("status", payload)


# ----------------------------------------------------------------------
# Ping / health check
# ----------------------------------------------------------------------

@socketio.on("ping")
def handle_ping() -> None:
    _emit("pong", {"timestamp": time.time()})