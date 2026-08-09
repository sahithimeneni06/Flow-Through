"""
Flow Through - Flask application entrypoint.

Responsibilities of this module ONLY:

    - Flask app creation and configuration
    - SocketIO initialization (the socketio instance itself lives in
      websocket.py; this module wires it to the Flask app)
    - HTTP routes: health check, status, reference video upload,
      frontend serving
    - Upload validation and a safe reference_id -> file registry
    - JSON error handlers
    - Local development startup

This module does NOT:

    - implement any Socket.IO event handler (those live in websocket.py)
    - instantiate ContinuityPipeline (that is created per-session by
      websocket.py)
    - run any computer vision code
    - process camera frames or offline videos directly
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from flask import Flask, jsonify, request, send_from_directory, Response
from werkzeug.exceptions import HTTPException
from werkzeug.utils import secure_filename

from websocket import socketio


logger = logging.getLogger("flow-through")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

SECRET_KEY = os.environ.get("FLOW_THROUGH_SECRET_KEY", "dev-secret-key-change-me")

UPLOAD_DIR = Path(
    os.environ.get("FLOW_THROUGH_UPLOAD_DIR", str(BASE_DIR / "uploads"))
).resolve()

OUTPUT_DIR = Path(
    os.environ.get("FLOW_THROUGH_OUTPUT_DIR", str(BASE_DIR / "output"))
).resolve()

FRONTEND_DIR = Path(
    os.environ.get("FLOW_THROUGH_FRONTEND_DIR", str(BASE_DIR / "frontend"))
).resolve()

MAX_UPLOAD_MB = float(os.environ.get("FLOW_THROUGH_MAX_UPLOAD_MB", "500"))
MAX_CONTENT_LENGTH = int(MAX_UPLOAD_MB * 1024 * 1024)

HOST = os.environ.get("FLOW_THROUGH_HOST", "0.0.0.0")
PORT = int(os.environ.get("FLOW_THROUGH_PORT", "5000"))
DEBUG = os.environ.get("FLOW_THROUGH_DEBUG", "false").strip().lower() == "true"

_default_cors = "http://localhost:3000,http://localhost:5173"
CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("FLOW_THROUGH_CORS_ORIGINS", _default_cors).split(",")
    if origin.strip()
]

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

SERVICE_NAME = "flow-through"
SERVICE_VERSION = "1.0.0"


# ----------------------------------------------------------------------
# Directory setup (models are NOT created here - they must already exist)
# ----------------------------------------------------------------------

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------
# Flask application
# ----------------------------------------------------------------------

app = Flask(__name__)
app.config["SECRET_KEY"] = SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)

# Exactly one SocketIO instance, owned by websocket.py.
socketio.init_app(app, cors_allowed_origins=CORS_ORIGINS or "*")


# ----------------------------------------------------------------------
# Reference registry (reference_id -> uploaded file metadata)
# ----------------------------------------------------------------------
#
# The browser never receives or sends a raw filesystem path. It uploads
# a file, gets back a reference_id (and a safe relative filename it can
# also hand to the "prepare_reference" Socket.IO event as video_path,
# since websocket.py resolves that value against the same UPLOAD_FOLDER).

reference_registry: Dict[str, Dict[str, Any]] = {}


def _register_reference(absolute_path: Path, original_filename: str, stored_filename: str) -> str:
    reference_id = uuid.uuid4().hex
    reference_registry[reference_id] = {
        "path": str(absolute_path),
        "filename": stored_filename,
        "original_filename": original_filename,
        "created_at": time.time(),
    }
    return reference_id


# ----------------------------------------------------------------------
# Response helpers
# ----------------------------------------------------------------------

def _ok(payload: Optional[Dict[str, Any]] = None, status: int = 200) -> Tuple[Response, int]:
    body = {"success": True}
    if payload:
        body.update(payload)
    return jsonify(body), status


def _fail(code: str, message: str, status: int = 400) -> Tuple[Response, int]:
    return jsonify({"success": False, "error": {"code": code, "message": message}}), status


def _cors_headers(response: Response) -> Response:
    origin = request.headers.get("Origin")
    if origin and (origin in CORS_ORIGINS or "*" in CORS_ORIGINS):
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Vary"] = "Origin"
    return response


@app.after_request
def _apply_cors(response: Response) -> Response:
    return _cors_headers(response)


# ----------------------------------------------------------------------
# Upload helpers
# ----------------------------------------------------------------------

def _is_allowed_video(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_VIDEO_EXTENSIONS


def _safe_upload_path(stored_filename: str) -> Path:
    """Resolve a filename against UPLOAD_DIR and guarantee it cannot
    escape that directory."""
    candidate = (UPLOAD_DIR / stored_filename).resolve()
    if UPLOAD_DIR not in candidate.parents and candidate != UPLOAD_DIR:
        raise ValueError("Resolved upload path escapes the upload directory.")
    if os.path.commonpath([str(candidate), str(UPLOAD_DIR)]) != str(UPLOAD_DIR):
        raise ValueError("Resolved upload path escapes the upload directory.")
    return candidate


# ----------------------------------------------------------------------
# Routes: health / status
# ----------------------------------------------------------------------

@app.get("/health")
def health() -> Tuple[Response, int]:
    """Lightweight liveness check. Must never trigger model loading."""
    return jsonify(
        {
            "status": "ok",
            "service": SERVICE_NAME,
            "version": SERVICE_VERSION,
        }
    ), 200


@app.get("/api/status")
def api_status() -> Tuple[Response, int]:
    return jsonify(
        {
            "status": "ok",
            "service": SERVICE_NAME,
            "version": SERVICE_VERSION,
            "realtime": True,
            "websocket": True,
        }
    ), 200


# ----------------------------------------------------------------------
# Routes: reference video upload
# ----------------------------------------------------------------------

@app.post("/api/upload/reference")
def upload_reference() -> Tuple[Response, int]:
    """
    Accept a multipart/form-data upload of the reference/previous video
    under the field name "file". Returns a reference_id the frontend can
    use with the "prepare_reference" Socket.IO event.
    """
    if "file" not in request.files:
        return _fail("INVALID_FILE", "No file part in the request.", 400)

    uploaded = request.files["file"]

    if not uploaded or not uploaded.filename:
        return _fail("INVALID_FILE", "No file was selected.", 400)

    original_filename = uploaded.filename
    if not _is_allowed_video(original_filename):
        return _fail(
            "INVALID_FILE",
            "Unsupported file type. Allowed: "
            + ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS)),
            400,
        )

    safe_base = secure_filename(original_filename) or "reference"
    suffix = Path(safe_base).suffix.lower() or Path(original_filename).suffix.lower()
    stored_filename = f"{uuid.uuid4().hex}{suffix}"

    try:
        destination = _safe_upload_path(stored_filename)
    except ValueError:
        logger.error("Refusing to save upload outside upload directory.")
        return _fail("SERVER_ERROR", "Could not process the upload.", 500)

    try:
        uploaded.save(str(destination))
    except Exception:  # noqa: BLE001
        logger.exception("Failed to save uploaded reference video.")
        return _fail("SERVER_ERROR", "Failed to save uploaded file.", 500)

    try:
        size_bytes = destination.stat().st_size
    except OSError:
        size_bytes = None

    reference_id = _register_reference(destination, original_filename, stored_filename)

    logger.info("[REFERENCE] uploaded: %s", reference_id)
    
    # Start background processing
    from services.reference_service import start_background_analysis
    start_background_analysis(reference_id, str(destination))

    return _ok(
        {
            "reference_id": reference_id,
            "filename": stored_filename,
            "path": f"uploads/{stored_filename}",
            "size": size_bytes,
            "status": "processing"
        },
        status=201,
    )


@app.get("/api/reference/<reference_id>/status")
def get_reference_status(reference_id: str) -> Any:
    from services.reference_service import get_status
    status = get_status(reference_id)
    if status.get("status") == "not_found":
        return jsonify({"error": "Reference not found", "reference_id": reference_id}), 404
        
    return _ok({
        "reference_id": reference_id,
        "status": status.get("status", "queued"),
        "progress": status.get("progress", 0),
        "message": status.get("message", ""),
        "profile_path": status.get("profile_path"),
        "error": status.get("error")
    }, status=200)

@app.get("/api/reference/<reference_id>/last-frame")
def get_reference_last_frame(reference_id: str) -> Any:
    logger.info("[REFERENCE] GET last-frame: reference_id=%s", reference_id)
    last_frame_filename = f"{reference_id}_last_frame.jpg"
    last_frame_path = UPLOAD_DIR / last_frame_filename
    if last_frame_path.is_file():
        logger.info("[REFERENCE] last-frame response: 200")
        response = send_from_directory(str(UPLOAD_DIR), last_frame_filename)
        response.headers["Content-Type"] = "image/jpeg"
        return response
    logger.warning("[REFERENCE] last-frame response: 404")
    return _fail("NOT_FOUND", "Last frame not found.", 404)


# ----------------------------------------------------------------------
# Frontend serving
# ----------------------------------------------------------------------

@app.get("/")
def index() -> Any:
    index_file = FRONTEND_DIR / "index.html"
    if index_file.is_file():
        return send_from_directory(str(FRONTEND_DIR), "index.html")
    return jsonify(
        {
            "service": SERVICE_NAME,
            "message": "Frontend not built yet.",
        }
    ), 200


@app.get("/<path:asset_path>")
def frontend_assets(asset_path: str) -> Any:
    """
    Serve static frontend assets only. Explicitly refuses to expose
    output/, models/, src/, or uploads/ as generic static directories.
    """
    reserved_prefixes = ("api", "health", "socket.io")
    if asset_path.startswith(reserved_prefixes):
        return _fail("NOT_FOUND", "Resource not found.", 404)

    if not FRONTEND_DIR.is_dir():
        return _fail("NOT_FOUND", "Resource not found.", 404)

    candidate = (FRONTEND_DIR / asset_path).resolve()
    if FRONTEND_DIR not in candidate.parents and candidate != FRONTEND_DIR:
        return _fail("NOT_FOUND", "Resource not found.", 404)

    if not candidate.is_file():
        return _fail("NOT_FOUND", "Resource not found.", 404)

    return send_from_directory(str(FRONTEND_DIR), asset_path)


# ----------------------------------------------------------------------
# Error handlers (JSON for all API/HTTP errors)
# ----------------------------------------------------------------------

@app.errorhandler(400)
def handle_bad_request(_err: HTTPException) -> Tuple[Response, int]:
    return _fail("BAD_REQUEST", "The request could not be understood.", 400)


@app.errorhandler(404)
def handle_not_found(_err: HTTPException) -> Tuple[Response, int]:
    return _fail("NOT_FOUND", "Resource not found.", 404)


@app.errorhandler(413)
def handle_too_large(_err: HTTPException) -> Tuple[Response, int]:
    return _fail(
        "FILE_TOO_LARGE",
        f"Upload exceeds the maximum allowed size ({MAX_UPLOAD_MB} MB).",
        413,
    )


@app.errorhandler(500)
def handle_server_error(_err: HTTPException) -> Tuple[Response, int]:
    logger.exception("Unhandled server error.")
    return _fail("SERVER_ERROR", "An unexpected server error occurred.", 500)


@app.errorhandler(Exception)
def handle_uncaught_exception(err: Exception) -> Tuple[Response, int]:
    if isinstance(err, HTTPException):
        return _fail(
            err.name.upper().replace(" ", "_"),
            err.description or "Request failed.",
            err.code or 500,
        )
    logger.exception("Uncaught exception in request handler.")
    return _fail("SERVER_ERROR", "An unexpected server error occurred.", 500)


# ----------------------------------------------------------------------
# Startup
# ----------------------------------------------------------------------

def _log_startup_banner() -> None:
    logger.info("Flow Through")
    logger.info("------------")
    logger.info("Server: http://%s:%s", "localhost" if HOST == "0.0.0.0" else HOST, PORT)
    logger.info("Realtime: Socket.IO")
    logger.info("Camera: Browser")
    logger.info("Status: Ready")


if __name__ == "__main__":
    _log_startup_banner()
    socketio.run(
        app,
        host=HOST,
        port=PORT,
        debug=DEBUG,
        allow_unsafe_werkzeug=True,
    )