import threading
import logging
import os
import cv2
from pathlib import Path
from websocket import socketio
from src.pipeline import ContinuityPipeline

logger = logging.getLogger("reference_service")

# Maintain references status in memory
reference_jobs = {}

def get_status(reference_id: str):
    return reference_jobs.get(reference_id, {
        "status": "not_found",
        "progress": 0,
        "message": "Reference not found",
        "profile_path": None,
        "error": None
    })

def start_background_analysis(reference_id: str, video_path: str):
    """
    Start the background analysis of a reference video.
    This runs the heavy ContinuityPipeline in a separate thread,
    so it doesn't block the HTTP request or websocket.
    """
    reference_jobs[reference_id] = {
        "status": "queued",
        "progress": 0,
        "message": "Upload complete, queuing...",
        "profile_path": None,
        "error": None
    }

    thread = threading.Thread(
        target=_process_reference_task,
        args=(reference_id, video_path)
    )
    thread.daemon = True
    thread.start()

def _emit_progress(reference_id: str):
    status = reference_jobs.get(reference_id, {})
    payload = {
        "reference_id": reference_id,
        "status": status.get("status"),
        "progress": status.get("progress"),
        "message": status.get("message")
    }
    logger.info("[REFERENCE] analysis progress: %s - %s%%", reference_id, payload.get("progress"))
    socketio.emit("reference_progress", payload)

def _process_reference_task(reference_id: str, video_path: str):
    logger.info("[REFERENCE] analysis started: %s", reference_id)
    reference_jobs[reference_id].update({
        "status": "processing",
        "progress": 5,
        "message": "Starting pipeline..."
    })
    _emit_progress(reference_id)
    
    try:
        reference_jobs[reference_id].update({
            "progress": 10,
            "message": "Extracting features..."
        })
        _emit_progress(reference_id)
        
        pipeline = ContinuityPipeline()
        
        def progress_cb(processed: int, total: int):
            if total > 0:
                prog = 10 + int((processed / total) * 80)
                reference_jobs[reference_id].update({
                    "progress": prog,
                    "message": f"Processing {processed}/{total}..."
                })
                _emit_progress(reference_id)
                logger.info("[REFERENCE] processing: %d/%d", processed, total)

        # This is where the heavy extraction runs
        summary = pipeline.prepare_reference(video_path, progress_callback=progress_cb)
        
        # Save to disk as a pickle
        base_dir = Path(video_path).parent
        profile_path = base_dir / f"{reference_id}_profile.pkl"
        
        pipeline.save_reference(str(profile_path))
        
        # Extract and save the exact physical final frame of the reference video
        last_frame_path = base_dir / f"{reference_id}_last_frame.jpg"
        meta_path = base_dir / f"{reference_id}_last_frame_meta.json"
        
        cap = cv2.VideoCapture(video_path)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        logger.info("[REFERENCE] Extracting final ghost frame...")

        last_valid_frame = None
        last_frame_idx = -1
        frame_idx = 0

        if cap.isOpened():
            while True:
                success, frame = cap.read()
                if not success or frame is None:
                    break
                last_valid_frame = frame.copy()
                last_frame_idx = frame_idx
                frame_idx += 1
            cap.release()

        if last_valid_frame is None:
            raise RuntimeError("Could not extract final reference frame")

        if height == 0 or width == 0:
            height, width = last_valid_frame.shape[:2]

        last_frame_timestamp = round(last_frame_idx / fps, 3) if fps > 0 else 0.0

        ok = cv2.imwrite(str(last_frame_path), last_valid_frame)
        if not ok:
            raise RuntimeError(f"Failed to write last frame to {last_frame_path}")

        ghost_file_abs = last_frame_path.resolve()
        ghost_exists = last_frame_path.is_file()
        ghost_size = last_frame_path.stat().st_size if ghost_exists else 0

        logger.info("[REFERENCE] Ghost file:\n%s", str(ghost_file_abs))
        logger.info("[REFERENCE] Ghost exists:\n%s", ghost_exists)
        logger.info("[REFERENCE] Ghost size:\n%d", ghost_size)
        logger.info("[REFERENCE] Ghost metadata:\nframe=%d\ntimestamp=%.2fs\nwidth=%d\nheight=%d",
                    last_frame_idx, last_frame_timestamp, width, height)


        import json
        last_frame_meta = {
            "reference_id": reference_id,
            "last_frame_path": str(last_frame_path),
            "last_frame_index": last_frame_idx,
            "last_frame_timestamp": last_frame_timestamp,
            "width": width,
            "height": height,
            "last_frame_url": f"/api/reference/{reference_id}/last-frame"
        }
        with open(meta_path, "w") as mf:
            json.dump(last_frame_meta, mf)

        reference_jobs[reference_id].update({
            "status": "completed", 
            "progress": 100, 
            "message": "Reference analysis completed",
            "profile_path": str(profile_path.name),
            "last_frame_meta": last_frame_meta
        })
        
        logger.info("[REFERENCE] analysis completed: %s", reference_id)
        logger.info("[REFERENCE] emitting completion event")
        
        # Emit completion
        socketio.emit("reference_analysis_complete", {
            "reference_id": reference_id,
            "status": "completed",
            "progress": 100,
            "message": "Reference analysis completed",
            "profile_path": str(profile_path.name),
            "last_frame_url": f"/api/reference/{reference_id}/last-frame",
            "last_frame_timestamp": last_frame_timestamp,
            "last_frame_index": last_frame_idx,
            "width": width,
            "height": height
        })
        logger.info("[REFERENCE] event emitted")
        
    except Exception as exc:
        logger.exception("Reference analysis failed for %s", reference_id)
        reference_jobs[reference_id].update({
            "status": "failed",
            "progress": 0,
            "message": "Reference analysis failed",
            "error": str(exc)
        })
        socketio.emit("reference_error", {
            "reference_id": reference_id,
            "status": "failed",
            "message": str(exc)
        })


