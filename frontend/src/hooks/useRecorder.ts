import { useState, useRef, useCallback, useEffect } from 'react';

export interface UseRecorderReturn {
  isRecording: boolean;
  recordingBlobUrl: string | null;
  recordedBlob: Blob | null;
  elapsedSeconds: number;
  selectedMimeType: string | null;
  lastError: string | null;
  startRecording: (customStream?: MediaStream | null, includeAudio?: boolean) => boolean;
  stopRecording: () => Promise<{ blob: Blob; url: string } | null>;
  resetRecorder: () => void;
  setRecordingBlobUrl: (url: string | null) => void;
  printDiagnosticBlock: () => void;
}

const MIME_CANDIDATES = [
  "video/webm;codecs=vp9",
  "video/webm;codecs=vp8",
  "video/webm",
  "video/mp4"
];

const MAX_RECORDING_DURATION_MS = 10 * 60 * 1000; // 600000 ms

export function useRecorder(cameraStream: MediaStream | null): UseRecorderReturn {
  const [isRecording, setIsRecording] = useState(false);
  const [recordingBlobUrl, setRecordingBlobUrl] = useState<string | null>(null);
  const [recordedBlob, setRecordedBlob] = useState<Blob | null>(null);
  const [elapsedSeconds, setElapsedSeconds] = useState<number>(0);
  const [selectedMimeType, setSelectedMimeType] = useState<string | null>(null);
  const [lastError, setLastError] = useState<string | null>(null);

  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const recordingStreamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const cameraStreamRef = useRef<MediaStream | null>(cameraStream);
  const sessionIdRef = useRef<string>("");
  const maxDurationTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const recordingStartTimeRef = useRef<number>(0);



  // Synchronize cameraStreamRef (Phase 23)
  useEffect(() => {
    cameraStreamRef.current = cameraStream;
    if (cameraStream) {
      console.log("[RECORDER] cameraStream ID synced:", cameraStream.id);
    }
  }, [cameraStream]);

  // Cleanup object URLs on unmount only (Section 5)
  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
      if (recordingStreamRef.current) {
        recordingStreamRef.current.getTracks().forEach(t => t.stop());
        recordingStreamRef.current = null;
      }
    };
  }, []);


  const printDiagnosticBlock = useCallback(() => {
    const sourceStream = cameraStreamRef.current;
    const vTrack = sourceStream?.getVideoTracks()[0];

    const stats = {
      "Browser": typeof navigator !== "undefined" ? navigator.userAgent : "N/A",
      "MediaRecorder supported": typeof MediaRecorder !== "undefined",
      "Camera stream exists": !!sourceStream,
      "Stream ID": sourceStream?.id || "N/A",
      "Stream active": sourceStream?.active ?? false,
      "Video tracks count": sourceStream?.getVideoTracks().length || 0,
      "Audio tracks count": sourceStream?.getAudioTracks().length || 0,
      "Video readyState": vTrack?.readyState || "N/A",
      "Video enabled": vTrack?.enabled ?? false,
      "Supported MIME types": MIME_CANDIDATES.filter(t => typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(t)),
      "Selected MIME": selectedMimeType || recorderRef.current?.mimeType || "N/A",
      "Recorder created": !!recorderRef.current,
      "Recorder state": recorderRef.current?.state || "inactive",
      "Total chunks": chunksRef.current.length,
      "Total bytes": chunksRef.current.reduce((acc, c) => acc + c.size, 0),
      "Recorded Blob size": recordedBlob?.size ?? 0,
      "Recorded Blob type": recordedBlob?.type ?? "N/A",
      "Last Error": lastError || "None"
    };

    console.log("========== RECORDER DIAGNOSTIC ==========");
    for (const [k, v] of Object.entries(stats)) {
      console.log(`${k}:`, v);
    }
    console.log("==========================================");
  }, [selectedMimeType, recordedBlob, lastError]);

  const startRecording = useCallback((customStream?: MediaStream | null, includeAudio: boolean = false): boolean => {
    // Step 4 — Block Double Recording
    if (recorderRef.current && recorderRef.current.state === "recording") {
      console.warn("[RECORDER] ALREADY RECORDING");
      return false;
    }

    // Step 3 — Create Recording Session ID
    const sessionId = crypto.randomUUID();
    sessionIdRef.current = sessionId;
    console.log("[RECORD SESSION START]", sessionId);

    // Step 5 — Always prefer live cameraStreamRef.current to avoid stale closures
    const sourceStream = (cameraStreamRef.current && cameraStreamRef.current.active)
      ? cameraStreamRef.current
      : (customStream || cameraStreamRef.current);

    setLastError(null);

    if (!sourceStream) {
      console.error("[RECORDER ERROR] CAMERA STREAM NULL AT RECORD TIME");
      setLastError("CAMERA STREAM NULL AT RECORD TIME");
      return false;
    }

    console.log(`[RECORDER SOURCE] ${sessionId}`, {
      streamId: sourceStream.id,
      active: sourceStream.active,
      tracks: sourceStream.getTracks().map(track => ({
        id: track.id,
        kind: track.kind,
        readyState: track.readyState,
        enabled: track.enabled,
        muted: track.muted
      }))
    });

    // Step 6 — Video Track Only & ReadyState Check
    const videoTracks = sourceStream.getVideoTracks();
    const videoTrack = videoTracks[0];

    console.log(`[RECORDER VIDEO TRACK] ${sessionId}`, {
      id: videoTrack?.id,
      readyState: videoTrack?.readyState,
      enabled: videoTrack?.enabled,
      muted: videoTrack?.muted
    });

    if (!videoTrack || videoTrack.readyState !== "live") {
      console.error(`[RECORDER ERROR] ${sessionId} VIDEO TRACK IS NOT LIVE`);
      setLastError("VIDEO TRACK IS NOT LIVE");
      return false;
    }

    // Step 7 — Exact Recording Stream
    const recordingTracks: MediaStreamTrack[] = [videoTrack];

    if (includeAudio) {
      const audioTrack = sourceStream.getAudioTracks()[0];
      if (audioTrack && audioTrack.readyState === "live" && audioTrack.enabled) {
        recordingTracks.push(audioTrack);
      }
    }

    const recordingStream = new MediaStream(recordingTracks);
    recordingStreamRef.current = recordingStream;

    console.log(`[RECORDER STREAM CREATED] ${sessionId}`, {
      id: recordingStream.id,
      active: recordingStream.active,
      tracks: recordingStream.getTracks().map(track => ({
        id: track.id,
        kind: track.kind,
        readyState: track.readyState
      }))
    });

    // Clear previous chunks
    if (recordingBlobUrl) {
      URL.revokeObjectURL(recordingBlobUrl);
      setRecordingBlobUrl(null);
    }
    setRecordedBlob(null);
    chunksRef.current = [];

    // Step 8 — Copy Diagnostic Code Exactly
    const candidates = [
      "video/webm;codecs=vp9",
      "video/webm;codecs=vp8",
      "video/webm",
      "video/mp4"
    ];
    const supported = candidates.filter(type => typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(type));
    const mimeType = supported.length > 0 ? supported[0] : "";
    setSelectedMimeType(mimeType);

    console.log(`[RECORDER MIME] ${sessionId}:`, mimeType || "default");

    let recorder: MediaRecorder;
    try {
      recorder = mimeType ? new MediaRecorder(recordingStream, { mimeType }) : new MediaRecorder(recordingStream);
    } catch (err: any) {
      console.warn(`[RECORDER CONSTRUCTOR WARNING] ${sessionId}`, err);
      try {
        const videoOnlyStream = new MediaStream([videoTrack]);
        recordingStreamRef.current = videoOnlyStream;
        recorder = mimeType ? new MediaRecorder(videoOnlyStream, { mimeType }) : new MediaRecorder(videoOnlyStream);
      } catch (fallbackErr: any) {
        console.error(`[RECORDER CONSTRUCTOR FAILED] ${sessionId}`, fallbackErr);
        setLastError(`MediaRecorder constructor failed: ${fallbackErr?.message || fallbackErr}`);
        return false;
      }
    }

    recorderRef.current = recorder;

    // Step 10 — Event Handlers
    recorder.onstart = () => {
      console.log(`[RECORDER START] ${sessionId}`);
    };

    recorder.ondataavailable = (event: BlobEvent) => {
      console.log(`[RECORDER DATAAVAILABLE] ${sessionId}`, {
        size: event.data?.size,
        type: event.data?.type
      });
      if (event.data && event.data.size > 0) {
        chunksRef.current.push(event.data);
      }
    };

    recorder.onerror = (event: any) => {
      console.error(`[RECORDER ERROR] ${sessionId}`, event);
      setLastError(event.error?.message || "MediaRecorder error event");
    };

    try {
      recorder.start(1000);
      console.log(`[RECORDER AFTER START] ${sessionId} state:`, recorder.state);
    } catch (err: any) {
      console.error(`[RECORDER START FAILED] ${sessionId}`, err);
      setLastError(`recorder.start failed: ${err?.message || err}`);
      return false;
    }

    if (recorder.state !== "recording") {
      console.error(`[RECORDER FAILED STATE] ${sessionId}`, recorder.state);
      setLastError("Failed to enter recording state");
      return false;
    }

    setIsRecording(true);
    console.log("[RECORDER] START");
    console.log(`[RECORDER] MAX DURATION: ${MAX_RECORDING_DURATION_MS}ms`);

    // Section 3 & 7 — Start Maximum 10-Minute Safety Timer
    if (maxDurationTimerRef.current) {
      clearTimeout(maxDurationTimerRef.current);
      maxDurationTimerRef.current = null;
    }

    maxDurationTimerRef.current = setTimeout(() => {
      console.log("[RECORDER] MAXIMUM DURATION REACHED");
      if (recorderRef.current && recorderRef.current.state === "recording") {
        stopRecording();
      }
    }, MAX_RECORDING_DURATION_MS);

    // Section 9 — High Precision Timer (prevents drift)
    recordingStartTimeRef.current = performance.now();
    setElapsedSeconds(0);

    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = setInterval(() => {
      const elapsed = performance.now() - recordingStartTimeRef.current;
      const seconds = Math.floor(elapsed / 1000);
      setElapsedSeconds(seconds);

      const mins = Math.floor(seconds / 60);
      const secs = seconds % 60;
      const formatted = `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
      console.log(`[RECORDER] ELAPSED: ${formatted}`);
    }, 1000);

    return true;
  }, [recordingBlobUrl]);

  // Section 4 & 5 — Stop Recording
  const stopRecording = useCallback((): Promise<{ blob: Blob; url: string } | null> => {
    const recorder = recorderRef.current;
    const sessionId = sessionIdRef.current;

    console.log("[RECORDER] MANUAL STOP");
    console.trace(`[RECORDER] stopRecording called for session: ${sessionId}`, recorder?.state);

    // Section 5 — Clear Maximum Timer immediately
    if (maxDurationTimerRef.current !== null) {
      clearTimeout(maxDurationTimerRef.current);
      maxDurationTimerRef.current = null;
    }

    return new Promise((resolve) => {
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }

      if (!recorder || recorder.state === "inactive") {
        console.warn(`[RECORDER INACTIVE] ${sessionId}`);
        setIsRecording(false);
        resolve(null);
        return;
      }

      // Section 6 — Safety Clear inside onstop
      recorder.onstop = async () => {
        if (maxDurationTimerRef.current !== null) {
          clearTimeout(maxDurationTimerRef.current);
          maxDurationTimerRef.current = null;
        }

        const chunks = chunksRef.current;
        console.log(`[RECORDER STOP] ${sessionId}`, { chunks: chunks.length });

        const mime = recorder.mimeType || selectedMimeType || "video/webm";
        const blob = new Blob(chunks, { type: mime });

        console.log(`[RECORDER FINAL BLOB] ${sessionId}`, {
          size: blob.size,
          type: blob.type,
          chunks: chunks.length
        });

        if (blob.size === 0) {
          console.error(`[RECORDER EMPTY BLOB] ${sessionId}`);
          setLastError("Recording blob is empty (0 bytes).");
          setIsRecording(false);
          setRecordedBlob(null);
          resolve(null);
          return;
        }

        const url = URL.createObjectURL(blob);
        console.log(`[RECORDER SUCCESS] ${sessionId}`, url);

        setRecordedBlob(blob);
        setRecordingBlobUrl(url);
        setIsRecording(false);

        resolve({ blob, url });
      };

      recorder.stop();
    });
  }, [selectedMimeType]);

  // Section 7 & 16 — Retake & Cleanup Reset
  const resetRecorder = useCallback(() => {
    console.log("[RECORDER] resetRecorder called");
    if (maxDurationTimerRef.current !== null) {
      clearTimeout(maxDurationTimerRef.current);
      maxDurationTimerRef.current = null;
    }
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      try {
        recorderRef.current.stop();
      } catch (e) {}
    }
    if (recordingBlobUrl) {
      URL.revokeObjectURL(recordingBlobUrl);
      setRecordingBlobUrl(null);
    }
    setRecordedBlob(null);
    chunksRef.current = [];
    setIsRecording(false);
    setElapsedSeconds(0);
    setLastError(null);
  }, [recordingBlobUrl]);


  return {
    isRecording,
    recordingBlobUrl,
    recordedBlob,
    elapsedSeconds,
    selectedMimeType,
    lastError,
    startRecording,
    stopRecording,
    resetRecorder,
    setRecordingBlobUrl,
    printDiagnosticBlock
  };
}



