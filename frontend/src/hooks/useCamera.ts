import { useState, useEffect, useRef, useCallback } from 'react';

interface UseCameraProps {
  deviceId?: string;
  facingMode?: 'user' | 'environment';
}

export interface CameraDevice {
  deviceId: string;
  label: string;
}

export function useCamera({ deviceId, facingMode = 'user' }: UseCameraProps = {}) {
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isInitializing, setIsInitializing] = useState(false);
  const [isMirrored, setIsMirrored] = useState(true);
  const [devices, setDevices] = useState<CameraDevice[]>([]);
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);

  // Synchronize streamRef
  useEffect(() => {
    streamRef.current = stream;
  }, [stream]);

  // Enumerate devices once
  useEffect(() => {
    const getDevices = async () => {
      try {
        const d = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = d
          .filter(device => device.kind === 'videoinput')
          .map(device => ({
            deviceId: device.deviceId,
            label: device.label || `Camera ${device.deviceId.slice(0, 5)}...`
          }));
        setDevices(videoDevices);
      } catch (e) {
        console.error("Failed to enumerate devices", e);
      }
    };
    getDevices();
  }, []);


  const startCamera = useCallback(async () => {
    // Section 12 — Guard against duplicate camera initialization
    if (streamRef.current && streamRef.current.active) {
      const liveVideoTracks = streamRef.current.getVideoTracks().filter(t => t.readyState === "live");
      if (liveVideoTracks.length > 0) {
        console.log("[CAMERA] Reusing active stream ID:", streamRef.current.id);
        console.log("[CAMERA STREAM]", {
          id: streamRef.current.id,
          active: streamRef.current.active,
          tracks: streamRef.current.getTracks().map(track => ({
            kind: track.kind,
            id: track.id,
            label: track.label,
            readyState: track.readyState,
            enabled: track.enabled,
            muted: track.muted
          }))
        });
        if (videoRef.current && videoRef.current.srcObject !== streamRef.current) {
          videoRef.current.srcObject = streamRef.current;
          await videoRef.current.play().catch(() => {});
        }
        setStream(streamRef.current);
        return streamRef.current;
      }
    }

    setIsInitializing(true);
    setError(null);
    console.log("[CAMERA] Initializing camera...");
    try {
      if (streamRef.current) {
        console.log("[CAMERA] Stopping previous camera stream ID:", streamRef.current.id);
        streamRef.current.getTracks().forEach(track => track.stop());
        streamRef.current = null;
      }
      
      const constraints: MediaStreamConstraints = {
        video: {
          deviceId: deviceId ? { exact: deviceId } : undefined,
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: deviceId ? undefined : { ideal: facingMode },
        },
        audio: true
      };
      
      console.log("[CAMERA] Requesting getUserMedia with audio: true");
      const newStream = await navigator.mediaDevices.getUserMedia(constraints);
      console.log("[CAMERA] Permission granted");
      
      // Phase 5 — Flow Camera Stream Identity Logging
      console.log("[FLOW CAMERA]", {
        streamId: newStream.id,
        videoTracks: newStream.getVideoTracks().map(track => ({
          id: track.id,
          readyState: track.readyState
        }))
      });


      streamRef.current = newStream;
      setStream(newStream);
      
      // Determine mirroring
      let mirrored = facingMode === 'user';
      try {
        const track = newStream.getVideoTracks()[0];
        const settings = track.getSettings();
        if (settings.facingMode) {
          mirrored = settings.facingMode === 'user';
        }
      } catch (e) {}
      setIsMirrored(mirrored);
      
      if (videoRef.current) {
        videoRef.current.srcObject = newStream;
        await videoRef.current.play();
        console.log("[CAMERA] Video playing");
        console.log("[CAMERA] Camera READY, stream ID:", newStream.id);
      }

      return newStream;
    } catch (err: any) {
      console.error("[CAMERA] Error initializing camera:", err);
      setError(err.message || 'Failed to access camera');
      setStream(null);
      streamRef.current = null;
      throw err;
    } finally {
      setIsInitializing(false);
    }
  }, [deviceId, facingMode]);


  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      console.log("[CAMERA] Stopping camera stream ID:", streamRef.current.id);
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
      setStream(null);
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
    }
  }, []);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        console.log("[CAMERA] Component unmounting - stopping stream ID:", streamRef.current.id);
        streamRef.current.getTracks().forEach(track => track.stop());
        streamRef.current = null;
      }
    };
  }, []);


  return {
    stream,
    error,
    isInitializing,
    isMirrored,
    devices,
    startCamera,
    stopCamera,
    videoRef
  };
}
