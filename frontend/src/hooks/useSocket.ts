import { useEffect, useState } from 'react';
import { getSocket, connectSocket, disconnectSocket } from '../lib/socket';
import type { ConnectionStatus, FrameResult, ReferenceReadyPayload } from '../types/realtime';

export function useSocket() {
  const [status, setStatus] = useState<ConnectionStatus>('disconnected');
  const [lastFrameResult, setLastFrameResult] = useState<FrameResult | null>(null);
  const [isReferenceReady, setIsReferenceReady] = useState(false);
  const [referenceMeta, setReferenceMeta] = useState<ReferenceReadyPayload | null>(null);
  const [referenceError, setReferenceError] = useState<string | null>(null);
  const [isRecordingByBackend, setIsRecordingByBackend] = useState(false);
  const [referenceProgress, setReferenceProgress] = useState<{stage: string, progress: number} | null>(null);

  useEffect(() => {
    const socket = getSocket();

    const onConnect = () => setStatus('connected');
    const onDisconnect = () => setStatus('disconnected');
    const onConnectError = () => setStatus('error');
    
    const onFrameResult = (result: FrameResult) => {
      setLastFrameResult(result);
    };

    const onReferenceProgress = (data: any) => {
      console.log("[REFERENCE] progress received", data);
      setReferenceProgress({
        stage: data.message || data.stage || 'processing',
        progress: data.progress || 0
      });
    };

    const onReferenceAnalysisComplete = (data: any) => {
      console.log("[REFERENCE] completion event received", data);
      if (data && data.profile_path) {
        setReferenceProgress({ stage: 'finalizing', progress: 100 });
        socket.emit("prepare_reference", {
          profile_path: data.profile_path,
          reference_id: data.reference_id
        });
      } else {
        setIsReferenceReady(true);
        setReferenceProgress(null);
      }
    };

    const onReferenceReady = (data: ReferenceReadyPayload) => {
      console.log("[REFERENCE] reference ready received", data);
      if (!data || !data.last_frame_url) {
        console.error("[REFERENCE] Reference frame unavailable!");
        setReferenceError("Reference frame unavailable");
        setIsReferenceReady(false);
        setReferenceMeta(null);
        return;
      }
      setReferenceMeta(data);
      setReferenceError(null);
      setIsReferenceReady(true);
      setReferenceProgress(null);
    };

    const onReferenceErrorEvent = (data: any) => {
      console.error("[REFERENCE] reference error event", data);
      setReferenceError(data?.message || "Reference frame unavailable");
      setIsReferenceReady(false);
      setReferenceMeta(null);
      setReferenceProgress(null);
    };

    const onRecordingStarted = () => {
      setIsRecordingByBackend(true);
    };

    const onRecordingStopped = () => {
      setIsRecordingByBackend(false);
    };

    const onMessage = (data: any) => {
      if (!data || !data.type) return;
      
      switch (data.type) {
        case 'frame_result':
          onFrameResult(data);
          break;
        case 'reference_ready':
          onReferenceReady(data);
          break;
        case 'reference_error':
          onReferenceErrorEvent(data);
          break;
        case 'recording_started':
          onRecordingStarted();
          break;
        case 'recording_stopped':
          onRecordingStopped();
          break;
      }
    };

    socket.on('connect', onConnect);
    socket.on('disconnect', onDisconnect);
    socket.on('connect_error', onConnectError);
    socket.on('message', onMessage); // Handles websocket.py _emit events
    
    // Direct socketio events
    socket.on('reference_progress', onReferenceProgress);
    socket.on('reference_analysis_complete', onReferenceAnalysisComplete);
    socket.on('reference_error', onReferenceErrorEvent);

    connectSocket();

    return () => {
      socket.off('connect', onConnect);
      socket.off('disconnect', onDisconnect);
      socket.off('connect_error', onConnectError);
      socket.off('message', onMessage);
      socket.off('reference_progress', onReferenceProgress);
      socket.off('reference_analysis_complete', onReferenceAnalysisComplete);
      socket.off('reference_error', onReferenceErrorEvent);
      disconnectSocket();
    };
  }, []);

  return {
    status,
    lastFrameResult,
    isReferenceReady,
    referenceMeta,
    referenceError,
    isRecordingByBackend,
    referenceProgress,
    socket: getSocket()
  };
}

