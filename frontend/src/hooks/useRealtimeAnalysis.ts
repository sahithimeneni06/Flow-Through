import { useEffect, useRef } from 'react';
import { sendFrame } from '../lib/socket';
import type { FrameResult } from '../types/realtime';

interface UseRealtimeAnalysisProps {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  isActive: boolean;
  targetFps?: number; 
  lastFrameResult: FrameResult | null;
  onMatchStable?: () => void;
}

export function useRealtimeAnalysis({ 
  videoRef, 
  isActive, 
  targetFps = 12,
  lastFrameResult,
  onMatchStable
}: UseRealtimeAnalysisProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const requestRef = useRef<number>(0);
  const lastFrameTimeRef = useRef<number>(0);
  
  const matchingSinceRef = useRef<number | null>(null);
  const matchTriggeredRef = useRef<boolean>(false);

  // Temporal match state machine (Section 13 & 14)
  useEffect(() => {
    if (!isActive || !lastFrameResult) return;

    const { continuity_score } = lastFrameResult;
    const MATCH_THRESHOLD = 85.0;
    const MATCH_HOLD_MS = 800;

    if (continuity_score >= MATCH_THRESHOLD) {
      if (matchingSinceRef.current === null) {
        matchingSinceRef.current = performance.now();
      } else if (performance.now() - matchingSinceRef.current >= MATCH_HOLD_MS) {
        if (!matchTriggeredRef.current) {
          matchTriggeredRef.current = true;
          if (onMatchStable) {
            onMatchStable();
          }
        }
      }
    } else {
      matchingSinceRef.current = null;
    }
  }, [lastFrameResult, isActive, onMatchStable]);

  useEffect(() => {
    if (!isActive) {
      matchingSinceRef.current = null;
      matchTriggeredRef.current = false;
    }
  }, [isActive]);


  useEffect(() => {
    // Create an off-screen canvas once
    if (!canvasRef.current) {
      canvasRef.current = document.createElement('canvas');
    }
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');

    const loop = (time: number) => {
      if (!isActive || !videoRef.current) {
        requestRef.current = requestAnimationFrame(loop);
        return;
      }

      const video = videoRef.current;
      
      // Ensure video is playing
      if (video.readyState === video.HAVE_ENOUGH_DATA) {
        const frameInterval = 1000 / targetFps;
        
        if (time - lastFrameTimeRef.current >= frameInterval) {
          // Target frame size: 640x360 or 640x480 max
          const MAX_WIDTH = 640;
          let width = video.videoWidth;
          let height = video.videoHeight;
          if (width > MAX_WIDTH) {
             height = Math.floor(height * (MAX_WIDTH / width));
             width = MAX_WIDTH;
          }

          if (canvas.width !== width || canvas.height !== height) {
            canvas.width = width;
            canvas.height = height;
          }

          if (ctx) {
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            // 0.70 compression for performance per user requirement
            const dataUrl = canvas.toDataURL('image/jpeg', 0.70);
            sendFrame(dataUrl);
            lastFrameTimeRef.current = time;
          }
        }
      }
      
      requestRef.current = requestAnimationFrame(loop);
    };

    if (isActive) {
      requestRef.current = requestAnimationFrame(loop);
    }

    return () => {
      if (requestRef.current) {
        cancelAnimationFrame(requestRef.current);
      }
    };
  }, [isActive, videoRef, targetFps]);

  return {};
}
