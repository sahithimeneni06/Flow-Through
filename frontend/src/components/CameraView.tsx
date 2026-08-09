import { useEffect, useState } from 'react';
import { cn } from '../lib/utils';
import { Ghost, Sparkles, Video } from 'lucide-react';

interface CameraViewProps {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  stream: MediaStream | null;
  annotatedFrameUrl?: string;
  showAiOverlay: boolean;
  showGhostMode: boolean;
  ghostUrl?: string;
  ghostOpacity?: number;
  mirror: boolean;
  onVideoMetadataLoaded?: () => void;
  onGhostLoadStateChange?: (loaded: boolean) => void;
  debugHideCamera?: boolean;
  debugForceGhost100?: boolean;
}

export function CameraView({
  videoRef,
  stream,
  annotatedFrameUrl,
  showAiOverlay,
  showGhostMode,
  ghostUrl,
  ghostOpacity = 0.40,
  mirror,
  onVideoMetadataLoaded,
  onGhostLoadStateChange,
  debugHideCamera = false,
  debugForceGhost100 = false
}: CameraViewProps) {
  const [videoAspect, setVideoAspect] = useState<number>(16/9);
  
  useEffect(() => {
    if (videoRef.current && stream) {
      videoRef.current.srcObject = stream;
    }
  }, [stream, videoRef]);

  const handleLoadedMetadata = () => {
    if (videoRef.current) {
      setVideoAspect(videoRef.current.videoWidth / videoRef.current.videoHeight);
    }
    if (onVideoMetadataLoaded) {
      onVideoMetadataLoaded();
    }
  };

  const effectiveOpacity = debugForceGhost100 ? 1.0 : ghostOpacity;

  return (
    <div className="camera-viewport relative w-full h-full bg-black flex items-center justify-center overflow-hidden rounded-3xl border border-white/10 shadow-2xl">
      {/* Background cinematic grid pattern (Visual Layer) */}
      <div className="absolute inset-0 bg-[linear-gradient(rgba(255,255,255,0.02)_1px,transparent_1px),linear-gradient(90deg,rgba(255,255,255,0.02)_1px,transparent_1px)] bg-[size:50px_50px] pointer-events-none z-0"></div>

      {stream ? (
        <div 
          className="relative max-w-full max-h-full flex items-center justify-center w-full h-full"
          style={{ aspectRatio: videoAspect }}
        >
          {/* ========================================================= */}
          {/* LAYER 1: MEDIA LAYER (ONLY elements here get scaleX(-1))   */}
          {/* ========================================================= */}
          <div className="media-layer absolute inset-0 w-full h-full pointer-events-none z-10">
            {/* Live Camera Video */}
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              onLoadedMetadata={handleLoadedMetadata}
              className={cn(
                "camera-video absolute inset-0 w-full h-full object-cover object-center transition-transform duration-300 pointer-events-auto z-10",
                mirror ? "scale-x-[-1]" : "scale-x-100",
                debugHideCamera ? "opacity-0 pointer-events-none" : "opacity-100"
              )}
            />

            {/* Reference Ghost Overlay */}
            {showGhostMode && ghostUrl && (
              <img
                src={ghostUrl}
                alt="Reference Ghost"
                onLoad={() => {
                  console.log("[GHOST] CameraView img onLoad triggered", ghostUrl);
                  onGhostLoadStateChange?.(true);
                }}
                onError={(e) => {
                  console.error("[GHOST] CameraView img onError triggered", ghostUrl, e);
                  onGhostLoadStateChange?.(false);
                }}
                className={cn(
                  "ghost-frame absolute inset-0 w-full h-full object-cover object-center pointer-events-none transition-all duration-300 z-20",
                  mirror ? "scale-x-[-1]" : "scale-x-100"
                )}
                style={{ opacity: effectiveOpacity }}
              />
            )}

            {/* AI Skeleton Overlay Frame (Developer Mode) */}
            {showAiOverlay && annotatedFrameUrl && !debugHideCamera && (
              <img
                src={annotatedFrameUrl}
                alt="AI Skeleton Overlay"
                className={cn(
                  "ai-overlay-frame absolute inset-0 w-full h-full object-cover object-center mix-blend-screen opacity-90 transition-transform duration-300 z-15",
                  mirror ? "scale-x-[-1]" : "scale-x-100"
                )}
              />
            )}
          </div>

          {/* ========================================================= */}
          {/* LAYER 2: CAMERA VISUAL LAYER (Grid & Reticles - NO MIRROR) */}
          {/* ========================================================= */}
          <div className="camera-visual-layer absolute inset-0 pointer-events-none opacity-25 z-25" style={{ transform: 'none' }}>
            <div className="absolute top-1/3 left-0 right-0 h-px bg-white/40"></div>
            <div className="absolute top-2/3 left-0 right-0 h-px bg-white/40"></div>
            <div className="absolute left-1/3 top-0 bottom-0 w-px bg-white/40"></div>
            <div className="absolute left-2/3 top-0 bottom-0 w-px bg-white/40"></div>
          </div>

          {/* ========================================================= */}
          {/* LAYER 3: UI LAYER (Badges, Labels, Text - NEVER MIRRORED)  */}
          {/* ========================================================= */}
          <div className="ui-layer absolute inset-0 z-30 pointer-events-none p-4 flex flex-col justify-between" style={{ transform: 'none' }}>
            {/* Top Status Badges */}
            <div className="flex items-center space-x-2 pointer-events-auto">
              {showAiOverlay && (
                <div className="flex items-center space-x-1.5 bg-black/80 backdrop-blur-xl px-3.5 py-1.5 rounded-full border border-purple-500/40 shadow-lg shadow-purple-950/40">
                  <Sparkles size={14} className="text-purple-400" />
                  <span className="text-xs font-extrabold text-purple-300 tracking-wider uppercase">AI ACTIVE</span>
                </div>
              )}
              {showGhostMode && (
                <div className="flex items-center space-x-1.5 bg-black/80 backdrop-blur-xl px-3.5 py-1.5 rounded-full border border-purple-400/40 shadow-lg shadow-purple-950/40">
                  <Ghost size={14} className="text-purple-300" />
                  <span className="text-xs font-extrabold text-purple-200 tracking-wider uppercase">
                    {debugForceGhost100 ? "GHOST TEST (100%)" : `GHOST (${Math.round(effectiveOpacity * 100)}%)`}
                  </span>
                </div>
              )}
            </div>
          </div>

        </div>
      ) : (
        <div className="flex flex-col items-center justify-center text-gray-400 z-10 p-8 text-center">
          <div className="w-16 h-16 rounded-2xl bg-white/5 border border-white/10 flex items-center justify-center mb-4 shadow-xl">
            <Video size={28} className="text-purple-400 opacity-70" />
          </div>
          <h3 className="text-base font-bold text-white mb-1">Camera Stream Off</h3>
          <p className="text-xs text-gray-400 max-w-xs">Enable camera permissions or click the video button below to activate studio view.</p>
        </div>
      )}
    </div>
  );
}
