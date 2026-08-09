import { FlipHorizontal, Mic, MicOff, Settings2, Video, VideoOff, Ghost } from 'lucide-react';
import { cn } from '../lib/utils';

interface CameraControlsProps {
  isRecording: boolean;
  canRecord: boolean;
  onRecordClick: () => void;
  mirror: boolean;
  onMirrorToggle: () => void;
  micEnabled: boolean;
  onMicToggle: () => void;
  cameraEnabled: boolean;
  onCameraToggle: () => void;
  onSettingsClick: () => void;
  ghostMode?: boolean;
  onGhostToggle?: () => void;
  ghostOpacity?: number;
  onGhostOpacityChange?: (val: number) => void;
}

export function CameraControls({
  isRecording,
  canRecord,
  onRecordClick,
  mirror,
  onMirrorToggle,
  micEnabled,
  onMicToggle,
  cameraEnabled,
  onCameraToggle,
  onSettingsClick,
  ghostMode,
  onGhostToggle,
  ghostOpacity = 45,
  onGhostOpacityChange
}: CameraControlsProps) {
  return (
    <div className="flex flex-col space-y-4 p-4 md:p-6 glass-panel rounded-3xl mt-4 border border-white/10 shadow-2xl backdrop-blur-2xl">
      
      {/* Ghost Opacity Slider Bar (Section 6 & 16) */}
      {ghostMode !== undefined && onGhostOpacityChange && (
        <div className={cn(
          "flex items-center justify-between w-full max-w-md mx-auto px-4 py-2 rounded-full glass-pill border border-purple-500/20 transition-all duration-300",
          !ghostMode && "opacity-40 pointer-events-none"
        )}>
          <div className="flex items-center space-x-2 mr-3">
            <Ghost size={14} className="text-purple-400" />
            <span className="text-xs font-semibold tracking-wider text-gray-300">GHOST OPACITY</span>
          </div>
          <input 
            type="range" 
            min="0" 
            max="100" 
            value={ghostOpacity} 
            onChange={(e) => onGhostOpacityChange(parseInt(e.target.value))}
            className="flex-1 accent-purple-500 h-1.5 bg-white/10 rounded-full appearance-none outline-none cursor-pointer"
            aria-label="Ghost Opacity"
          />
          <span className="text-xs font-mono font-bold text-purple-300 ml-3 min-w-[36px] text-right">
            {ghostOpacity}%
          </span>
        </div>
      )}

      {/* Floating Control Dock */}
      <div className="flex flex-wrap items-center justify-center gap-3 sm:gap-5">
        
        {/* Ghost Toggle */}
        {ghostMode !== undefined && onGhostToggle && (
          <button 
            onClick={onGhostToggle}
            className={cn(
              "btn-icon rounded-2xl w-12 h-12 relative transition-all duration-300",
              ghostMode ? "bg-purple-500/20 text-purple-300 border-purple-500/40 shadow-lg shadow-purple-950/40" : "text-gray-400"
            )}
            aria-label="Toggle Ghost Mode"
            title="Toggle Ghost Alignment"
          >
            <Ghost size={20} />
            {ghostMode && (
              <span className="absolute -top-1 -right-1 w-3 h-3 bg-purple-400 rounded-full border-2 border-background animate-pulse"></span>
            )}
          </button>
        )}

        {/* Mirror Toggle */}
        <button 
          onClick={onMirrorToggle}
          className={cn(
            "btn-icon rounded-2xl w-12 h-12 transition-all duration-300",
            mirror ? "bg-white/10 text-white border-white/20" : "text-gray-400"
          )}
          aria-label="Mirror Camera"
          title="Mirror Camera View"
        >
          <FlipHorizontal size={20} />
        </button>

        {/* Microphone Toggle */}
        <button 
          onClick={onMicToggle}
          className={cn(
            "btn-icon rounded-2xl w-12 h-12 transition-all duration-300",
            !micEnabled ? "text-danger bg-danger/10 border-danger/30" : "text-gray-300"
          )}
          aria-label={micEnabled ? "Mute Microphone" : "Unmute Microphone"}
          title={micEnabled ? "Mute Microphone" : "Unmute Microphone"}
        >
          {micEnabled ? <Mic size={20} /> : <MicOff size={20} />}
        </button>

        {/* Main Action — Record Button (Section 11: 64px hero target) */}
        <button
          onClick={onRecordClick}
          disabled={!canRecord && !isRecording}
          aria-label={isRecording ? "Stop Recording" : "Start Recording"}
          className={cn(
            "relative group w-16 h-16 sm:w-20 sm:h-20 rounded-full flex items-center justify-center border-4 transition-all duration-300 shadow-xl cursor-pointer min-h-[52px]",
            isRecording 
              ? "border-rose-500/40 bg-rose-500/10 shadow-rose-950/50 animate-pulse" 
              : canRecord 
                ? "border-purple-500/50 bg-gradient-to-tr from-purple-600/30 to-indigo-600/30 hover:border-purple-400 hover:scale-105 shadow-purple-950/50" 
                : "border-white/10 bg-white/5 opacity-40 cursor-not-allowed"
          )}
        >
          {/* Inner Record Symbol */}
          <div className={cn(
            "transition-all duration-300 shadow-md",
            isRecording 
              ? "w-7 h-7 sm:w-8 sm:h-8 rounded-lg bg-rose-500" 
              : "w-10 h-10 sm:w-12 sm:h-12 rounded-full bg-gradient-to-tr from-purple-500 to-indigo-400 group-hover:scale-105"
          )} />
        </button>

        {/* Camera Toggle */}
        <button 
          onClick={onCameraToggle}
          className={cn(
            "btn-icon rounded-2xl w-12 h-12 transition-all duration-300",
            !cameraEnabled ? "text-danger bg-danger/10 border-danger/30" : "text-gray-300"
          )}
          aria-label={cameraEnabled ? "Turn Off Camera" : "Turn On Camera"}
          title={cameraEnabled ? "Turn Off Camera" : "Turn On Camera"}
        >
          {cameraEnabled ? <Video size={20} /> : <VideoOff size={20} />}
        </button>

        {/* Settings Button */}
        <button 
          onClick={onSettingsClick}
          className="btn-icon rounded-2xl w-12 h-12 transition-all duration-300"
          aria-label="Studio Settings"
          title="Studio Settings"
        >
          <Settings2 size={20} />
        </button>

      </div>
    </div>
  );
}
