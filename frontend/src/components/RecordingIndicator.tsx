import { useEffect, useState } from 'react';

interface RecordingIndicatorProps {
  isRecording: boolean;
  elapsedSeconds?: number;
}

export function RecordingIndicator({ isRecording, elapsedSeconds }: RecordingIndicatorProps) {
  const [localSeconds, setLocalSeconds] = useState(0);

  useEffect(() => {
    let interval: number | null = null;
    if (isRecording && elapsedSeconds === undefined) {
      setLocalSeconds(0);
      interval = window.setInterval(() => {
        setLocalSeconds(s => s + 1);
      }, 1000);
    }
    return () => {
      if (interval) clearInterval(interval);
    };
  }, [isRecording, elapsedSeconds]);

  if (!isRecording) return null;

  const currentSecs = elapsedSeconds !== undefined ? elapsedSeconds : localSeconds;

  const formatTime = (totalSeconds: number) => {
    const mins = Math.floor(totalSeconds / 60);
    const secs = totalSeconds % 60;
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };

  return (
    <div className="absolute top-4 sm:top-6 flex items-center justify-center w-full z-40 pointer-events-none px-4">
      <div className="flex items-center space-x-3 bg-black/85 backdrop-blur-xl px-5 py-2.5 rounded-full border border-rose-500/40 shadow-2xl shadow-rose-950/80">
        <div className="w-3.5 h-3.5 rounded-full bg-rose-500 animate-pulse shadow-[0_0_12px_rgba(244,63,94,0.9)]"></div>
        <span className="text-white font-mono font-extrabold tracking-widest text-base sm:text-lg">
          REC {formatTime(currentSecs)}
        </span>
      </div>
    </div>
  );
}
