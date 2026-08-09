import { useEffect, useState } from 'react';

interface ContinuityScoreProps {
  score: number;
  status: string;
}

export function ContinuityScore({ score, status }: ContinuityScoreProps) {
  const [displayScore, setDisplayScore] = useState(0);

  // Smooth score transition
  useEffect(() => {
    let start = displayScore;
    const end = score;
    const duration = 250;
    let startTime: number | null = null;

    const step = (timestamp: number) => {
      if (!startTime) startTime = timestamp;
      const progress = Math.min((timestamp - startTime) / duration, 1);
      const easeProgress = 1 - Math.pow(1 - progress, 3);
      setDisplayScore(start + (end - start) * easeProgress);

      if (progress < 1) {
        requestAnimationFrame(step);
      } else {
        setDisplayScore(end);
      }
    };

    requestAnimationFrame(step);
  }, [score]);

  const radius = 70;
  const stroke = 10;
  const normalizedRadius = radius - stroke * 2;
  const circumference = normalizedRadius * 2 * Math.PI;
  const strokeDashoffset = circumference - (displayScore / 100) * circumference;

  const getBadgeStyle = (s: number) => {

    if (s >= 85) return 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30 shadow-emerald-950/40';
    if (s >= 70) return 'bg-amber-500/10 text-amber-400 border-amber-500/30 shadow-amber-950/40';
    return 'bg-purple-500/10 text-purple-300 border-purple-500/30 shadow-purple-950/40';
  };

  return (
    <div className="flex flex-col items-center justify-center p-6 glass-panel border border-white/10 rounded-3xl shadow-2xl relative overflow-hidden group">
      {/* Background glow */}
      <div className="absolute -top-12 -right-12 w-32 h-32 bg-purple-500/10 rounded-full blur-2xl pointer-events-none"></div>

      <h3 className="text-xs font-extrabold tracking-widest text-purple-300 uppercase mb-4 flex items-center gap-1.5">
        <span className="w-2 h-2 rounded-full bg-purple-400 animate-pulse"></span>
        <span>Continuity Score</span>
      </h3>

      {/* SVG Ring */}
      <div className="relative flex items-center justify-center mb-4">
        <svg
          height={radius * 2}
          width={radius * 2}
          className="transform -rotate-90 drop-shadow-[0_0_15px_rgba(139,92,246,0.25)]"
        >
          <defs>
            <linearGradient id="scoreGradient" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stopColor="#c084fc" />
              <stop offset="50%" stopColor="#8b5cf6" />
              <stop offset="100%" stopColor="#06b6d4" />
            </linearGradient>
          </defs>
          {/* Background circle */}
          <circle
            stroke="rgba(255,255,255,0.06)"
            fill="transparent"
            strokeWidth={stroke}
            r={normalizedRadius}
            cx={radius}
            cy={radius}
          />
          {/* Progress circle */}
          <circle
            stroke="url(#scoreGradient)"
            fill="transparent"
            strokeWidth={stroke}
            strokeDasharray={circumference + ' ' + circumference}
            style={{ strokeDashoffset, transition: 'stroke-dashoffset 0.15s ease-out' }}
            strokeLinecap="round"
            r={normalizedRadius}
            cx={radius}
            cy={radius}
          />
        </svg>
        
        {/* Score Value Display */}
        <div className="absolute flex flex-col items-center justify-center text-center">
          <span className="text-3xl font-extrabold text-white tracking-tight font-mono">
            {Math.round(displayScore)}
            <span className="text-lg font-medium text-purple-300">%</span>
          </span>
        </div>
      </div>

      {/* Dynamic Status Badge */}
      <div className={`px-4 py-1.5 rounded-full border text-xs font-bold tracking-wider uppercase shadow-lg transition-all duration-300 ${getBadgeStyle(displayScore)}`}>
        {status}
      </div>
    </div>
  );
}
