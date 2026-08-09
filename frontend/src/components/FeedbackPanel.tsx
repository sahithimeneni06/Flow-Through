import { Sparkles, Target } from 'lucide-react';

interface FeedbackPanelProps {
  feedback?: string;
  weakestComponent?: string;
}

export function FeedbackPanel({ feedback, weakestComponent }: FeedbackPanelProps) {
  return (
    <div 
      className="glass-panel p-5 border border-white/10 rounded-3xl shadow-xl flex flex-col justify-between transition-all duration-300 relative overflow-hidden"
      aria-live="polite"
    >
      {/* Accent Background Glow */}
      <div className="absolute top-0 right-0 w-24 h-24 bg-purple-500/10 rounded-full blur-xl pointer-events-none"></div>

      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center space-x-2">
          <div className="w-6 h-6 rounded-lg bg-purple-500/20 flex items-center justify-center border border-purple-500/30">
            <Sparkles size={13} className="text-purple-400" />
          </div>
          <h3 className="text-xs font-extrabold tracking-widest text-purple-300 uppercase">
            AI Guidance
          </h3>
        </div>

        {weakestComponent && (
          <span className="px-2.5 py-1 rounded-full text-[10px] font-bold tracking-wider text-purple-300 bg-purple-500/10 border border-purple-500/20 uppercase shadow-sm">
            Focus: {weakestComponent}
          </span>
        )}
      </div>
      
      {feedback ? (
        <p className="text-sm font-semibold text-white leading-relaxed tracking-wide">
          {feedback}
        </p>
      ) : (
        <div className="flex items-center space-x-2 text-emerald-400 py-1">
          <Target size={16} />
          <p className="text-xs font-bold tracking-wider uppercase">
            Pose & Motion Aligned
          </p>
        </div>
      )}
    </div>
  );
}
