import { Check, Video, ArrowRight, RefreshCw } from 'lucide-react';

interface ReferencePreviewProps {
  filename: string;
  onConfirm: () => void;
  onCancel: () => void;
}

export function ReferencePreview({ filename, onConfirm, onCancel }: ReferencePreviewProps) {
  return (
    <div className="flex flex-col items-center justify-center min-h-[65vh] px-4 py-8">
      <div className="glass-panel w-full max-w-xl p-8 sm:p-10 relative overflow-hidden border border-white/10 rounded-3xl shadow-2xl">
        {/* Glow backdrop */}
        <div className="absolute -top-20 -right-20 w-64 h-64 bg-emerald-500/10 rounded-full blur-3xl pointer-events-none"></div>

        <div className="flex flex-col items-center text-center relative z-10">
          <div className="w-16 h-16 rounded-2xl bg-emerald-500/20 border border-emerald-500/40 flex items-center justify-center mb-6 shadow-xl shadow-emerald-950/40">
            <Check size={32} className="text-emerald-400" />
          </div>
          
          <h2 className="text-2xl sm:text-3xl font-extrabold text-white mb-2 tracking-tight">
            Reference Analyzed
          </h2>
          
          <div className="flex items-center space-x-2 text-gray-300 mb-8 bg-white/5 px-4 py-2 rounded-xl border border-white/10 shadow-sm max-w-full">
            <Video size={16} className="text-purple-400 flex-shrink-0" />
            <span className="truncate max-w-[240px] text-xs font-mono font-medium">{filename}</span>
          </div>

          <div className="w-full bg-white/[0.02] rounded-2xl p-5 mb-8 border border-white/5 text-left">
            <h3 className="text-xs font-extrabold tracking-widest text-purple-300 uppercase mb-3 flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-emerald-400"></span>
              <span>Extraction Profile Complete</span>
            </h3>
            <div className="grid grid-cols-2 gap-2.5">
              {['Exact Last Frame', 'Pose Keypoints', 'Motion Flow', 'Face Envelope'].map((item) => (
                <div key={item} className="flex items-center text-xs font-semibold text-gray-200">
                  <Check size={14} className="text-emerald-400 mr-2 flex-shrink-0" />
                  <span>{item}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="flex flex-col sm:flex-row gap-3 w-full">
            <button 
              onClick={onCancel}
              className="btn-secondary flex-1 min-h-[48px]"
            >
              <RefreshCw size={16} />
              <span>Choose Different</span>
            </button>
            <button 
              onClick={onConfirm}
              className="btn-primary flex-1 shadow-lg shadow-purple-950/50 min-h-[48px]"
            >
              <span>Start Camera & Studio</span>
              <ArrowRight size={16} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
