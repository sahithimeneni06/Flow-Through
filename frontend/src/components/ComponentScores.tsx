import { User, Activity, Smile, Layers } from 'lucide-react';
import type { ComponentScores as Scores, ActiveFeatures } from '../types/realtime';

interface ComponentScoresProps {
  scores: Scores;
  activeFeatures?: ActiveFeatures;
}

export function ComponentScores({ scores, activeFeatures }: ComponentScoresProps) {
  const activeItems = [
    { 
      label: 'Pose', 
      value: scores.pose, 
      active: activeFeatures?.pose ?? true,
      icon: User,
      gradient: 'from-purple-500 via-violet-500 to-indigo-400'
    },
    { 
      label: 'Motion', 
      value: scores.motion, 
      active: activeFeatures?.motion ?? true,
      icon: Activity,
      gradient: 'from-indigo-500 via-cyan-500 to-teal-400'
    },
    { 
      label: 'Face', 
      value: scores.face, 
      active: activeFeatures?.face ?? true,
      icon: Smile,
      gradient: 'from-fuchsia-500 via-purple-500 to-pink-400'
    },
  ];

  const inactiveItems = [
    { label: 'Hands', active: activeFeatures?.hand ?? false },
    { label: 'Expression', active: activeFeatures?.expression ?? false },
    { label: 'Lighting', active: activeFeatures?.lighting ?? false },
    { label: 'Background', active: activeFeatures?.background ?? false },
  ];

  return (
    <div className="glass-panel p-6 flex flex-col space-y-5 border border-white/10 rounded-3xl shadow-xl">
      <div>
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center space-x-2">
            <Layers size={14} className="text-purple-400" />
            <h3 className="text-xs font-extrabold tracking-widest text-purple-300 uppercase">
              Feature Breakdown
            </h3>
          </div>
          <span className="text-[10px] font-bold text-emerald-400 bg-emerald-500/10 border border-emerald-500/20 px-2.5 py-0.5 rounded-full uppercase tracking-wider">
            3 Active
          </span>
        </div>

        {/* Active Features */}
        <div className="space-y-4">
          {activeItems.map((item) => {
            const Icon = item.icon;
            const scoreVal = Math.round(item.value);
            return (
              <div key={item.label} className="flex flex-col space-y-1.5">
                <div className="flex justify-between items-center text-xs">
                  <div className="flex items-center space-x-2 text-gray-200">
                    <Icon size={14} className="text-purple-300" />
                    <span className="font-semibold tracking-wide">{item.label}</span>
                  </div>
                  <span className="font-mono font-bold text-white text-sm">
                    {scoreVal}%
                  </span>
                </div>

                <div className="w-full bg-white/5 rounded-full h-2 overflow-hidden border border-white/5 p-0.5">
                  <div 
                    className={`h-full rounded-full bg-gradient-to-r ${item.gradient} transition-all duration-300 ease-out shadow-sm`} 
                    style={{ 
                      width: `${Math.max(0, Math.min(100, item.value))}%`
                    }}
                  ></div>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Inactive Features */}
      <div className="border-t border-white/10 pt-4">
        <h4 className="text-[10px] font-extrabold tracking-widest text-gray-400 uppercase mb-2.5">
          Inactive Pipeline Modules
        </h4>
        <div className="grid grid-cols-2 gap-2">
          {inactiveItems.map((item) => (
            <div 
              key={item.label} 
              className="flex items-center justify-between bg-white/[0.02] border border-white/5 px-3 py-1.5 rounded-xl"
            >
              <span className="text-[11px] font-medium text-gray-400">{item.label}</span>
              <span className="text-[9px] font-semibold text-gray-400 bg-white/5 px-1.5 py-0.5 rounded-md uppercase">
                Not Active
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
