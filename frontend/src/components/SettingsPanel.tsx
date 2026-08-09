import { X, Sliders } from 'lucide-react';
import type { Settings } from '../types/realtime';

interface SettingsPanelProps {
  settings: Settings;
  onUpdate: (newSettings: Partial<Settings>) => void;
  onClose: () => void;
}

export function SettingsPanel({ settings, onUpdate, onClose }: SettingsPanelProps) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-md px-4 py-6">
      <div className="glass-panel w-full max-w-md border border-white/10 rounded-3xl shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between p-5 border-b border-white/10 bg-white/[0.02]">
          <div className="flex items-center space-x-2">
            <Sliders size={18} className="text-purple-400" />
            <h2 className="text-lg font-extrabold text-white tracking-wide">Studio Settings</h2>
          </div>
          <button 
            onClick={onClose} 
            className="p-2 rounded-2xl hover:bg-white/10 text-gray-400 hover:text-white transition-all cursor-pointer"
            aria-label="Close settings"
          >
            <X size={20} />
          </button>
        </div>
        
        <div className="p-6 space-y-6 max-h-[70vh] overflow-y-auto">
          {/* Feature Switches */}
          <div className="space-y-5">
            <h3 className="text-xs font-extrabold tracking-widest text-purple-300 uppercase">
              Core Capabilities
            </h3>
            
            {/* Developer Mode */}
            <label className="flex items-center justify-between cursor-pointer group">
              <div>
                <div className="text-sm font-semibold text-white group-hover:text-purple-300 transition-colors">
                  Developer Mode (AI Overlay)
                </div>
                <div className="text-xs text-gray-400">Render annotated AI skeleton frames</div>
              </div>
              <div className={`w-12 h-6.5 rounded-full transition-all ${settings.developerMode ? 'bg-purple-600' : 'bg-white/10'} relative border border-white/10`}>
                <div className={`absolute top-0.5 left-0.5 w-5 h-5 rounded-full bg-white transition-transform ${settings.developerMode ? 'translate-x-5.5' : 'translate-x-0'}`}></div>
              </div>
              <input type="checkbox" className="sr-only" checked={settings.developerMode} onChange={(e) => onUpdate({ developerMode: e.target.checked })} />
            </label>

            {/* Ghost Mode */}
            <label className="flex items-center justify-between cursor-pointer group">
              <div>
                <div className="text-sm font-semibold text-white group-hover:text-purple-300 transition-colors">
                  Ghost Overlay Mode
                </div>
                <div className="text-xs text-gray-400">Display reference frame ghost alignment</div>
              </div>
              <div className={`w-12 h-6.5 rounded-full transition-all ${settings.ghostMode ? 'bg-purple-600' : 'bg-white/10'} relative border border-white/10`}>
                <div className={`absolute top-0.5 left-0.5 w-5 h-5 rounded-full bg-white transition-transform ${settings.ghostMode ? 'translate-x-5.5' : 'translate-x-0'}`}></div>
              </div>
              <input type="checkbox" className="sr-only" checked={settings.ghostMode} onChange={(e) => onUpdate({ ghostMode: e.target.checked })} />
            </label>

            {/* Mirror Camera */}
            <label className="flex items-center justify-between cursor-pointer group">
              <div>
                <div className="text-sm font-semibold text-white group-hover:text-purple-300 transition-colors">
                  Mirror Camera Feed
                </div>
                <div className="text-xs text-gray-400">Horizontally flip preview display</div>
              </div>
              <div className={`w-12 h-6.5 rounded-full transition-all ${settings.mirrorCamera ? 'bg-purple-600' : 'bg-white/10'} relative border border-white/10`}>
                <div className={`absolute top-0.5 left-0.5 w-5 h-5 rounded-full bg-white transition-transform ${settings.mirrorCamera ? 'translate-x-5.5' : 'translate-x-0'}`}></div>
              </div>
              <input type="checkbox" className="sr-only" checked={settings.mirrorCamera} onChange={(e) => onUpdate({ mirrorCamera: e.target.checked })} />
            </label>

            {/* Auto Record */}
            <label className="flex items-center justify-between cursor-pointer group">
              <div>
                <div className="text-sm font-semibold text-white group-hover:text-purple-300 transition-colors">
                  Auto Record Trigger
                </div>
                <div className="text-xs text-gray-400">Start countdown when 85% match is met</div>
              </div>
              <div className={`w-12 h-6.5 rounded-full transition-all ${settings.autoRecord ? 'bg-emerald-500' : 'bg-white/10'} relative border border-white/10`}>
                <div className={`absolute top-0.5 left-0.5 w-5 h-5 rounded-full bg-white transition-transform ${settings.autoRecord ? 'translate-x-5.5' : 'translate-x-0'}`}></div>
              </div>
              <input type="checkbox" className="sr-only" checked={settings.autoRecord} onChange={(e) => onUpdate({ autoRecord: e.target.checked })} />
            </label>
          </div>

          {/* Quality Selector */}
          <div className="space-y-4 pt-2 border-t border-white/10">
            <h3 className="text-xs font-extrabold tracking-widest text-purple-300 uppercase">
              Analysis Quality Profile
            </h3>
            <div className="grid grid-cols-3 gap-2">
              {['Performance', 'Balanced', 'Quality'].map(q => (
                <button
                  key={q}
                  onClick={() => onUpdate({ analysisQuality: q as any })}
                  className={`py-2.5 text-xs font-bold rounded-2xl border transition-all cursor-pointer ${
                    settings.analysisQuality === q 
                      ? 'bg-purple-600/30 border-purple-400 text-white shadow-lg shadow-purple-950/40' 
                      : 'bg-white/5 border-white/10 text-gray-400 hover:border-white/20'
                  }`}
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        </div>
        
        <div className="p-5 border-t border-white/10 bg-white/[0.02]">
          <button onClick={onClose} className="btn-primary w-full text-center min-h-[48px]">
            Save & Close
          </button>
        </div>
      </div>
    </div>
  );
}
