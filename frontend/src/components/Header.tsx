import { Settings, Sparkles, Sliders } from 'lucide-react';
import { ConnectionStatus } from './ConnectionStatus';
import type { ConnectionStatus as ConnectionStatusType } from '../types/realtime';

interface HeaderProps {
  status: ConnectionStatusType;
  onSettingsClick: () => void;
  onTestBrowserRecordingClick?: () => void;
}

export function Header({ status, onSettingsClick, onTestBrowserRecordingClick }: HeaderProps) {
  return (
    <header className="sticky top-0 z-50 w-full border-b border-white/10 bg-background/70 backdrop-blur-xl transition-all duration-300">
      <div className="max-w-[1500px] mx-auto px-4 md:px-8 py-3.5 flex items-center justify-between gap-3">
        
        {/* Brand Logo & Name */}
        <div className="flex items-center space-x-3 group cursor-pointer">
          <div className="relative flex items-center justify-center w-10 h-10 rounded-xl bg-gradient-to-tr from-purple-600 via-indigo-600 to-violet-400 p-[1px] shadow-lg shadow-purple-950/50">
            <div className="w-full h-full bg-surface rounded-[11px] flex items-center justify-center relative overflow-hidden">
              {/* Orbital Pulsing Ring */}
              <div className="absolute inset-0 bg-gradient-to-r from-purple-500/20 to-indigo-500/20 animate-pulse-slow"></div>
              <Sparkles size={20} className="text-purple-400 relative z-10 transition-transform duration-300 group-hover:scale-110" />
            </div>
          </div>
          
          <div className="flex flex-col">
            <div className="flex items-center space-x-2">
              <h1 className="text-lg md:text-xl font-extrabold tracking-wider bg-gradient-to-r from-white via-gray-100 to-purple-200 bg-clip-text text-transparent">
                FLOW THROUGH
              </h1>
              <span className="hidden sm:inline-block px-2 py-0.5 text-[10px] font-bold tracking-wider text-purple-300 bg-purple-500/10 border border-purple-500/20 rounded-full uppercase">
                AI Studio
              </span>
            </div>
            <p className="text-[10px] md:text-xs text-purple-400/80 font-medium tracking-widest uppercase">
              AI Continuity Assistant
            </p>
          </div>
        </div>

        {/* Header Right Actions */}
        <div className="flex items-center space-x-2 sm:space-x-4">
          {onTestBrowserRecordingClick && (
            <button
              onClick={onTestBrowserRecordingClick}
              className="hidden lg:flex items-center space-x-1.5 px-3 py-1.5 bg-purple-500/10 hover:bg-purple-500/20 text-purple-300 border border-purple-500/30 rounded-xl text-xs font-semibold transition-all cursor-pointer shadow-sm"
            >
              <Sliders size={14} />
              <span>TEST DIAGNOSTIC</span>
            </button>
          )}

          <ConnectionStatus status={status} />

          <button 
            onClick={onSettingsClick}
            className="btn-icon"
            aria-label="Settings"
            title="Studio Settings"
          >
            <Settings size={20} className="text-gray-300 hover:text-white transition-colors" />
          </button>
        </div>

      </div>
    </header>
  );
}
