import { Activity } from 'lucide-react';
import { useState } from 'react';

interface PerformanceStatsProps {
  fps?: number;
  latencyMs?: number;
}

export function PerformanceStats({ fps = 0, latencyMs = 0 }: PerformanceStatsProps) {
  const [expanded, setExpanded] = useState(false);

  if (!expanded) {
    return (
      <button 
        onClick={() => setExpanded(true)}
        className="fixed bottom-4 right-4 bg-surface/50 backdrop-blur-md border border-surfaceBorder rounded-full p-2 text-gray-500 hover:text-white transition-colors z-50"
        title="Performance Stats"
      >
        <Activity size={16} />
      </button>
    );
  }

  return (
    <div 
      className="fixed bottom-4 right-4 bg-surface/80 backdrop-blur-md border border-surfaceBorder rounded-lg p-3 text-xs font-mono text-gray-300 z-50 cursor-pointer shadow-lg hover:bg-surface transition-colors"
      onClick={() => setExpanded(false)}
    >
      <div className="flex flex-col space-y-1">
        <div className="flex justify-between space-x-4">
          <span className="text-gray-500">AI FPS:</span>
          <span className={fps < 10 ? 'text-warning' : 'text-success'}>
            {fps.toFixed(1)}
          </span>
        </div>
        <div className="flex justify-between space-x-4">
          <span className="text-gray-500">Latency:</span>
          <span className={latencyMs > 150 ? 'text-danger' : latencyMs > 100 ? 'text-warning' : 'text-success'}>
            {latencyMs}ms
          </span>
        </div>
      </div>
    </div>
  );
}
