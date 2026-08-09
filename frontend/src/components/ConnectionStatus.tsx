import { WifiOff, Loader2 } from 'lucide-react';
import type { ConnectionStatus as StatusType } from '../types/realtime';
import { cn } from '../lib/utils';

interface ConnectionStatusProps {
  status: StatusType;
}

export function ConnectionStatus({ status }: ConnectionStatusProps) {
  const getStatusContent = () => {
    switch (status) {
      case 'connected':
        return (
          <>
            <span className="relative flex h-3 w-3 mr-2">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-success opacity-75"></span>
              <span className="relative inline-flex rounded-full h-3 w-3 bg-success"></span>
            </span>
            <span className="text-sm font-medium text-gray-300">Connected</span>
          </>
        );
      case 'connecting':
        return (
          <>
            <Loader2 className="w-4 h-4 mr-2 text-warning animate-spin" />
            <span className="text-sm font-medium text-gray-300">Connecting</span>
          </>
        );
      case 'disconnected':
      case 'error':
        return (
          <>
            <WifiOff className="w-4 h-4 mr-2 text-danger" />
            <span className="text-sm font-medium text-gray-300">Disconnected</span>
          </>
        );
    }
  };

  return (
    <div className={cn(
      "flex items-center px-3 py-1.5 rounded-full border bg-surface/50 transition-colors",
      status === 'connected' ? "border-success/20" : 
      status === 'connecting' ? "border-warning/20" : "border-danger/20"
    )}>
      {getStatusContent()}
    </div>
  );
}
