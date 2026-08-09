import { useEffect, useState } from 'react';
import { AlertCircle, CheckCircle2, Info, X } from 'lucide-react';
import { cn } from '../lib/utils';

export interface ToastMessage {
  id: string;
  message: string;
  type: 'error' | 'info' | 'success';
}

interface ToastProps {
  toast: ToastMessage;
  onDismiss: (id: string) => void;
}

export function Toast({ toast, onDismiss }: ToastProps) {
  const [isClosing, setIsClosing] = useState(false);

  useEffect(() => {
    const timer = setTimeout(() => {
      handleClose();
    }, 4500);
    return () => clearTimeout(timer);
  }, []);

  const handleClose = () => {
    setIsClosing(true);
    setTimeout(() => {
      onDismiss(toast.id);
    }, 250);
  };

  return (
    <div 
      className={cn(
        "flex items-center justify-between p-4 mb-3 rounded-2xl shadow-2xl border max-w-sm w-full pointer-events-auto transition-all duration-300 transform backdrop-blur-2xl",
        isClosing ? "opacity-0 translate-y-2 scale-95" : "opacity-100 translate-y-0 scale-100",
        toast.type === 'error' 
          ? "bg-rose-950/80 border-rose-500/40 text-rose-200 shadow-rose-950/40" 
          : toast.type === 'success' 
            ? "bg-emerald-950/80 border-emerald-500/40 text-emerald-200 shadow-emerald-950/40" 
            : "bg-surface/90 border-white/10 text-white shadow-purple-950/30"
      )}
    >
      <div className="flex items-center space-x-3 pr-2">
        {toast.type === 'error' && <AlertCircle size={18} className="text-rose-400 flex-shrink-0" />}
        {toast.type === 'success' && <CheckCircle2 size={18} className="text-emerald-400 flex-shrink-0" />}
        {toast.type === 'info' && <Info size={18} className="text-purple-400 flex-shrink-0" />}
        
        <p className="text-xs font-semibold tracking-wide leading-snug">
          {toast.message}
        </p>
      </div>

      <button 
        onClick={handleClose} 
        className="p-1 rounded-xl opacity-70 hover:opacity-100 hover:bg-white/10 transition-all cursor-pointer flex-shrink-0"
        aria-label="Close notification"
      >
        <X size={15} />
      </button>
    </div>
  );
}
