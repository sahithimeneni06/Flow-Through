import { useEffect, useState } from 'react';

interface CountdownProps {
  onComplete: () => void;
}

export function Countdown({ onComplete }: CountdownProps) {
  const [count, setCount] = useState(3);
  const [isVisible, setIsVisible] = useState(true);

  useEffect(() => {
    if (count > 0) {
      const timer = setTimeout(() => {
        setCount(c => c - 1);
      }, 1000);
      return () => clearTimeout(timer);
    } else {
      setIsVisible(false);
      // Small delay before calling onComplete to allow fade out
      const completeTimer = setTimeout(() => {
        onComplete();
      }, 300);
      return () => clearTimeout(completeTimer);
    }
  }, [count, onComplete]);

  if (!isVisible) return null;

  return (
    <div className="absolute inset-0 z-50 flex items-center justify-center bg-black/50 backdrop-blur-sm transition-opacity duration-300">
      <div 
        key={count} 
        className="text-[15rem] font-bold text-white tracking-tighter shadow-black drop-shadow-2xl animate-[ping_1s_cubic-bezier(0,0,0.2,1)_infinite] opacity-90"
        style={{ animationDuration: '1s', animationIterationCount: 1, animationName: 'pop' }}
      >
        {count}
      </div>
      <style>{`
        @keyframes pop {
          0% { transform: scale(0.5); opacity: 0; }
          50% { transform: scale(1.1); opacity: 1; }
          100% { transform: scale(1); opacity: 0; }
        }
      `}</style>
    </div>
  );
}
