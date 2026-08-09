import type { FrameResult, ReferenceReadyPayload } from '../types/realtime';

interface DebugPanelProps {
  referenceMeta: ReferenceReadyPayload | null;
  lastFrameResult: FrameResult | null;
  ghostOpacity: number;
  ghostLoaded: boolean;
  resolvedGhostUrl?: string;
  ghostNaturalSize?: { width: number; height: number } | null;
  appStatus: string;
  isDebugGhostTestActive: boolean;
  onToggleGhostTest: () => void;
  onPrintDiagnostic?: () => void;
}

export function DebugPanel({
  referenceMeta,
  lastFrameResult,
  ghostOpacity,
  ghostLoaded,
  resolvedGhostUrl,
  ghostNaturalSize,
  appStatus,
  isDebugGhostTestActive,
  onToggleGhostTest,
  onPrintDiagnostic
}: DebugPanelProps) {
  const activeFeatures = lastFrameResult?.active_features || {
    pose: true,
    motion: true,
    face: true,
    hand: false,
    expression: false,
    lighting: false,
    background: false
  };

  return (
    <div className="fixed bottom-24 right-4 z-40 w-88 bg-black/95 backdrop-blur-md p-4 rounded-xl border border-primary/40 font-mono text-xs text-gray-200 shadow-2xl overflow-y-auto max-h-[75vh]">
      <div className="flex items-center justify-between border-b border-white/20 pb-2 mb-3">
        <span className="font-bold text-primary tracking-wider uppercase">GHOST DEBUG</span>
        <div className="flex space-x-2">
          {onPrintDiagnostic && (
            <button
              onClick={onPrintDiagnostic}
              className="px-2 py-1 bg-primary/20 text-primary border border-primary/40 rounded text-[10px] font-bold hover:bg-primary/30 cursor-pointer"
            >
              DIAGNOSTIC LOG
            </button>
          )}
          <button
            onClick={onToggleGhostTest}
            className={`px-2.5 py-1 rounded text-xs font-bold transition-all cursor-pointer ${
              isDebugGhostTestActive
                ? "bg-secondary text-black shadow-lg animate-pulse"
                : "bg-surfaceBorder text-white hover:bg-secondary/30"
            }`}
          >
            {isDebugGhostTestActive ? "[ GHOST TEST: 100% ]" : "[ GHOST TEST ]"}
          </button>
        </div>
      </div>


      {/* REFERENCE SECTION */}
      <div className="mb-4">
        <h4 className="text-[11px] font-bold text-gray-400 uppercase tracking-widest mb-1.5">GHOST DATA</h4>
        <div className="space-y-1 pl-1">
          <div className="flex justify-between">
            <span className="text-gray-500">ID:</span>
            <span className="truncate max-w-[170px] text-white font-semibold">{referenceMeta?.reference_id || 'N/A'}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-500">Raw URL:</span>
            <span className="truncate max-w-[170px] text-gray-300">{referenceMeta?.last_frame_url || 'N/A'}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-500">Resolved URL:</span>
            <span className="truncate max-w-[170px] text-primary">{resolvedGhostUrl || 'N/A'}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-500">Frame Index:</span>
            <span className="text-white font-bold">{referenceMeta?.last_frame_index ?? 'N/A'}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-500">Timestamp:</span>
            <span className="text-white">{referenceMeta?.last_frame_timestamp != null ? `${referenceMeta.last_frame_timestamp.toFixed(2)}s` : 'N/A'}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-500">Dimensions:</span>
            <span className="text-white">{referenceMeta?.width && referenceMeta?.height ? `${referenceMeta.width} x ${referenceMeta.height}` : 'N/A'}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-500">Natural Size:</span>
            <span className="text-white">{ghostNaturalSize ? `${ghostNaturalSize.width} x ${ghostNaturalSize.height}` : 'N/A'}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-500">Image Loaded:</span>
            <span className={ghostLoaded ? "text-success font-bold" : "text-danger font-bold"}>{ghostLoaded ? "YES" : "NO"}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-500">Rendered:</span>
            <span className={resolvedGhostUrl && ghostLoaded ? "text-success font-bold" : "text-gray-500"}>{resolvedGhostUrl && ghostLoaded ? "YES" : "NO"}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-500">Ghost opacity:</span>
            <span className="text-secondary font-bold">{isDebugGhostTestActive ? "100%" : `${ghostOpacity}%`}</span>
          </div>
        </div>
      </div>

      {/* ACTIVE REALTIME FEATURES SECTION */}
      <div className="mb-4">
        <h4 className="text-[11px] font-bold text-gray-400 uppercase tracking-widest mb-1.5">ACTIVE REALTIME FEATURES</h4>
        <div className="grid grid-cols-2 gap-x-2 gap-y-1 pl-1">
          <div className="flex justify-between">
            <span className="text-gray-500">Pose:</span>
            <span className={activeFeatures.pose ? "text-success font-bold" : "text-gray-500"}>{activeFeatures.pose ? "YES" : "NO"}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-500">Motion:</span>
            <span className={activeFeatures.motion ? "text-success font-bold" : "text-gray-500"}>{activeFeatures.motion ? "YES" : "NO"}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-500">Face:</span>
            <span className={activeFeatures.face ? "text-success font-bold" : "text-gray-500"}>{activeFeatures.face ? "YES" : "NO"}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-500">Hands:</span>
            <span className={activeFeatures.hand ? "text-success font-bold" : "text-gray-500"}>{activeFeatures.hand ? "YES" : "NO"}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-500">Expression:</span>
            <span className={activeFeatures.expression ? "text-success font-bold" : "text-gray-500"}>{activeFeatures.expression ? "YES" : "NO"}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-500">Lighting:</span>
            <span className={activeFeatures.lighting ? "text-success font-bold" : "text-gray-500"}>{activeFeatures.lighting ? "YES" : "NO"}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-gray-500">Background:</span>
            <span className={activeFeatures.background ? "text-success font-bold" : "text-gray-500"}>{activeFeatures.background ? "YES" : "NO"}</span>
          </div>
        </div>
      </div>

      {/* PIPELINE METRICS */}
      <div className="border-t border-white/10 pt-2 space-y-1 pl-1">
        <div className="flex justify-between">
          <span className="text-gray-500">Continuity:</span>
          <span className="text-white font-bold">{lastFrameResult?.continuity_score != null ? `${lastFrameResult.continuity_score.toFixed(1)}%` : '0.0%'}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-gray-500">Status:</span>
          <span className="text-warning font-bold">{appStatus || lastFrameResult?.status || 'ALIGNING'}</span>
        </div>
      </div>
    </div>
  );
}

