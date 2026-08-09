import { useState, useEffect, useCallback, useRef } from 'react';
import { Header } from './components/Header';
import { ReferenceUpload } from './components/ReferenceUpload';

import { CameraView } from './components/CameraView';
import { ContinuityScore } from './components/ContinuityScore';
import { ComponentScores } from './components/ComponentScores';
import { FeedbackPanel } from './components/FeedbackPanel';
import { CameraControls } from './components/CameraControls';
import { Countdown } from './components/Countdown';
import { RecordingIndicator } from './components/RecordingIndicator';
import { PerformanceStats } from './components/PerformanceStats';
import { SettingsPanel } from './components/SettingsPanel';
import { DebugPanel } from './components/DebugPanel';
import { Toast, type ToastMessage } from './components/Toast';

import { useSocket } from './hooks/useSocket';
import { useCamera } from './hooks/useCamera';
import { useRealtimeAnalysis } from './hooks/useRealtimeAnalysis';
import { useRecorder } from './hooks/useRecorder';

import type { AppState, Settings } from './types/realtime';

import { resolveGhostUrl } from './lib/utils';

import { RecorderDiagnostics } from './debug/RecorderDiagnostics';

export default function App() {
  const [appState, setAppState] = useState<AppState>('IDLE');
  const [isDiagOpen, setIsDiagOpen] = useState(false);
  
  // Feature Settings
  const [settings, setSettings] = useState<Settings>({
    developerMode: false,
    ghostMode: true,
    ghostOpacity: 40,
    autoRecord: false, // Section 16 — Temporarily disabled for manual recording verification
    mirrorCamera: true,
    analysisQuality: 'Balanced'
  });

  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  
  // State 
  const [activeReferenceId, setActiveReferenceId] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastMessage[]>([]);
  const [ghostLoaded, setGhostLoaded] = useState<boolean>(false);
  const [ghostNaturalSize, setGhostNaturalSize] = useState<{ width: number; height: number } | null>(null);
  const [fadeGhostOpacity, setFadeGhostOpacity] = useState<number | null>(null);
  const [isDebugGhostTestActive, setIsDebugGhostTestActive] = useState<boolean>(false);

  
  // Hooks
  const {
    status: socketStatus,
    lastFrameResult,
    isReferenceReady,
    referenceMeta,
    referenceError,
    referenceProgress
  } = useSocket();

  const { stream, startCamera, stopCamera, videoRef, error: cameraError } = useCamera();
  const { 
    startRecording, 
    stopRecording, 
    resetRecorder, 
    recordingBlobUrl, 
    elapsedSeconds,
    printDiagnosticBlock
  } = useRecorder(stream);


  
  const [micEnabled, setMicEnabled] = useState(true);
  const cameraInitializingRef = useRef(false);


  const addToast = useCallback((message: string, type: 'error' | 'info' | 'success') => {
    const id = Math.random().toString(36).substring(2, 9);
    setToasts(prev => [...prev, { id, message, type }]);
  }, []);

  const handleMicToggle = useCallback(() => {
    if (stream) {
      const audioTracks = stream.getAudioTracks();
      const nextState = !micEnabled;
      audioTracks.forEach(track => {
        track.enabled = nextState;
      });
      setMicEnabled(nextState);
      console.log("[RECORDER] Mic toggle:", nextState ? "ENABLED" : "DISABLED");
    }
  }, [stream, micEnabled]);

  const handleStopRecording = useCallback(async () => {
    console.log("[FLOW] Stopping recording...");
    const result = await stopRecording();
    if (result && result.blob.size > 0 && result.url) {
      console.log("[FLOW] Recording succeeded, blob size:", result.blob.size, "URL:", result.url);
      setAppState('RESULT');
    } else {
      console.error("[FLOW] Recording failed — 0 bytes captured");
      addToast("Recording failed — no video data was captured.", "error");
      setAppState('ALIGNMENT');
    }
  }, [stopRecording, addToast]);


  const handleRecordClick = useCallback(() => {
    if (appState === 'RECORDING') {
      handleStopRecording();
    } else if (appState === 'ALIGNMENT' || appState === 'MATCHED') {
      console.log("[FLOW RECORD] Record clicked. Starting continuous recording...");
      const ok = startRecording();
      if (ok) {
        setAppState('RECORDING');
      } else {
        addToast("Camera stream is not ready.", "error");
      }
    }
  }, [appState, startRecording, handleStopRecording, addToast]);


  // Section 3 & 10 — Pure Download (No state mutation / recorder resets)
  const handleDownload = useCallback(() => {
    if (!recordingBlobUrl) {
      console.error("[DOWNLOAD] recordingBlobUrl missing");
      addToast("No recording available to download.", "error");
      return;
    }
    console.log("[DOWNLOAD] START", recordingBlobUrl);
    const a = document.createElement("a");
    a.href = recordingBlobUrl;
    a.download = "flow-through-recording.webm";
    document.body.appendChild(a);
    a.click();
    a.remove();
    console.log("[DOWNLOAD] COMPLETE");
  }, [recordingBlobUrl, addToast]);

  // Section 4, 8 & 9 — Retake Action
  const handleRetake = useCallback(() => {
    console.log("[RETAKE] Starting");
    resetRecorder();
    setAppState('ALIGNMENT');
    console.log("[RETAKE] Camera ready");
  }, [resetRecorder]);

  // Section 11 — Start Over Action
  const handleStartOver = useCallback(() => {
    console.log("[START OVER] Starting");
    resetRecorder();
    setActiveReferenceId(null);
    setAppState('IDLE');
    console.log("[START OVER] Returned to Idle");
  }, [resetRecorder]);



  // Resolve Ghost URL to absolute backend URL
  const rawGhostUrl = referenceMeta?.last_frame_url || (activeReferenceId ? `/api/reference/${activeReferenceId}/last-frame` : undefined);
  const resolvedGhostUrl = resolveGhostUrl(rawGhostUrl);

  // Preload Image (Step 5)
  useEffect(() => {
    if (!resolvedGhostUrl) {
      setGhostLoaded(false);
      setGhostNaturalSize(null);
      return;
    }

    console.log("[GHOST] preloading image:", resolvedGhostUrl);
    const img = new Image();
    img.onload = () => {
      console.log("[GHOST] image loaded successfully", {
        url: resolvedGhostUrl,
        width: img.naturalWidth,
        height: img.naturalHeight
      });
      setGhostLoaded(true);
      setGhostNaturalSize({ width: img.naturalWidth, height: img.naturalHeight });
    };
    img.onerror = (error) => {
      console.error("[GHOST] image FAILED to load", {
        url: resolvedGhostUrl,
        error
      });
      setGhostLoaded(false);
      setGhostNaturalSize(null);
    };
    img.src = resolvedGhostUrl;
  }, [resolvedGhostUrl]);

  // Ghost fade transition when match is stable
  const handleMatchStable = useCallback(() => {
    if (settings.autoRecord && appState === 'ALIGNMENT') {
      setAppState('MATCHED');
      console.log("[ALIGNMENT] Match target reached (85% for 800ms) - Fading ghost overlay...");

      // Ghost fade out steps over 350ms (40% -> 25% -> 10% -> 0%)
      const startOp = settings.ghostOpacity;
      setFadeGhostOpacity(startOp * 0.6);
      
      setTimeout(() => {
        setFadeGhostOpacity(startOp * 0.25);
      }, 120);

      setTimeout(() => {
        setFadeGhostOpacity(0);
      }, 250);

      setTimeout(() => {
        setFadeGhostOpacity(null);
        setAppState('COUNTDOWN');
      }, 400);
    }
  }, [settings.autoRecord, settings.ghostOpacity, appState]);

  // Realtime Analysis Hook
  useRealtimeAnalysis({
    videoRef,
    isActive: appState === 'ALIGNMENT' || appState === 'MATCHED',
    targetFps: settings.analysisQuality === 'Performance' ? 10 : settings.analysisQuality === 'Quality' ? 20 : 15,
    lastFrameResult,
    onMatchStable: handleMatchStable
  });

  const referenceTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const analysisStatusRef = useRef<'idle' | 'analyzing' | 'completed' | 'failed'>('idle');

  const handleUploadSuccess = (referenceId: string, _filename: string) => {
    console.log("[REFERENCE] upload started", referenceId);
    setActiveReferenceId(referenceId);
    setAppState('ANALYZING');
    analysisStatusRef.current = 'analyzing';

    if (referenceTimeoutRef.current) {
      clearTimeout(referenceTimeoutRef.current);
    }
    
    referenceTimeoutRef.current = setTimeout(() => {
      if (analysisStatusRef.current === 'completed' || analysisStatusRef.current === 'failed') {
        return;
      }
      addToast("Reference video analysis is taking longer than expected. Please wait...", "info");
    }, 60000);
  };

  const handleStartCamera = useCallback(async () => {
    if (cameraInitializingRef.current || appState === 'ALIGNMENT') {
      return;
    }
    console.log("[CAMERA] initializeCamera() called");
    console.log("[CAMERA] requesting browser camera");
    cameraInitializingRef.current = true;
    
    try {
      await startCamera();
      console.log("[CAMERA] media stream received");
      console.log("[CAMERA] camera ready");
      console.log("[FLOW] Starting realtime analysis");
      setAppState('ALIGNMENT');
    } catch (err: any) {
      console.error(err);
      addToast(err.message || 'Failed to start camera', 'error');
    } finally {
      cameraInitializingRef.current = false;
    }
  }, [appState, startCamera, addToast]);

  const updateSettings = (newSettings: Partial<Settings>) => {
    setSettings(prev => ({ ...prev, ...newSettings }));
  };

  // Handle Reference Error
  useEffect(() => {
    if (referenceError) {
      addToast(referenceError, 'error');
    }
  }, [referenceError, addToast]);

  // Handle Socket Events & State Transitions
  useEffect(() => {
    if (appState === 'ANALYZING' && isReferenceReady) {
      console.log("[REFERENCE] reference ready verified");
      if (referenceTimeoutRef.current) {
        clearTimeout(referenceTimeoutRef.current);
        referenceTimeoutRef.current = null;
      }
      analysisStatusRef.current = 'completed';
      
      console.log("[FLOW] Reference analysis completed");
      console.log("[FLOW] Transitioning to CAMERA_INITIALIZING");
      setAppState('CAMERA_INITIALIZING');
    }
  }, [isReferenceReady, appState]);

  useEffect(() => {
    if (appState === 'CAMERA_INITIALIZING' && !cameraInitializingRef.current) {
      handleStartCamera();
    }
  }, [appState, handleStartCamera]);

  useEffect(() => {
    return () => {
      if (referenceTimeoutRef.current) {
        clearTimeout(referenceTimeoutRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (cameraError) {
      addToast(cameraError, 'error');
      setAppState('IDLE');
    }
  }, [cameraError, addToast]);

  // Automatic recording sync disabled per Step 2 & Step 13 (Physical Record button is single trigger)


  // Effective ghost opacity calculation
  const currentOpacity = fadeGhostOpacity !== null 
    ? fadeGhostOpacity / 100
    : appState === 'COUNTDOWN' || appState === 'RECORDING' || appState === 'RESULT'
      ? 0
      : settings.ghostOpacity / 100;

  // Log Step 8 ghost states
  useEffect(() => {
    console.log(`[GHOST] enabled: ${settings.ghostMode}`);
    console.log(`[GHOST] opacity: ${currentOpacity.toFixed(2)}`);
  }, [settings.ghostMode, currentOpacity]);

  // Status string for panel

  const currentStatusString = 
    appState === 'COUNTDOWN' ? 'COUNTDOWN' :
    appState === 'RECORDING' ? 'RECORDING' :
    appState === 'MATCHED' ? 'MATCHED' :
    lastFrameResult?.status || 'ALIGNING';

  // UI Renderers
  const renderMainContent = () => {
    switch (appState) {
      case 'IDLE':
        return (
          <div className="flex flex-col items-center justify-center min-h-[80vh] px-4 py-8 relative z-10">
            <div className="w-full max-w-xl">
              <ReferenceUpload onUploadSuccess={handleUploadSuccess} />
            </div>
          </div>
        );
        
      case 'ANALYZING':
        return (
          <div className="flex flex-col items-center justify-center min-h-[70vh] px-4 relative z-10">
            <div className="glass-panel p-10 flex flex-col items-center w-full max-w-md border border-white/10 rounded-3xl shadow-2xl">
              <div className="w-16 h-16 border-4 border-purple-500/20 border-t-purple-400 rounded-full animate-spin mb-6 shadow-lg shadow-purple-950/40"></div>
              <h2 className="text-xl font-extrabold text-white mb-2 tracking-wide">✦ ANALYZING REFERENCE</h2>
              <p className="text-xs font-semibold text-purple-300 mb-6 text-center tracking-wider uppercase">
                {referenceProgress ? `Extracting ${referenceProgress.stage}...` : 'Extracting motion & pose profile...'}
              </p>
              
              {referenceProgress && (
                <div className="w-full bg-white/10 rounded-full h-2.5 mb-3 overflow-hidden p-0.5 border border-white/10">
                  <div 
                    className="bg-gradient-to-r from-purple-500 to-cyan-400 h-full rounded-full transition-all duration-300 shadow-sm"
                    style={{ width: `${referenceProgress.progress}%` }}
                  ></div>
                </div>
              )}
              {referenceProgress && (
                <span className="text-xs font-mono font-bold text-gray-300 tracking-widest">{referenceProgress.progress}% Complete</span>
              )}
            </div>
          </div>
        );

      case 'REFERENCE_READY':
        return (
          <div className="flex flex-col items-center justify-center min-h-[60vh] relative z-10">
             <h2 className="text-2xl font-bold text-white mb-4">Reference Ready</h2>
             <button className="btn-primary" onClick={handleStartCamera}>Start Camera & Studio</button>
          </div>
        );
        
      case 'CAMERA_INITIALIZING':
        return (
          <div className="flex flex-col items-center justify-center min-h-[60vh] relative z-10">
            <div className="glass-panel p-10 flex flex-col items-center border border-white/10 rounded-3xl">
              <div className="w-16 h-16 border-4 border-purple-500/20 border-t-purple-400 rounded-full animate-spin mb-6"></div>
              <h2 className="text-xl font-bold text-white mb-2">Initializing Studio Camera</h2>
              <p className="text-sm text-gray-400">Please grant camera permissions to proceed.</p>
            </div>
          </div>
        );

      case 'ALIGNMENT':
      case 'MATCHED':
      case 'READY':
      case 'COUNTDOWN':
      case 'RECORDING':
        return (
          <div className="max-w-[1500px] mx-auto grid grid-cols-1 lg:grid-cols-12 gap-6 p-4 md:p-6 relative z-10">
            {/* Hero Camera Area (70% on desktop, 1st on mobile) */}
            <div className="lg:col-span-8 xl:col-span-8 flex flex-col relative min-h-[420px] sm:min-h-[500px]">
              <RecordingIndicator isRecording={appState === 'RECORDING'} elapsedSeconds={elapsedSeconds} />
              
              {appState === 'COUNTDOWN' && (
                <Countdown onComplete={() => {
                  console.log("[APP RECORD STREAM]", {
                    id: stream?.id,
                    active: stream?.active,
                    tracks: stream?.getTracks().map(track => ({
                      kind: track.kind,
                      id: track.id,
                      readyState: track.readyState,
                      enabled: track.enabled
                    }))
                  });
                  console.log("[COUNTDOWN] Countdown complete. Starting MediaRecorder...");
                  const ok = startRecording();
                  if (ok) {
                    setAppState('RECORDING');
                  } else {
                    addToast("Camera is not ready for recording.", "error");
                    setAppState('ALIGNMENT');
                  }
                }} />
              )}

              <div className="flex-1 min-h-[320px] sm:min-h-[420px] relative z-10">
                <CameraView 
                  videoRef={videoRef}
                  stream={stream}
                  annotatedFrameUrl={settings.developerMode ? lastFrameResult?.frame : undefined}
                  showAiOverlay={settings.developerMode && !!lastFrameResult?.frame}
                  showGhostMode={settings.ghostMode}
                  ghostUrl={resolvedGhostUrl}
                  ghostOpacity={currentOpacity}
                  mirror={settings.mirrorCamera}
                  onGhostLoadStateChange={(loaded) => setGhostLoaded(loaded)}
                  debugHideCamera={isDebugGhostTestActive}
                  debugForceGhost100={isDebugGhostTestActive}
                />
              </div>
              
              <CameraControls 
                isRecording={appState === 'RECORDING'}
                canRecord={appState === 'ALIGNMENT' || appState === 'MATCHED'}
                onRecordClick={handleRecordClick}
                mirror={settings.mirrorCamera}
                onMirrorToggle={() => updateSettings({ mirrorCamera: !settings.mirrorCamera })}
                micEnabled={micEnabled}
                onMicToggle={handleMicToggle}
                cameraEnabled={!!stream}
                onCameraToggle={() => stream ? stopCamera() : startCamera()}
                onSettingsClick={() => setIsSettingsOpen(true)}
                ghostMode={settings.ghostMode}
                onGhostToggle={() => updateSettings({ ghostMode: !settings.ghostMode })}
                ghostOpacity={settings.ghostOpacity}
                onGhostOpacityChange={(val) => updateSettings({ ghostOpacity: val })}
              />
            </div>
            
            {/* Analysis Sidebar (30% on desktop, 2nd on mobile) */}
            <div className="lg:col-span-4 xl:col-span-4 flex flex-col space-y-4">
              <ContinuityScore 
                score={lastFrameResult?.continuity_score || 0} 
                status={currentStatusString} 
              />
              
              <FeedbackPanel 
                feedback={lastFrameResult?.feedback} 
                weakestComponent={lastFrameResult?.weakest_component} 
              />
              
              {lastFrameResult?.components && (
                <ComponentScores 
                  scores={lastFrameResult.components} 
                  activeFeatures={lastFrameResult.active_features}
                />
              )}
            </div>
          </div>
        );

      case 'RESULT':
        return (
          <div className="flex flex-col items-center justify-center min-h-[70vh] px-4 py-8 relative z-10">
            <div className="glass-panel w-full max-w-4xl p-6 sm:p-10 border border-white/10 rounded-3xl shadow-2xl relative overflow-hidden">
              <div className="absolute top-0 right-0 w-64 h-64 bg-purple-500/10 rounded-full blur-3xl pointer-events-none"></div>

              <div className="flex flex-col items-center text-center mb-8">
                <div className="w-14 h-14 rounded-2xl bg-emerald-500/20 border border-emerald-500/40 flex items-center justify-center mb-4 shadow-xl">
                  <span className="text-emerald-400 font-extrabold text-2xl">✓</span>
                </div>
                <h2 className="text-2xl sm:text-3xl font-black text-white tracking-tight mb-2">
                  RECORDING COMPLETE
                </h2>
                <p className="text-sm text-gray-400">
                  Your take has been encoded and is ready for download.
                </p>
              </div>
              
              {recordingBlobUrl && (
                <div className="bg-black/90 rounded-2xl overflow-hidden mb-8 max-h-[55vh] flex items-center justify-center border border-white/10 shadow-2xl relative">
                  <video 
                    src={recordingBlobUrl} 
                    controls 
                    playsInline
                    preload="metadata"
                    onLoadedMetadata={(event) => {
                      const v = event.currentTarget;
                      console.log("[RECORDER] PREVIEW METADATA", {
                        duration: v.duration,
                        width: v.videoWidth,
                        height: v.videoHeight
                      });
                    }}
                    className="max-w-full max-h-[55vh] rounded-2xl"
                    autoPlay
                  />
                </div>
              )}
              
              <div className="flex flex-col sm:flex-row justify-center gap-4">
                <button 
                  onClick={handleStartOver}
                  className="btn-secondary px-8 min-h-[48px]"
                >
                  Start Over
                </button>
                <button 
                  onClick={handleRetake}
                  className="btn-secondary px-8 min-h-[48px]"
                >
                  ↻ Retake
                </button>
                {recordingBlobUrl && (
                  <button 
                    onClick={handleDownload}
                    className="btn-primary px-8 min-h-[48px] shadow-lg shadow-purple-950/50"
                  >
                    ↓ Download Video
                  </button>
                )}
              </div>
            </div>
          </div>
        );
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-background selection:bg-purple-500/30 relative">
      {/* Ambient Lighting Orbs (Section 21) */}
      <div className="ambient-background">
        <div className="ambient-orb-1"></div>
        <div className="ambient-orb-2"></div>
      </div>

      <Header 
        status={socketStatus} 
        onSettingsClick={() => setIsSettingsOpen(true)} 
        onTestBrowserRecordingClick={() => setIsDiagOpen(prev => !prev)}
      />
      
      <main className="flex-1 relative z-10 py-4">
        {isDiagOpen && (
          <div className="relative z-30 p-4">
            <div className="flex justify-end max-w-4xl mx-auto mb-2">
              <button 
                onClick={() => setIsDiagOpen(false)}
                className="px-4 py-1.5 bg-rose-600 text-white font-bold rounded-xl text-xs hover:bg-rose-700 cursor-pointer shadow-md"
              >
                Close Diagnostic Test Bench [X]
              </button>
            </div>
            <RecorderDiagnostics />
          </div>
        )}

        {renderMainContent()}
      </main>

      {/* Developer Mode Debug Panel */}
      {settings.developerMode && (
        <>
          <PerformanceStats 
            fps={lastFrameResult?.processing_fps} 
            latencyMs={lastFrameResult?.processing_time_ms} 
          />
          <DebugPanel
            referenceMeta={referenceMeta}
            lastFrameResult={lastFrameResult}
            ghostOpacity={Math.round(currentOpacity * 100)}
            ghostLoaded={ghostLoaded}
            resolvedGhostUrl={resolvedGhostUrl}
            ghostNaturalSize={ghostNaturalSize}
            appStatus={currentStatusString}
            isDebugGhostTestActive={isDebugGhostTestActive}
            onToggleGhostTest={() => setIsDebugGhostTestActive(prev => !prev)}
            onPrintDiagnostic={printDiagnosticBlock}
          />
        </>
      )}


      {/* Floating Settings Panel */}
      {isSettingsOpen && (
        <SettingsPanel 
          settings={settings}
          onUpdate={updateSettings}
          onClose={() => setIsSettingsOpen(false)}
        />
      )}

      {/* Toast Notifications Container */}
      <div className="fixed bottom-6 right-6 z-50 flex flex-col items-end pointer-events-none space-y-2">
        {toasts.map(toast => (
          <Toast 
            key={toast.id} 
            toast={toast} 
            onDismiss={(id) => setToasts(prev => prev.filter(t => t.id !== id))} 
          />
        ))}
      </div>
    </div>
  );
}



