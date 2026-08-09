import { useState, useRef } from 'react';

export function RecorderTest() {
  const [status, setStatus] = useState<string>("Idle");
  const [logs, setLogs] = useState<string[]>([]);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [stats, setStats] = useState<Record<string, any>>({});
  
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  const addLog = (msg: string) => {
    console.log(`[RECORDER_TEST] ${msg}`);
    setLogs(prev => [...prev, `${new Date().toLocaleTimeString()} - ${msg}`]);
  };

  const startTest = async () => {
    setLogs([]);
    setVideoUrl(null);
    chunksRef.current = [];
    setStatus("Initializing Camera...");
    addLog("Requesting getUserMedia({ video: true, audio: true })");

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: true
      });
      streamRef.current = stream;
      addLog(`Stream acquired, ID: ${stream.id}, active: ${stream.active}`);

      const vTracks = stream.getVideoTracks();
      const aTracks = stream.getAudioTracks();
      addLog(`Video tracks: ${vTracks.length} (${vTracks[0]?.label}, readyState: ${vTracks[0]?.readyState})`);
      addLog(`Audio tracks: ${aTracks.length} (${aTracks[0]?.label}, readyState: ${aTracks[0]?.readyState})`);

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        addLog("Live webcam video playing in test element");
      }

      // Check MediaRecorder
      if (typeof MediaRecorder === "undefined") {
        addLog("ERROR: MediaRecorder not supported in this browser!");
        setStatus("MediaRecorder unsupported");
        return;
      }

      const mimes = [
        "video/webm;codecs=vp9,opus",
        "video/webm;codecs=vp8,opus",
        "video/webm",
        "video/mp4"
      ];
      const supported = mimes.filter(m => MediaRecorder.isTypeSupported(m));
      addLog(`Supported MIME types: ${JSON.stringify(supported)}`);

      const chosenMime = supported.length > 0 ? supported[0] : "";
      addLog(`Selected MIME: ${chosenMime || "default"}`);

      const recorder = chosenMime ? new MediaRecorder(stream, { mimeType: chosenMime }) : new MediaRecorder(stream);
      recorderRef.current = recorder;
      addLog(`MediaRecorder created, initial state: ${recorder.state}`);

      recorder.onstart = () => addLog("MediaRecorder onstart event fired");
      recorder.ondataavailable = (e) => {
        addLog(`dataavailable event: ${e.data?.size || 0} bytes`);
        if (e.data && e.data.size > 0) {
          chunksRef.current.push(e.data);
        }
      };
      recorder.onerror = (e: any) => addLog(`ERROR event: ${e.error?.message || e.name || "Unknown error"}`);
      recorder.onstop = async () => {
        addLog("MediaRecorder onstop event fired");
        const blob = new Blob(chunksRef.current, { type: recorder.mimeType || "video/webm" });
        addLog(`Final Blob created: ${blob.size} bytes, type: ${blob.type}`);

        if (blob.size === 0) {
          addLog("ERROR: Recorded Blob size is 0!");
          setStatus("Test Failed: 0 Bytes");
          return;
        }

        const buffer = await blob.arrayBuffer();
        addLog(`ArrayBuffer byte length: ${buffer.byteLength}`);

        const url = URL.createObjectURL(blob);
        setVideoUrl(url);
        addLog(`URL Created: ${url}`);
        setStatus("Test Complete - Video Ready!");

        setStats({
          streamId: stream.id,
          mimeType: recorder.mimeType,
          chunks: chunksRef.current.length,
          blobSize: blob.size,
          byteLength: buffer.byteLength
        });
      };

      recorder.start(1000);
      addLog(`MediaRecorder started with 1000ms timeslice, state: ${recorder.state}`);
      setStatus("Recording 5 Seconds...");

      setTimeout(() => {
        if (recorderRef.current && recorderRef.current.state === "recording") {
          addLog("Stopping MediaRecorder after 5 seconds...");
          recorderRef.current.stop();
        }
      }, 5000);

    } catch (err: any) {
      addLog(`EXCEPTIONAL ERROR: ${err?.name || "Error"} - ${err?.message || err}`);
      console.error("[RECORDER_TEST] FAILED", err);
      setStatus("Test Failed with Exception");
    }
  };

  const stopStream = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop());
      streamRef.current = null;
      addLog("Stream stopped manually");
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  };

  return (
    <div className="p-6 bg-black text-white rounded-xl border border-primary/40 font-mono text-sm my-6 max-w-4xl mx-auto shadow-2xl">
      <h2 className="text-xl font-bold text-primary mb-4">STANDALONE MEDIARECORDER TEST BENCH</h2>
      
      <div className="flex space-x-4 mb-6">
        <button 
          onClick={startTest} 
          className="px-6 py-2 bg-primary text-black font-bold rounded hover:opacity-90 cursor-pointer"
        >
          RUN 5-SECOND RECORDING TEST
        </button>
        <button 
          onClick={stopStream} 
          className="px-6 py-2 bg-surfaceBorder text-white rounded hover:bg-white/20 cursor-pointer"
        >
          Stop Camera Stream
        </button>
      </div>

      <div className="mb-4">
        <span className="text-gray-400">STATUS: </span>
        <span className="text-secondary font-bold">{status}</span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mb-6">
        <div className="bg-black/50 p-3 rounded border border-white/10">
          <h3 className="font-bold text-gray-300 mb-2">Live Camera Feed</h3>
          <video ref={videoRef} autoPlay muted playsInline className="w-full h-48 bg-gray-900 object-cover rounded" />
        </div>

        <div className="bg-black/50 p-3 rounded border border-white/10">
          <h3 className="font-bold text-gray-300 mb-2">Recorded Preview</h3>
          {videoUrl ? (
            <video 
              src={videoUrl} 
              controls 
              playsInline 
              preload="metadata"
              onLoadedMetadata={(e) => {
                const v = e.currentTarget;
                addLog(`Preview Metadata: duration=${v.duration}s, width=${v.videoWidth}, height=${v.videoHeight}`);
              }}
              className="w-full h-48 bg-gray-900 object-cover rounded" 
            />
          ) : (
            <div className="w-full h-48 bg-gray-900 flex items-center justify-center text-gray-600">No recording yet</div>
          )}
        </div>
      </div>

      {Object.keys(stats).length > 0 && (
        <div className="mb-4 p-3 bg-primary/10 border border-primary/30 rounded text-xs">
          <h4 className="font-bold text-primary mb-1">DIAGNOSTIC STATS</h4>
          <pre>{JSON.stringify(stats, null, 2)}</pre>
        </div>
      )}

      <div className="bg-gray-950 p-4 rounded max-h-64 overflow-y-auto border border-white/10 text-xs font-mono text-green-400">
        <h4 className="font-bold text-gray-400 mb-2">EXECUTION LOGS:</h4>
        {logs.map((log, i) => (
          <div key={i}>{log}</div>
        ))}
      </div>
    </div>
  );
}
