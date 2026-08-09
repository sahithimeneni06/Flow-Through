export interface ComponentScores {
  pose: number;
  motion: number;
  face: number;
  expression: number;
  hand: number;
  lighting: number;
  background: number;
}

export interface ActiveFeatures {
  pose: boolean;
  motion: boolean;
  face: boolean;
  hand: boolean;
  expression: boolean;
  lighting: boolean;
  background: boolean;
}

export interface FrameResult {
  type: "frame_result";
  frame_id: number;
  continuity_score: number;
  status: string;
  ready: boolean;
  recording: boolean;
  components: ComponentScores;
  active_features?: ActiveFeatures;
  weakest_component?: string;
  feedback?: string;
  processing_time_ms?: number;
  processing_fps?: number;
  frame?: string;
}

export type ConnectionStatus = "connected" | "connecting" | "disconnected" | "error";

export type AppState = 
  | "IDLE"
  | "UPLOADING"
  | "ANALYZING"
  | "REFERENCE_READY"
  | "CAMERA_INITIALIZING"
  | "ALIGNMENT"
  | "MATCHED"
  | "READY"
  | "COUNTDOWN"
  | "RECORDING"
  | "RESULT";

export interface Settings {
  cameraDeviceId?: string;
  microphoneDeviceId?: string;
  developerMode: boolean;
  ghostMode: boolean;
  ghostOpacity: number;
  autoRecord: boolean;
  mirrorCamera: boolean;
  analysisQuality: "Balanced" | "Performance" | "Quality";
}

export interface ReferenceData {
  reference_id: string;
  filename: string;
  last_frame_url?: string;
  last_frame_timestamp?: number;
  last_frame_index?: number;
  width?: number;
  height?: number;
}

export interface ReferenceReadyPayload {
  type: "reference_ready";
  success: boolean;
  reference_id: string;
  last_frame_url: string;
  last_frame_timestamp: number;
  last_frame_index: number;
  width: number;
  height: number;
  profile_ready: boolean;
}

