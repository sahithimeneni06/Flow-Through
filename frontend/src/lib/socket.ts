import { io, Socket } from "socket.io-client";
import type { ReferenceData } from "../types/realtime";

const BACKEND_URL = import.meta.env.VITE_BACKEND_URL || "http://localhost:5000";

let socketInstance: Socket | null = null;

export const getSocket = (): Socket => {
  if (!socketInstance) {
    socketInstance = io(BACKEND_URL, {
      autoConnect: false,
      reconnection: true,
      reconnectionAttempts: Infinity,
      reconnectionDelay: 1000,
      reconnectionDelayMax: 5000,
    });
  }
  return socketInstance;
};

export const connectSocket = () => {
  const socket = getSocket();
  if (!socket.connected) {
    socket.connect();
  }
};

export const disconnectSocket = () => {
  if (socketInstance && socketInstance.connected) {
    socketInstance.disconnect();
  }
};

export const prepareReference = (referenceData: ReferenceData) => {
  const socket = getSocket();
  socket.emit("prepare_reference", referenceData);
};

export const sendFrame = (frameDataUrl: string) => {
  const socket = getSocket();
  if (socket.connected) {
    socket.emit("frame", { frame: frameDataUrl });
  }
};

export const resetSession = () => {
  const socket = getSocket();
  if (socket.connected) {
    socket.emit("reset");
  }
};
