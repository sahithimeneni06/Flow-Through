import { clsx, type ClassValue } from "clsx"
import { twMerge } from "tailwind-merge"

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function resolveGhostUrl(rawUrl: string | undefined): string | undefined {
  if (!rawUrl) return undefined;
  let resolved = rawUrl;
  if (!rawUrl.startsWith("http://") && !rawUrl.startsWith("https://")) {
    const backendBase = (import.meta.env.VITE_BACKEND_URL || "http://localhost:5000").replace(/\/$/, "");
    const path = rawUrl.startsWith("/") ? rawUrl : `/${rawUrl}`;
    resolved = `${backendBase}${path}`;
  }
  console.log("[GHOST] received URL:", rawUrl);
  console.log("[GHOST] resolved URL:", resolved);
  return resolved;
}

