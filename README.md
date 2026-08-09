````markdown
# Flow Through

## AI-Powered Real-Time Video Continuity Assistant

> **Match the moment. Continue the story.**

Flow Through is an AI-powered real-time video continuity assistant designed to help creators reproduce the **pose, facial position, and motion state** of a reference video before continuing with a new recording.

Instead of repeatedly recording, comparing clips, repositioning, and recording again, Flow Through analyzes the reference video and provides a live camera experience with an optional transparent **Ghost Frame** of the reference video's exact final frame.

The creator aligns themselves with the reference while the AI analyzes **Pose, Face, and Motion** in real time. Once the required continuity threshold is maintained, the ghost disappears, a countdown begins, and recording starts automatically.

---

# ✨ What Flow Through Does

## Traditional Workflow

```text
Record
   ↓
Compare with previous clip
   ↓
Adjust position
   ↓
Record again
   ↓
Compare again
   ↓
Repeat
````

## Flow Through Workflow

```text
Upload Reference Video
        ↓
AI Reference Analysis
        ↓
Extract Pose + Face + Motion
        ↓
Extract Exact Final Frame
        ↓
Open Camera
        ↓
Ghost Alignment
        ↓
Real-Time AI Analysis
        ↓
Match Pose + Face + Motion
        ↓
Continuity Threshold Reached
        ↓
Ghost Fades Out
        ↓
Recording Starts
        ↓
Preview / Download / Retake
```

---

# 🎯 Core Features

## 🎥 Reference Video Analysis

The user uploads a reference video.

Flow Through processes the video and extracts a reusable reference profile containing continuity information.

The system analyzes:

* Pose
* Face
* Motion
* Final reference frame
* Video timing and frame information

The reference profile is cached so the same video does not need to be fully analyzed every time the realtime camera session starts.

---

# 👻 Exact Final Ghost Frame

One of the core features of Flow Through is the **Ghost Alignment System**.

The backend extracts the **exact last valid physical frame** from the reference video using OpenCV frame decoding.

The extracted frame is displayed over the live camera as a transparent overlay.

```text
Reference Video
      ↓
Read frames sequentially
      ↓
Find final valid frame
      ↓
Save final frame
      ↓
Expose frame through API
      ↓
Frontend Ghost Overlay
```

The creator can use this frame to visually reproduce the previous shot.

### Ghost Features

* Exact final reference frame
* Transparent overlay
* Adjustable opacity
* Ghost ON/OFF
* Smooth fade-out
* Camera mirroring
* Mobile-friendly controls
* Desktop-friendly controls

When alignment is achieved, the ghost fades out before recording begins so that the ghost is **not included in the recorded video**.

---

# 🧠 Real-Time AI Continuity

The realtime system compares the live camera state against the reference.

The active continuity features are:

| Feature    | Purpose                          |
| ---------- | -------------------------------- |
| **Pose**   | Body position and posture        |
| **Motion** | Movement and temporal continuity |
| **Face**   | Facial position and alignment    |

The primary continuity score is calculated from these active features.

Inactive features such as Hands, Expression, Lighting, and Background do not reduce the active continuity score when they are disabled.

---

# 🎯 Body and Face Matching

Flow Through is designed to focus continuity analysis on the **person rather than the entire background**.

The objective is to match:

```text
        PERSON
          │
     ┌────┴────┐
     │         │
    FACE      BODY
     │         │
     └────┬────┘
          │
        MOTION
```

The background should not be treated as the primary continuity target.

This allows creators to reproduce their physical position and movement even when the surrounding environment is not identical.

---

# 📊 Continuity States

The application uses dynamic alignment states:

```text
ALIGNING
    ↓
ALMOST READY
    ↓
READY
    ↓
COUNTDOWN
    ↓
RECORDING
```

The configured readiness threshold is:

```text
85%
```

The system does not trigger recording from a single matching frame.

The continuity score must remain above the required threshold for a short stability period before automatic recording starts.

This prevents accidental recording caused by temporary frame-level matches.

---

# 🎬 Automatic Recording

When the creator reaches the required continuity state:

```text
Continuity ≥ Threshold
        ↓
Stable Match
        ↓
Ghost Fade Out
        ↓
3
2
1
        ↓
Recording Starts
```

The recording begins automatically after alignment.

The ghost overlay disappears before recording begins.

The recorded video therefore contains the actual camera footage rather than the transparent reference frame.

---

# 📹 Manual Recording

Flow Through also supports manual recording.

The recording system provides:

* Start recording
* Stop recording
* Recording timer
* Video preview
* Download
* Retake
* Start over

## Recording Limit

The maximum recording duration is:

```text
10 minutes
```

This is a maximum limit, not a fixed recording duration.

The user can stop recording at any time.

Examples:

```text
00:05 → Stop
00:30 → Stop
01:45 → Stop
05:20 → Stop
09:59 → Stop
10:00 → Automatic Stop
```

---

# 🎞️ Recording Architecture

Flow Through uses the browser's native `MediaRecorder` API.

```text
Browser Camera
      ↓
MediaStream
      ↓
MediaRecorder
      ↓
Video Chunks
      ↓
Blob
      ↓
Object URL
      ↓
Video Preview
      ↓
Download / Retake
```

The recording system is designed to preserve the actual camera recording independently from the Ghost overlay.

---

# 📱 Responsive Mobile + Desktop Experience

Flow Through is designed for:

* Desktop
* Laptop
* Tablet
* Android
* iPhone

The UI is responsive and designed to remain usable across different screen sizes.

The camera remains the primary element while controls and AI information adapt around it.

The interface supports:

* Responsive camera sizing
* Natural scrolling
* Touch-friendly controls
* Mobile camera workflows
* Desktop camera workflows
* Responsive AI panels
* Responsive recording controls
* Portrait layouts
* Landscape layouts

---

# 🏗️ System Architecture

```text
                         FLOW THROUGH
                              │
                              ▼
                    ┌───────────────────┐
                    │     FRONTEND      │
                    │   React + Vite    │
                    └─────────┬─────────┘
                              │
                       HTTP + Socket.IO
                              │
                              ▼
                    ┌───────────────────┐
                    │      FLASK        │
                    │      BACKEND      │
                    └─────────┬─────────┘
                              │
               ┌──────────────┴──────────────┐
               │                             │
               ▼                             ▼
      ┌──────────────────┐          ┌──────────────────┐
      │ Reference        │          │ Realtime         │
      │ Service          │          │ WebSocket        │
      └────────┬─────────┘          └────────┬─────────┘
               │                             │
               ▼                             ▼
      Reference Pipeline            Realtime Pipeline
               │                             │
        ┌──────┼────────┐            ┌──────┼────────┐
        ▼      ▼        ▼            ▼      ▼        ▼
       Pose   Face    Motion        Pose   Face     Motion
        │      │        │            │      │        │
        └──────┴────────┘            └──────┴────────┘
               │                             │
               ▼                             ▼
      Reference Profile            Continuity Analysis
               │                             │
               └──────────────┬──────────────┘
                              ▼
                       Continuity Score
                              │
                              ▼
                         AI Guidance
                              │
                              ▼
                       Ghost Alignment
                              │
                              ▼
                          Recording
```

---

# 🔄 Complete Application Flow

```text
┌──────────────────────────┐
│ Upload Reference Video   │
└────────────┬─────────────┘
             ↓
┌──────────────────────────┐
│ Reference Analysis       │
│ Pose + Face + Motion     │
└────────────┬─────────────┘
             ↓
┌──────────────────────────┐
│ Extract Exact Last Frame │
└────────────┬─────────────┘
             ↓
┌──────────────────────────┐
│ Save Reference Profile   │
└────────────┬─────────────┘
             ↓
┌──────────────────────────┐
│ Open Browser Camera      │
└────────────┬─────────────┘
             ↓
┌──────────────────────────┐
│ Display Ghost Frame      │
└────────────┬─────────────┘
             ↓
┌──────────────────────────┐
│ Live AI Analysis         │
│ Pose + Face + Motion     │
└────────────┬─────────────┘
             ↓
┌──────────────────────────┐
│ Continuity Score         │
└────────────┬─────────────┘
             ↓
      ┌──────┴──────┐
      │             │
      ▼             ▼
   Not Ready       Ready
      │             │
      │             ▼
      │       Ghost Fade
      │             │
      │             ▼
      │        Countdown
      │             │
      │             ▼
      │        Recording
      │             │
      │       ┌─────┴─────┐
      │       ▼           ▼
      │   Download      Retake
      │
      └──────→ Continue Alignment
```

---

# 🛠️ Technology Stack

## Frontend

* React
* TypeScript
* Vite
* Tailwind CSS
* Socket.IO Client
* Lucide React

## Backend

* Python
* Flask
* Flask-SocketIO
* OpenCV
* NumPy
* SciPy
* Pandas

## AI / Computer Vision

* PyTorch
* TorchVision
* MediaPipe
* Ultralytics YOLO
* HSEmotion ONNX
* FastDTW

## Browser APIs

* MediaDevices API
* `getUserMedia()`
* MediaRecorder API
* WebSocket
* Socket.IO
* 
---

# 🚀 Installation

## Prerequisites

Install:

* Python 3.10+
* Node.js
* npm
* Git
* Modern web browser
* Camera
* Microphone

---

# 🔧 Backend Setup

## 1. Clone the repository

```bash
git clone https://github.com/sahithimeneni06/Flow-Through.git
cd Flow-Through
```

## 2. Navigate to Backend

```bash
cd Backend
```

## 3. Create virtual environment

```bash
python -m venv .venv
```

## 4. Activate environment

### Git Bash

```bash
source .venv/Scripts/activate
```

### Windows CMD

```cmd
.venv\Scripts\activate
```

## 5. Install dependencies

```bash
pip install -r requirements.txt
```

## 6. Start backend

```bash
python app.py
```

Backend:

```text
http://localhost:5000
```

---

# 💻 Frontend Setup

Open a second terminal.

From the project root:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Start development server:

```bash
npm run dev
```

Frontend:

```text
http://localhost:5173
```

---

# ⚙️ Environment Configuration

If required, create:

```text
frontend/.env
```

Example:

```env
VITE_BACKEND_URL=http://localhost:5000
```

For sharing configuration:

```text
frontend/.env.example
```

Never commit production secrets or API keys.

---

# 🔌 Backend API

## Upload Reference Video

```http
POST /api/upload/reference
```

Uploads and registers a reference video for analysis.

## Reference Final Frame

```http
GET /api/reference/<reference_id>/last-frame
```

Returns the extracted final frame used by the Ghost Alignment interface.

---

# 📡 Socket.IO Communication

The realtime frontend communicates with the Flask backend through Socket.IO.

Typical communication includes:

```text
connect
disconnect
reference_progress
reference_ready
realtime_frame
continuity_update
guidance_update
```

The exact event payloads are defined by the frontend/backend implementation.

---

# 🎥 Realtime Processing Pipeline

```text
Browser Camera
      ↓
Frame Capture
      ↓
Resize / Compression
      ↓
Socket.IO
      ↓
Flask WebSocket
      ↓
Realtime Pipeline
      ↓
Pose Detection
      ↓
Face Detection
      ↓
Motion Analysis
      ↓
Continuity Calculation
      ↓
AI Guidance
      ↓
Frontend
```

The frontend receives the realtime analysis and dynamically updates the alignment interface.

---

# 👻 Ghost Alignment Pipeline

```text
Reference Video
      ↓
OpenCV
      ↓
Sequential Frame Reading
      ↓
Last Valid Frame
      ↓
Save JPEG
      ↓
Backend API
      ↓
Frontend
      ↓
Transparent Ghost Overlay
```

The ghost overlay is a visual alignment tool only.

It is removed/faded before the recording begins.

---

# 🎬 Recording Pipeline

```text
Live Camera
     ↓
MediaStream
     ↓
MediaRecorder
     ↓
Video Chunks
     ↓
Blob
     ↓
Video Preview
     ↓
Download / Retake
```

Maximum recording duration:

```text
10 minutes
```

---

# 🔐 Privacy and Security

Flow Through uses browser camera and microphone permissions through:

```javascript
navigator.mediaDevices.getUserMedia()
```

The application should never commit private camera recordings, uploaded reference videos, API keys, credentials, or environment secrets.

The following should remain excluded from Git:

```text
.env
.venv/
node_modules/
uploads/
output/
*.mp4
*.webm
*.pkl
__pycache__/
```

Production deployments should use HTTPS for reliable browser camera access.

---

# 📱 Browser Requirements

Flow Through requires a modern browser supporting:

* Camera access
* Microphone access
* MediaRecorder
* MediaDevices API
* WebSocket
* Modern JavaScript

Recommended browsers:

* Google Chrome
* Microsoft Edge
* Safari
* Firefox

Camera and microphone permissions must be granted by the user.

---

# 💡 Use Cases

Flow Through can be used by:

* YouTubers
* Instagram creators
* Reels creators
* Short-form video creators
* Solo filmmakers
* Content creators
* Educational creators
* Marketing teams
* Social media agencies
* Video production teams

---

# 🌟 Vision

Flow Through aims to make video continuity as simple as:

```text
MATCH
  ↓
FLOW
  ↓
RECORD
```

Instead of:

```text
RECORD
  ↓
COMPARE
  ↓
ADJUST
  ↓
RECORD AGAIN
  ↓
COMPARE AGAIN
```

The goal is to help creators maintain continuity naturally while keeping their creative flow uninterrupted.

> **Don't break the flow. Continue it.**

---

# 📄 License

This project is currently under development.

Add an appropriate open-source license before distributing the project publicly.

---

# ⭐ Flow Through

**AI-powered video continuity for creators.**

> **Match the moment. Continue the story.**

```
```
