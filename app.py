"""
Plant Disease Detection Dashboard — Flask Server
Receives video from a Raspberry Pi camera, runs AI detection, and serves results.
"""

import json
import os
import queue
import threading
import time
import uuid
from datetime import datetime
from rag import PlantRAG

import cv2
import numpy as np
import requests as http_requests
from dotenv import load_dotenv
from flask import Flask, Response, render_template, jsonify, stream_with_context, request
from openai import OpenAI

load_dotenv()  # Load environment variables from .env file

from model.detector import PlantDiseaseDetector


rag = PlantRAG(top_k=10)
# ──────────────────────────── Config ────────────────────────────

PI_BASE_URL        = os.environ.get("PI_BASE_URL", "http://raspberrypi.local:8000")
PI_STREAM_URL      = f"{PI_BASE_URL}/video"
PI_DETECTIONS_URL  = f"{PI_BASE_URL}/detections"

DEMO_MODE = os.environ.get("DEMO_MODE", "True").lower() == "true"
MAX_HISTORY = 100
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "YOUR_NVIDIA_API_KEY_HERE")
NVIDIA_MODEL = os.environ.get("NVIDIA_MODEL", "nvidia/llama-3.1-nemotron-ultra-253b-v1")


# ──────────────────────────── App ───────────────────────────────
app = Flask(__name__)
detector = PlantDiseaseDetector()

HISTORY_FILE = os.path.join(os.path.dirname(__file__), "history.json")
detection_history = []
history_lock = threading.Lock()
sse_clients = []
clients_lock = threading.Lock()

def load_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r") as f:
                data = json.load(f)
                with history_lock:
                    detection_history.clear()
                    detection_history.extend(data)
            print(f"Loaded {len(detection_history)} detections from history.")
        except Exception as e:
            print(f"Error loading history: {e}")

def save_history():
    try:
        with open(HISTORY_FILE, "w") as f:
            json.dump(detection_history, f)
    except Exception as e:
        print(f"Error saving history: {e}")

load_history()

# ──────────────────────── Video Capture ─────────────────────────

class VideoStream:
    """Handles video from the Pi or a demo feed (webcam / generated frames)."""

    def __init__(self):
        self.frame = None
        self.lock = threading.Lock()
        self.running = False

    def start(self):
        self.running = True
        t = threading.Thread(target=self._capture_loop, daemon=True)
        t.start()

    def _capture_loop(self):
        if DEMO_MODE:
            self._demo_capture()
        else:
            self._pi_capture()

    def _pi_capture(self):
        """Capture frames + pull detections from Pi."""
        last_fetch = 0
        last_timestamp = None
        while self.running:
            try:
                stream = http_requests.get(PI_STREAM_URL, stream=True, timeout=10)
                buf = b""
                for chunk in stream.iter_content(chunk_size=4096):
                    buf += chunk
                    a = buf.find(b"\xff\xd8")
                    b_ = buf.find(b"\xff\xd9")
                    if a != -1 and b_ != -1:
                        jpg = buf[a:b_ + 2]
                        buf = buf[b_ + 2:]
                        frame = cv2.imdecode(
                            np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR
                        )
                        if frame is not None:
                            with self.lock:
                                self.frame = frame

                        # Poll Pi for detections every second
                        now = time.time()
                        if now - last_fetch >= 1.0:
                            last_fetch = now
                            try:
                                resp = http_requests.get(PI_DETECTIONS_URL, timeout=2)
                                pi_history = resp.json()
                                if pi_history:
                                    latest = pi_history[0]
                                    if latest.get("timestamp") != last_timestamp:
                                        last_timestamp = latest.get("timestamp")
                                        
                                        # Rebuild flat history for the frontend
                                        flat_history = []
                                        for entry in pi_history:
                                            ts = entry.get("timestamp", "")
                                            for d in entry.get("detections", []):
                                                dis = str(d.get("disease", "")).lower()
                                                plt = str(d.get("plant", "Unknown"))
                                                
                                                # Fallback: if Pi failed to split by "__" and left disease as "unknown",
                                                # split it by the first space instead (e.g., "Tomato septoria leaf spot" -> "Tomato", "septoria leaf spot")
                                                if dis == "unknown" and " " in plt:
                                                    parts = plt.split(" ", 1)
                                                    plt = parts[0]
                                                    dis = parts[1].lower()
                                                
                                                sev = "healthy" if dis in ["healthy", "unknown", "leaf", "none"] else "severe"
                                                flat_history.append({
                                                    "id": str(uuid.uuid4())[:8],
                                                    "plant": plt.capitalize(),
                                                    "disease": dis.replace("_", " "),
                                                    "confidence": float(d.get("confidence", 0.0)),
                                                    "severity": sev,
                                                    "timestamp": ts
                                                })
                                        
                                        with history_lock:
                                            detection_history.clear()
                                            detection_history.extend(flat_history[:MAX_HISTORY])
                                        save_history()
                                            
                                        # Broadcast only the new detections
                                        ts = latest.get("timestamp", "")
                                        for d in latest.get("detections", []):
                                            dis = str(d.get("disease", "")).lower()
                                            plt = str(d.get("plant", "Unknown"))
                                            
                                            if dis == "unknown" and " " in plt:
                                                parts = plt.split(" ", 1)
                                                plt = parts[0]
                                                dis = parts[1].lower()
                                                
                                            sev = "healthy" if dis in ["healthy", "unknown", "leaf", "none"] else "severe"
                                            _broadcast_sse({
                                                "id": str(uuid.uuid4())[:8],
                                                "plant": plt.capitalize(),
                                                "disease": dis.replace("_", " "),
                                                "confidence": float(d.get("confidence", 0.0)),
                                                "severity": sev,
                                                "timestamp": ts
                                            })
                            except Exception as e:
                                print(f"[Detections fetch error] {e}")

            except Exception as e:
                print(f"[VideoStream] Pi connection error: {e}. Retrying in 3s...")
                time.sleep(3)
            
    def _demo_capture(self):
        """Generate demo frames with a plant-themed animation."""
        w, h = 640, 480
        frame_count = 0
        while self.running:
            # Create a nature-green gradient frame
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            for y in range(h):
                ratio = y / h
                frame[y, :] = [
                    int(20 + 15 * ratio),   # B
                    int(40 + 60 * ratio),    # G
                    int(15 + 10 * ratio),    # R
                ]

            # Animated scanning line
            scan_y = int((frame_count * 3) % h)
            cv2.line(frame, (0, scan_y), (w, scan_y), (0, 255, 120), 2)

            # Status text
            ts = datetime.now().strftime("%H:%M:%S")
            cv2.putText(frame, f"PLANT-CAM LIVE", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 120), 2)
            cv2.putText(frame, f"DEMO MODE  |  {ts}", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 200, 100), 1)

            # Scanning grid overlay
            for gx in range(0, w, 80):
                cv2.line(frame, (gx, 0), (gx, h), (30, 70, 30), 1)
            for gy in range(0, h, 80):
                cv2.line(frame, (0, gy), (w, gy), (30, 70, 30), 1)

            # Crosshair in center
            cx, cy = w // 2, h // 2
            size = 40
            cv2.line(frame, (cx - size, cy), (cx + size, cy), (0, 255, 120), 1)
            cv2.line(frame, (cx, cy - size), (cx, cy + size), (0, 255, 120), 1)
            cv2.circle(frame, (cx, cy), 30, (0, 255, 120), 1)

            # Recording dot
            if (frame_count // 15) % 2 == 0:
                cv2.circle(frame, (w - 30, 30), 8, (0, 0, 255), -1)
            cv2.putText(frame, "REC", (w - 70, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            with self.lock:
                self.frame = frame

            self._run_detection(frame)
            frame_count += 1
            time.sleep(0.05)  # ~20 FPS

    def _run_detection(self, frame):
        """Run disease detection on a frame."""
        result = detector.detect(frame)
        if result:
            with history_lock:
                detection_history.insert(0, result)
                if len(detection_history) > MAX_HISTORY:
                    detection_history.pop()
            save_history()
            # Push to all SSE clients
            _broadcast_sse(result)

    def get_frame_jpeg(self):
        with self.lock:
            if self.frame is None:
                return None
            _, jpeg = cv2.imencode(".jpg", self.frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            return jpeg.tobytes()


video_stream = VideoStream()

# ──────────────────────── SSE Broadcasting ──────────────────────

def _broadcast_sse(detection):
    """Send a detection event to all connected SSE clients."""
    data = json.dumps(detection)
    msg = f"data: {data}\n\n"
    with clients_lock:
        dead = []
        for q in sse_clients:
            try:
                q.put_nowait(msg)
            except Exception:
                dead.append(q)
        for q in dead:
            sse_clients.remove(q)

# ──────────────────────── Routes ────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    """MJPEG video stream endpoint."""
    def generate():
        while True:
            jpeg = video_stream.get_frame_jpeg()
            if jpeg:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
            time.sleep(0.05)

    return Response(
        generate(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/api/sensors")
def sensors():
    if DEMO_MODE:
        return jsonify({"temperature": None, "humidity": None})
    try:
        resp = http_requests.get(f"{PI_BASE_URL}/sensors", timeout=2)
        return jsonify(resp.json())
    except Exception as e:
        print(f"[Sensors fetch error] {e}")
        return jsonify({"temperature": None, "humidity": None})

@app.route("/api/detections")
def detections_sse():
    """SSE endpoint — pushes new detections in real-time."""
    def event_stream():
        q = queue.Queue(maxsize=50)
        with clients_lock:
            sse_clients.append(q)
        try:
            # Send existing history on connect
            with history_lock:
                for det in reversed(detection_history[:20]):
                    yield f"data: {json.dumps(det)}\n\n"
            # Stream new detections
            while True:
                msg = q.get()
                yield msg
        except GeneratorExit:
            with clients_lock:
                if q in sse_clients:
                    sse_clients.remove(q)

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/history")
def history():
    """Return detection history as JSON."""
    with history_lock:
        return jsonify(detection_history)

@app.route("/api/history/clear", methods=["POST"])
def clear_history():
    """Clear the backend history."""
    with history_lock:
        detection_history.clear()
    save_history()
    return jsonify({"status": "cleared"})


@app.route("/api/robot/move", methods=["POST"])
def robot_move():
    data = request.get_json()
    direction = data.get("direction", "stop")
    print(f"🖥️ PC received move: {direction} — DEMO_MODE={DEMO_MODE}")

    if not DEMO_MODE:
        try:
            resp = http_requests.post(f"{PI_BASE_URL}/robot/move", json={"direction": direction}, timeout=1)
            print(f"✅ Pi responded: {resp.status_code} {resp.text}")
        except Exception as e:
            print(f"⚠️ Could not forward to Pi: {e}")

    return jsonify({"status": "success", "direction": direction})


@app.route("/api/robot/mode", methods=["POST"])
def robot_mode():
    data = request.get_json()
    mode = data.get("mode", "manual")
    print(f"🖥️ PC received mode: {mode} — DEMO_MODE={DEMO_MODE}")

    if not DEMO_MODE:
        try:
            resp = http_requests.post(f"{PI_BASE_URL}/robot/mode", json={"mode": mode}, timeout=1)
            print(f"✅ Pi responded: {resp.status_code} {resp.text}")
        except Exception as e:
            print(f"⚠️ Could not forward to Pi: {e}")

    return jsonify({"status": "success", "mode": mode})

@app.route("/api/chat", methods=["POST"])
def chat():
    """NVIDIA NIM chatbot endpoint (OpenAI-compatible)."""
    data = request.get_json()
    user_message = data.get("message", "").strip()
    chat_history = data.get("history", [])
    context_detections = data.get("context", [])

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    if NVIDIA_API_KEY == "YOUR_NVIDIA_API_KEY_HERE":
        return jsonify({"error": "⚠️ NVIDIA API key not configured. Set the NVIDIA_API_KEY environment variable."}), 500

    rag_query = user_message
    if context_detections:
        rag_query += " " + " ".join(context_detections[:3])

    try:
        retrieved = rag.retrieve(rag_query)
    except Exception as e:
        print(f"[RAG Error] {e}")
        retrieved = ""

    # ── System prompt with RAG context injected ──
    system_prompt = (
        "You are PlantGuard AI, an expert plant pathologist and disease detection assistant. "
        "Answer using the knowledge provided in the KNOWLEDGE BASE below. "
        "Be specific about symptoms, cure, treatment steps, and prevention. "
        "Keep answers practical and concise (4-6 sentences). "
        "If the knowledge base does not contain relevant information, answer from your general knowledge.\n\n"
    )
    if retrieved:
        system_prompt += (
            "=== KNOWLEDGE BASE ===\n"
            f"{retrieved}\n"
            "=== END KNOWLEDGE BASE ===\n\n"
        )

    if context_detections:
        system_prompt += f"Recent camera detections: {', '.join(context_detections[:10])}\n"

    # Build messages list in OpenAI format
    messages = [{"role": "system", "content": system_prompt}]

    # Add chat history (last 10 exchanges)
    for entry in chat_history[-10:]:
        role = "user" if entry.get("role") == "user" else "assistant"
        messages.append({"role": role, "content": entry.get("text", "")})

    # Add current user message
    messages.append({"role": "user", "content": user_message})

    # Call NVIDIA NIM API via OpenAI SDK
    try:
        client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=NVIDIA_API_KEY,
        )

        completion = client.chat.completions.create(
            model=NVIDIA_MODEL,
            messages=messages,
            temperature=0.7,
            max_tokens=300,
        )

        reply = completion.choices[0].message.content
        return jsonify({"reply": reply})

    except Exception as e:
        err_str = str(e)
        print(f"[NVIDIA NIM Chat Error] {err_str}")
        if "timeout" in err_str.lower():
            return jsonify({"error": "NVIDIA NIM API timed out. Please try again."}), 504
        elif "401" in err_str or "authentication" in err_str.lower():
            return jsonify({"error": "⚠️ Invalid NVIDIA API key. Please check your NVIDIA_API_KEY."}), 401
        return jsonify({"error": f"Something went wrong: {err_str[:120]}"}), 500


# ──────────────────────── Startup ───────────────────────────────

if __name__ == "__main__":
    video_stream.start()
    print("=" * 50)
    print("  Plant Disease Detection Dashboard")
    print(f"  Mode: {'DEMO' if DEMO_MODE else 'LIVE (Pi)'}")
    print("  Open http://localhost:5000")
    print("=" * 50)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
