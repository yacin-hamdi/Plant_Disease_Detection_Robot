from flask import Flask, Response, jsonify, request
from picamera2 import Picamera2
from ultralytics import YOLO
import cv2
import atexit
import threading
from datetime import datetime
import serial
import time


app = Flask(__name__)

SERIAL_PORT = "/dev/ttyACM0"   # ← change to your port
BAUD_RATE   = 115200        # ← match your Arduino Serial.begin()

try:
    arduino = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    print(f"✅ Arduino connected on {SERIAL_PORT}")
except Exception as e:
    arduino = None
    print(f"⚠️ Arduino not connected: {e}")

DIRECTION_MAP = {
    "forward":  "F",
    "backward": "B",
    "left":     "L",
    "right":    "R",
    "stop":     "S",
}

MODE_MAP = {
    "manual": "M",
    "auto":   "A",
}

# ─── CONFIG ───────────────────────────────────────────────────────────────────
MODEL_PATH    = "best.onnx"
CONF_THRESH   = 0.4
INFER_EVERY   = 5
STREAM_WIDTH  = 320
STREAM_HEIGHT = 180
JPEG_QUALITY  = 90
MAX_HISTORY   = 100

# ─── MODEL & CAMERA ───────────────────────────────────────────────────────────
model = YOLO(MODEL_PATH)


picam2 = Picamera2()
picam2.configure(picam2.create_video_configuration(
    main={"size": (640, 480)},
    controls={"FrameRate": 30}
))
picam2.start()
atexit.register(picam2.stop)
atexit.register(picam2.close)

# ─── SHARED DETECTION STATE ───────────────────────────────────────────────────
detection_history = []
history_lock      = threading.Lock()
last_boxes        = None

serial_lock = threading.Lock()

def send_to_arduino(cmd):
    """Send a single character command to Arduino."""
    with serial_lock:
        if arduino and arduino.is_open:
            arduino.write(cmd.encode())
            print(f"📤 Sent to Arduino: {cmd}")
        else:
            print(f"⚠️ Arduino not available, command ignored: {cmd}")

# ─── SHARED SENSOR STATE ──────────────────────────────────────────────────────
sensor_data = {"temperature": None, "humidity": None}
sensor_lock = threading.Lock()

def read_arduino():
    """Background thread — reads temp:humid from Arduino."""
    buffer = ""
    while True:
        try:
            with serial_lock:
                waiting = arduino.in_waiting if arduino and arduino.is_open else 0
                if waiting > 0:
                    buffer += arduino.read(waiting).decode("utf-8", errors="ignore")

            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()
                if ":" in line:
                    parts = line.split(":")
                    if len(parts) == 2:
                        try:
                            temp  = float(parts[0])
                            humid = float(parts[1])
                            with sensor_lock:
                                sensor_data["temperature"] = temp
                                sensor_data["humidity"]    = humid
                            print(f"🌡️ Temp: {temp}°C  💧 Humidity: {humid}%")
                        except ValueError:
                            pass
        except Exception as e:
            print(f"⚠️ Serial read error: {e}")
        time.sleep(0.05)

serial_thread = threading.Thread(target=read_arduino, daemon=True)
serial_thread.start()

def record_detections(boxes):
    """Save detections with timestamp to history."""
    if boxes is None or len(boxes) == 0:
        return

    detections = []
    for box in boxes:
        cls   = int(box.cls)
        conf  = float(box.conf)
        raw   = model.names[cls]

        if "__" in raw:
            plant, disease = raw.split("__", 1)
        else:
            plant, disease = raw, "unknown"

        detections.append({
            "plant":     plant,
            "disease":   disease,
            "label":     raw,
            "confidence": round(conf, 3),
        })

    entry = {
        "timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "detections": detections,
    }

    with history_lock:
        detection_history.insert(0, entry)
        if len(detection_history) > MAX_HISTORY:
            detection_history.pop()

# ─── STREAM GENERATOR ─────────────────────────────────────────────────────────
def generate_frames():
    global last_boxes
    frame_count = 0

    while True:
        frame = picam2.capture_array()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        frame_count += 1

        if frame_count % INFER_EVERY == 0 or last_boxes is None:
            results    = model(frame, conf=CONF_THRESH, imgsz=640, verbose=False)[0]
            last_boxes = results.boxes
            record_detections(last_boxes)   # ← save real detections
            # if last_boxes is not None and len(last_boxes):
            #     send_to_arduino("S")
        # ── Resize first, then draw ──
        sx    = STREAM_WIDTH  / frame.shape[1]
        sy    = STREAM_HEIGHT / frame.shape[0]
        small = cv2.resize(frame, (STREAM_WIDTH, STREAM_HEIGHT))

        if last_boxes is not None and len(last_boxes):
            for box in last_boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls   = int(box.cls)
                conf  = float(box.conf)
                raw   = model.names[cls]
                label = f"{raw.replace('__', ' | ')} {conf:.0%}"
                color = (0, 200, 0)

                x1, y1, x2, y2 = int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy)
                cv2.rectangle(small, (x1, y1), (x2, y2), color, 1)

                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                ty = y1 + th + 6 if y1 - th - 6 < 0 else y1
                cv2.rectangle(small, (x1, ty - th - 6), (x1 + tw + 4, ty), color, -1)
                cv2.putText(small, label, (x1 + 2, ty - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

        _, buffer = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            buffer.tobytes() +
            b'\r\n'
        )

# ─── ROUTES ───────────────────────────────────────────────────────────────────
@app.route('/video')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/detections')
def get_detections():
    """PC dashboard calls this to get real detection history."""
    with history_lock:
        return jsonify(detection_history)

@app.route('/detections/latest')
def get_latest():
    """Returns only the most recent detection."""
    with history_lock:
        if detection_history:
            return jsonify(detection_history[0])
        return jsonify(None)

@app.route("/sensors")
def get_sensors():
    with sensor_lock:
        return jsonify(sensor_data)


@app.route('/')
def index():
    return f'''
    <html><body style="margin:0;background:#111;display:flex;flex-direction:column;align-items:center">
    <p style="color:#aaa;font-family:monospace">{STREAM_WIDTH}x{STREAM_HEIGHT} — infer every {INFER_EVERY} frames — Q{JPEG_QUALITY}</p>
    <img src="/video" style="width:100%;max-width:860px">
    </body></html>
    '''

robot_mode = "manual"
robot_action = "stop"
@app.route("/robot/mode", methods=["POST"])
def set_robot_mode():
    global robot_mode
    data = request.get_json()
    robot_mode = data.get("mode", "manual")
    print(f"🔄 Robot mode changed to: {robot_mode.upper()}")
    send_to_arduino(MODE_MAP.get(robot_mode, "M"))
    return jsonify({"status": "success", "mode": robot_mode})

@app.route("/robot/move", methods=["POST"])
def set_robot_move():
    global robot_action
    data = request.get_json()
    direction = data.get("direction", "stop")

    if robot_mode == "manual":
        robot_action = direction
        print(f"⚙️ Robot moving: {direction.upper()}")
        send_to_arduino(DIRECTION_MAP.get(direction, "S"))
        return jsonify({"status": "success", "direction": direction})
    else:
        print("⚠️ Ignored move command — AUTO mode")
        return jsonify({"status": "ignored", "reason": "auto_mode"})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, threaded=True)