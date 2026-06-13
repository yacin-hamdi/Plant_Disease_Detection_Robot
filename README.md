# Plant Disease Detection System

A distributed plant disease detection system with real-time camera streaming, AI-powered disease detection, robot control, and an intelligent chatbot assistant.

## Architecture

The system consists of two main components:

### Raspberry Pi (`pi/` folder)
- **Camera Streaming**: Captures video from Raspberry Pi camera and streams it via MJPEG
- **YOLO Detection**: Runs real-time plant disease detection using YOLO model (`best.onnx`)
  - Model trained on PlantDoc dataset for object detection via Roboflow
  - Model name: yolo26
- **Robot Control**: Communicates with Arduino via serial port to control robot movement
- **Sensor Reading**: Reads temperature and humidity from Arduino sensors

### PC (Main Application)
- **Web Dashboard**: Flask-based dashboard displaying live video feed and detection results
- **Detection History**: Tracks and stores detection results with timestamps
- **Chatbot**: AI-powered assistant using NVIDIA NIM API with RAG (Retrieval Augmented Generation) for plant disease knowledge
- **Robot Control Interface**: Web UI to control robot movement and switch between manual/auto modes
- **Demo Mode**: Standalone mode for testing without Raspberry Pi

## Features

- **Real-time Video Streaming**: Live camera feed from Raspberry Pi
- **AI Disease Detection**: YOLO-based detection of plant diseases with confidence scores
- **Robot Control**: Manual (forward/backward/left/right/stop) and automatic modes
- **Environmental Monitoring**: Temperature and humidity sensor readings
- **Intelligent Chatbot**: Context-aware AI assistant with plant disease knowledge base
- **Detection History**: Persistent storage of detection results
- **Demo Mode**: Test the system without hardware

## Setup

### Raspberry Pi Setup

1. **Install Dependencies**:
```bash
pip install flask picamera2 ultralytics opencv-python pyserial
```

2. **Configure Arduino Connection**:
   - Edit `pi/stream.py` to set the correct serial port:
   ```python
   SERIAL_PORT = "/dev/ttyACM0"  # Change to your Arduino port
   BAUD_RATE = 115200
   ```

3. **Run the Pi Server**:
```bash
cd pi
python stream.py
```
The Pi server will start on `http://0.0.0.0:8080`

### PC Setup

1. **Install Dependencies**:
```bash
pip install -r requirements.txt
```

2. **Configure Environment Variables**:
Create a `.env` file in the root directory:
```env
PI_BASE_URL=http://192.168.100.110:8080
DEMO_MODE=False
NVIDIA_API_KEY=your_nvidia_api_key_here
NVIDIA_MODEL=nvidia/llama-3.1-nemotron-ultra-253b-v1
```
Note: Replace `192.168.100.110:8080` with your Raspberry Pi's actual IP address and port.

3. **Set Up Vector Database** (for RAG):
```bash
python vector_and_store.py
```
   - To add new disease documents, place them in the `documents/` folder
   - Run `python vector_and_store.py` again to chunk and vectorize the new documents
   - The system uses RAG (Retrieval Augmented Generation) to provide context-aware responses about plant diseases

4. **Run the PC Application**:
```bash
python app.py
```
The dashboard will be available at `http://localhost:5000`

## Configuration

### Pi Configuration (`pi/stream.py`)
- `MODEL_PATH`: Path to YOLO model file (default: `best.onnx`)
- `CONF_THRESH`: Confidence threshold for detections (default: `0.4`)
- `INFER_EVERY`: Run inference every N frames (default: `5`)
- `STREAM_WIDTH/HEIGHT`: Video stream resolution (default: `320x180`)
- `JPEG_QUALITY`: JPEG compression quality (default: `90`)
- `MAX_HISTORY`: Maximum number of detection entries to keep (default: `100`)

### PC Configuration (`.env`)
- `PI_BASE_URL`: IP address of the Raspberry Pi (e.g., `http://192.168.100.110:8080`)
- `DEMO_MODE`: Set to `True` to run without Raspberry Pi
- `NVIDIA_API_KEY`: API key for NVIDIA NIM service
- `NVIDIA_MODEL`: NVIDIA model to use for chatbot

## Usage

### Live Mode (with Raspberry Pi)
1. Start the Pi server: `cd pi && python stream.py`
2. Start the PC server: `python app.py`
3. Open browser to `http://localhost:5000`
4. View live video feed with real-time detections
5. Use robot controls to move the robot
6. Chat with the AI assistant about plant diseases

### Demo Mode (without Raspberry Pi)
1. Set `DEMO_MODE=True` in `.env`
2. Run: `python app.py`
3. Open browser to `http://localhost:5000`
4. View simulated video feed with generated detections

## API Endpoints

### Pi Endpoints
- `GET /video`: MJPEG video stream
- `GET /detections`: Get detection history
- `GET /detections/latest`: Get latest detection
- `GET /sensors`: Get temperature and humidity readings
- `POST /robot/move`: Control robot movement (direction: forward/backward/left/right/stop)
- `POST /robot/mode`: Set robot mode (mode: manual/auto)

### PC Endpoints
- `GET /`: Main dashboard
- `GET /video_feed`: Video stream (from Pi or demo)
- `GET /api/sensors`: Sensor readings
- `GET /api/detections`: SSE stream of real-time detections
- `GET /api/history`: Detection history
- `POST /api/history/clear`: Clear detection history
- `POST /api/robot/move`: Forward robot movement commands to Pi
- `POST /api/robot/mode`: Forward robot mode commands to Pi
- `POST /api/chat`: Chat with AI assistant

## Project Structure

```
.
├── pi/                          # Raspberry Pi components
│   ├── stream.py               # Pi Flask server (video, detection, robot control)
│   └── best.onnx              # YOLO model for plant disease detection
├── app.py                      # Main PC Flask application
├── rag.py                      # RAG implementation for chatbot
├── vector_and_store.py         # Vector database setup
├── model/                      # Detection model (for demo mode)
│   ├── detector.py
│   └── labels.json
├── documents/                   # Knowledge base documents for RAG
├── chroma_db/                   # Vector database storage
├── templates/                   # HTML templates
│   └── index.html
├── static/                      # Static assets (CSS, JS)
├── requirements.txt             # Python dependencies
├── .env                         # Environment variables
└── history.json                # Detection history storage
```

## Hardware Requirements

### Raspberry Pi
- Raspberry Pi 4
- Raspberry Pi Camera Module
- Arduino Uno
- Motor driver (for robot control)
- IR sensor (for line follower - auto mode)
- DHT11 temperature and humidity sensor
- Robot chassis with motors
- Jumper wires and power supply

### PC
- Any modern computer with Python 3.8+
- Network connection to Raspberry Pi

## Troubleshooting

### Pi Connection Issues
- Ensure Pi and PC are on the same network
- Check `PI_BASE_URL` in `.env` matches Pi's IP address
- Verify Pi server is running on port 8080

### Arduino Connection Issues
- Check serial port in `pi/stream.py` (`/dev/ttyACM0` or `/dev/ttyUSB0`)
- Verify baud rate matches Arduino configuration
- Ensure Arduino is properly connected

### NVIDIA API Issues
- Verify `NVIDIA_API_KEY` is set correctly in `.env`
- Check API key has proper permissions
- Ensure network can access NVIDIA API endpoints

## License

This project is for educational and research purposes.
