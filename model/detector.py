"""
Plant Disease Detector — Demo mode with simulated detections.
Replace the detect() method with a real TensorFlow Lite / PyTorch model when ready.
"""

import json
import os
import random
import time

LABELS_PATH = os.path.join(os.path.dirname(__file__), "labels.json")

class PlantDiseaseDetector:
    def __init__(self):
        with open(LABELS_PATH, "r") as f:
            self.labels = json.load(f)
        # Filter out "Healthy" entries for disease-only detections
        self.disease_labels = {
            k: v for k, v in self.labels.items() if v["severity"] != "healthy"
        }
        self.all_keys = list(self.labels.keys())
        self.disease_keys = list(self.disease_labels.keys())
        self.last_detection_time = 0
        self.detection_interval = 3  # seconds between detections

    def detect(self, frame=None):
        """
        Analyze a frame and return detection results.
        In demo mode, returns simulated detections every few seconds.
        Replace this with real model inference for production.
        """
        now = time.time()
        if now - self.last_detection_time < self.detection_interval:
            return None

        self.last_detection_time = now

        # Simulate: 70% chance of detecting a disease, 30% healthy
        if random.random() < 0.7:
            key = random.choice(self.disease_keys)
        else:
            key = random.choice(self.all_keys)

        label = self.labels[key]
        confidence = round(random.uniform(0.72, 0.99), 2)

        return {
            "id": int(now * 1000),
            "plant": label["plant"],
            "disease": label["disease"],
            "severity": label["severity"],
            "confidence": confidence,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
