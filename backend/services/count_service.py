import cv2
import numpy as np
from ultralytics import YOLO
import time
from datetime import datetime
from datetime import datetime
from pymongo import MongoClient
import os
from .video_reader import VideoReader

class CountService:
    def __init__(self, rtsp_url=None):
        self.model = YOLO('yolov8n.pt')  # Nano model for speed
        self.rtsp_url = rtsp_url or 0
        self.video_reader = None
        self.W = None
        self.H = None
        self.line_x = None
        self.last_save = 0
        self.save_interval = 5  # seconds
        self.current_left = 0
        self.current_right = 0
        
        # Connect to MongoDB
        try:
            client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017/"))
            self.db = client[os.environ.get("MONGO_DB", "vision_db")]
            self.collection = self.db["count"]
            print("✅ CountService connected to MongoDB")
        except Exception as e:
            print(f"❌ CountService MongoDB connection failed: {e}")
            self.collection = None
        
    def connect_stream(self):
        """Connect using threaded VideoReader"""
        if self.video_reader:
            self.video_reader.release()
            
        print(f"🔗 Connect CountService to: {self.rtsp_url}")
        # Enable loop for files if needed, but for "Count" typically we track real events.
        # If it's a test file (mp4), we probably want to loop it to keep testing.
        is_file = isinstance(self.rtsp_url, str) and not self.rtsp_url.startswith("rtsp") and not self.rtsp_url.startswith("http")
        self.video_reader = VideoReader(self.rtsp_url, loop=is_file)
        return True
    
    def process_frame(self, frame):
        """Process a single frame for people counting"""
        # Fix width to 640 pixels for speed (was 800)
        fixed_width = 640
        if self.W is None or self.H is None:
            ratio = fixed_width / frame.shape[1]
            self.H = int(frame.shape[0] * ratio)
            self.W = fixed_width
        frame = cv2.resize(frame, (self.W, self.H))
        (h, w) = frame.shape[:2]
        if self.line_x is None:
            self.line_x = w // 2
        
        # Detection with YOLOv8
        results = self.model(frame, conf=0.3, verbose=False)
        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()
        confidences = results[0].boxes.conf.cpu().numpy()
        
        count_left = 0
        count_right = 0
        total_detected = 0
        
        # Process each detection
        for box, cls, conf in zip(boxes, classes, confidences):
            if int(cls) == 0:  # Person (class 0 in COCO)
                total_detected += 1
                x1, y1, x2, y2 = map(int, box)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                
                # Color based on confidence
                color_intensity = int(255 * (1 - conf))
                color = (0, 255 - color_intensity, color_intensity)
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)
                
                # Count left or right
                if cx < self.line_x:
                    count_left += 1
                else:
                    count_right += 1
        
        # Draw separation line
        cv2.line(frame, (self.line_x, 0), (self.line_x, h), (255, 0, 0), 2)
        
        # Display counters
        cv2.putText(frame, f"Gauche: {count_left}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Droite: {count_right}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        self.current_left = count_left
        self.current_right = count_right
        return frame, count_left, count_right
    
    def generate_stream(self):
        """Generate video stream"""
        if not self.connect_stream():
            return
        
        try:
            while True:
                # Get latest frame from thread
                ret, frame = self.video_reader.read()
                if not ret or frame is None:
                    # Wait briefly and try again
                    time.sleep(0.1)
                    continue
                
                # Process
                processed_frame, count_left, count_right = self.process_frame(frame)
                total_count = count_left + count_right
                
                # Save count to database periodically
                now = time.time()
                if now - self.last_save >= self.save_interval:
                    if self.collection is not None:
                        doc = {
                            "timestamp": datetime.now(),
                            "count": total_count,
                            "count_left": count_left,
                            "count_right": count_right,
                            "service": "count",
                            "camera_source": str(self.rtsp_url)
                        }
                        try:
                            self.collection.insert_one(doc)
                            print(f"[Count] Saved count: {total_count} (L:{count_left}, R:{count_right}) from {self.rtsp_url}")
                        except Exception as e:
                            print(f"Error saving count to MongoDB: {e}")
                    self.last_save = now
                
                # Encode frame as JPEG for MJPEG streaming
                _, buffer = cv2.imencode(".jpg", processed_frame)
                frame_bytes = buffer.tobytes()
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
                       
                # Control FPS slightly to avoid cpu spin, but since reader is threaded, 
                # we primarily just want to output as fast as we process.
                # Adding a small sleep if processing is super fast (unlikely with YOLO)
                # time.sleep(0.01) 
                
        except Exception as e:
            print(f"Error in count stream generation: {e}")
            # Yield an error frame
            error_frame = cv2.imencode('.jpg', np.zeros((480, 640, 3), dtype=np.uint8))[1].tobytes()
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + error_frame + b"\r\n")
        finally:
            if self.video_reader:
                self.video_reader.release()
    
    def get_stats(self):
        return {
            "service": "count",
            "status": "running",
            "rtsp_url": f"{self.rtsp_url}",
            "left_count": self.current_left,
            "right_count": self.current_right,
            "total_count": self.current_left + self.current_right
        }
