"""
WorkMonitor Service - Detect people working on PC or using phones
This service analyzes if detected persons are:
- Working on computers
- Using phones
- Idle/inactive
"""

import cv2
import numpy as np
from collections import defaultdict
from ultralytics import YOLO
import time
from datetime import datetime
from pymongo import MongoClient
import os
from .video_reader import VideoReader

# PC-related objects from COCO dataset
PC_RELATED_OBJECTS = {
    'person': 0,
    'chair': 62,
    'laptop': 73,
    'monitor': 76,  # Screen/Monitor
    'keyboard': 66,
    'mouse': 64,
    'desk': 60,
    'cell phone': 67,  # Phone
}

class WorkMonitorService:
    def __init__(self, video_source=None):
        """
        Initialize WorkMonitor service
        Args:
            video_source: Path to video file or camera index (default: 0)
        """
        try:
            self.model = YOLO('yolov8n.pt')  # Use nano model
            print('✅ YOLOv8n loaded')
        except:
            try:
                self.model = YOLO('yolov11n.pt')
                print('✅ YOLOv11n loaded')
            except Exception as e:
                print(f'❌ Error: No model available - {e}')
                self.model = None
        
        self.video_source = video_source or r"D:\Desktop\Projrt-stage\entreprise.mp4"
        self.video_reader = None
        
        self.W = None
        self.H = None
        self.frame_count = 0
        self.person_workspace_map = defaultdict(lambda: {
            'detected_frames': 0,
            'pc_objects_nearby': [],
            'working_confidence': 0.0
        })
        self.last_save = 0
        self.save_interval = 10
        
        # MongoDB connection
        try:
            client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017/"))
            self.db = client[os.environ.get("MONGO_DB", "vision_db")]
            self.collection = self.db["work_monitor"]
            print("✅ WorkMonitorService connected to MongoDB")
        except Exception as e:
            print(f"❌ WorkMonitorService MongoDB connection failed: {e}")
            self.collection = None
    
    def connect_stream(self):
        """Connect using VideoReader"""
        if self.video_reader:
            self.video_reader.release()
            
        print(f"🔗 Connect WorkMonitorService to: {self.video_source}")
        is_file = False
        if isinstance(self.video_source, str):
            if not self.video_source.startswith("rtsp") and not self.video_source.startswith("http"):
                is_file = True
        
        self.video_reader = VideoReader(self.video_source, loop=is_file)
        return True

    def get_object_name(self, class_id):
        """Get object name from COCO class ID"""
        reverse_map = {v: k for k, v in PC_RELATED_OBJECTS.items()}
        return reverse_map.get(int(class_id), f"Unknown ({int(class_id)})")
    
    def check_person_at_workspace(self, person_box, boxes, classes, frame_width, proximity_threshold=150):
        """
        Detect if person is working on PC or using phone
        """
        person_x1, person_y1, person_x2, person_y2 = map(int, person_box)
        person_cx = (person_x1 + person_x2) // 2
        person_cy = (person_y1 + person_y2) // 2
        
        nearby_objects = []
        pc_confidence = 0.0
        using_phone = False
        phone_confidence = 0.0
        
        for box, cls in zip(boxes, classes):
            class_id = int(cls)
            obj_name = self.get_object_name(class_id)
            
            obj_x1, obj_y1, obj_x2, obj_y2 = map(int, box)
            obj_cx = (obj_x1 + obj_x2) // 2
            obj_cy = (obj_y1 + obj_y2) // 2
            
            # Calculate distance
            distance = np.sqrt((person_cx - obj_cx)**2 + (person_cy - obj_cy)**2)
            
            # Check for phone (very close to person)
            if class_id == 67:  # cell phone
                if distance < proximity_threshold * 0.8:
                    using_phone = True
                    phone_confidence = min(1.0, 1.0 - (distance / (proximity_threshold * 0.8)))
                    nearby_objects.append("PHONE")
            
            # Check for PC-related objects
            elif class_id in [62, 73, 76, 66, 64, 60]:
                if distance < proximity_threshold:
                    nearby_objects.append(obj_name)
                    
                    # Increase confidence based on object type
                    if class_id == 76:  # Monitor
                        pc_confidence += 0.6
                    elif class_id == 73:  # Laptop
                        pc_confidence += 0.5
                    elif class_id == 66:  # Keyboard
                        pc_confidence += 0.4
                    elif class_id == 64:  # Mouse
                        pc_confidence += 0.3
                    elif class_id == 62:  # Chair
                        pc_confidence += 0.2
                    elif class_id == 60:  # Desk
                        pc_confidence += 0.15
        
        # Normalize confidence
        pc_confidence = min(pc_confidence, 1.0)
        
        return {
            'nearby_objects': nearby_objects,
            'at_workspace': len([obj for obj in nearby_objects if obj != "PHONE"]) > 0,
            'pc_confidence': pc_confidence,
            'using_phone': using_phone,
            'phone_confidence': phone_confidence
        }
    
    def process_frame(self, frame):
        """Process a single frame and return annotated frame with stats"""
        if frame is None:
            return None, None
        
        # Resize frame using fixed width of 640 for speed
        if self.W is None or self.H is None:
            fixed_width = 640
            ratio = fixed_width / frame.shape[1]
            self.H = int(frame.shape[0] * ratio)
            self.W = fixed_width
        
        frame = cv2.resize(frame, (self.W, self.H))
        h, w = frame.shape[:2]
        
        # Run detection
        if self.model is None:
            return frame, None
        
        results = self.model(frame, conf=0.3, verbose=False)
        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()
        confidences = results[0].boxes.conf.cpu().numpy()
        
        count_working = 0
        count_idle = 0
        count_on_phone = 0
        total_detected = 0
        
        # Process detections
        for box, cls, conf in zip(boxes, classes, confidences):
            if int(cls) == 0:  # Person
                total_detected += 1
                x1, y1, x2, y2 = map(int, box)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                
                # Check workspace
                workspace_info = self.check_person_at_workspace(
                    box, boxes, classes, w,
                    proximity_threshold=75
                )
                
                is_working = workspace_info['at_workspace']
                pc_confidence = workspace_info['pc_confidence']
                using_phone = workspace_info['using_phone']
                phone_confidence = workspace_info['phone_confidence']
                nearby_objects = workspace_info['nearby_objects']
                
                # Determine status and color
                if using_phone:
                    count_on_phone += 1
                    status_text = "PHONE"
                    color_intensity = int(100 + 155 * phone_confidence)
                    color = (0, color_intensity, color_intensity)
                elif is_working:
                    count_working += 1
                    status_text = "WORKING"
                    color_intensity = int(100 + 155 * pc_confidence)
                    color = (0, color_intensity, 0)
                else:
                    count_idle += 1
                    status_text = "IDLE"
                    color = (0, 0, 255)
                
                # Draw detection
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame, (cx, cy), 4, (255, 255, 0), -1)
                
                # Draw status
                cv2.putText(frame, f"{status_text} ({conf:.2f})", (x1, y1-25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                if is_working:
                    objects_str = ", ".join(nearby_objects[:2])
                    cv2.putText(frame, f"PC: {objects_str}", (x1, y1-5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                elif using_phone:
                    cv2.putText(frame, f"On phone ({phone_confidence:.0%})", (x1, y1-5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Draw stats
        cv2.putText(frame, f"Total persons: {total_detected}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Working: {count_working}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"On phone: {count_on_phone}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, f"Idle: {count_idle}", (10, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(frame, f"Confidence: 0.3", (10, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Resolution: {self.W}x{self.H}", (10, 170),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        stats = {
            'total': total_detected,
            'working': count_working,
            'on_phone': count_on_phone,
            'idle': count_idle
        }
        
        return frame, stats
    
    def generate_stream(self):
        """Generate MJPEG stream"""
        if not self.connect_stream():
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + b'' + b'\r\n')
            return
        
        try:
            while True:
                # VideoReader handles frame reading and buffering in a thread
                ret, frame = self.video_reader.read()
                if not ret or frame is None:
                    time.sleep(0.1)
                    continue
                
                # Process frame
                annotated_frame, stats = self.process_frame(frame)
                
                # Save to database periodically
                now = time.time()
                if now - self.last_save >= self.save_interval:
                    if self.collection is not None and stats is not None:
                        doc = {
                            "timestamp": datetime.now(),
                            "working": stats.get('working', 0),
                            "on_phone": stats.get('on_phone', 0),
                            "idle": stats.get('idle', 0),
                            "total": stats.get('total', 0),
                            "service": "work_monitor",
                            "camera_source": str(self.video_source)
                        }
                        try:
                            self.collection.insert_one(doc)
                            print(f"[WorkMonitor] Saved stats to MongoDB")
                        except Exception as e:
                            print(f"Error saving to MongoDB: {e}")
                    self.last_save = now
                
                if annotated_frame is None:
                    continue
                
                # Encode to JPEG
                ret, buffer = cv2.imencode('.jpg', annotated_frame)
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n'
                           b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n' +
                           frame_bytes + b'\r\n')
                
                self.frame_count += 1
        
        except Exception as e:
            print(f"Stream error: {e}")
        finally:
            if self.video_reader:
                self.video_reader.release()
    
    def get_stats(self):
        """Get current statistics"""
        return {
            "service": "work_monitor",
            "status": "running",
            "video_source": str(self.video_source),
            "frame_count": self.frame_count
        }
    
    def close(self):
        """Release resources"""
        if self.video_reader:
            self.video_reader.release()
