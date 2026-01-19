import cv2
import numpy as np
from ultralytics import YOLO
import random
import os
import time
from datetime import datetime
from pymongo import MongoClient
from .video_reader import VideoReader

# Alternative à cvzone pour éviter la dépendance
def putTextRect(img, text, pos, scale=1, thickness=1, colorR=(255, 255, 255), colorT=(0, 0, 0)):
    x, y = pos
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = scale
    font_thickness = thickness
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, font_thickness)
    cv2.rectangle(img, (x, y - text_height - baseline), (x + text_width, y + baseline), colorR, -1)
    cv2.putText(img, text, (x, y - baseline), font, font_scale, colorT, font_thickness)

class EnterExitService:
    def __init__(self, rtsp_url=None):
        try:
            self.model = YOLO("yolov8n.pt")
        except Exception as e:
            print(f"❌ Error loading YOLOv8n: {e}")
            try:
                self.model = YOLO("yolov8m.pt")
            except Exception as e2:
                self.model = None
        
        if self.model:
            self.names = self.model.names
        else:
            self.names = {}
        
        self.rtsp_url = rtsp_url or 0
        self.video_reader = None
        
        # Define areas
        self.area1 = [(250,444),(211,448),(473,575),(514,566)]
        self.area2 = [(201,449),(177,453),(420,581),(457,577)]
        
        # MongoDB connection
        try:
            client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017/"))
            self.db = client[os.environ.get("MONGO_DB", "vision_db")]
            self.collection = self.db["enter_exit"]
            print("✅ EnterExitService connected to MongoDB")
        except Exception as e:
            print(f"❌ EnterExitService MongoDB connection failed: {e}")
            self.collection = None
        
        # Variables
        self.count = 0
        self.last_save = 0
        self.save_interval = 5
        self.enter = {}
        self.exit = {}
        self.list_enter = []
        self.list_exit = []
        self.trajectories = {}
        self.colors = {}
        
    def connect_stream(self):
        if self.video_reader:
            self.video_reader.release()
            
        print(f"🔗 Connect EnterExitService to: {self.rtsp_url}")
        is_file = isinstance(self.rtsp_url, str) and not self.rtsp_url.startswith("rtsp")
        self.video_reader = VideoReader(self.rtsp_url, loop=is_file)
        return True
    
    def process_frame(self, frame):
        """Process a single frame for enter/exit detection"""
        self.count += 1
        # Skip some frames logic can be reduced since we are reading latest frame already
        # but tracking works best with some continuity. 
        # VideoReader gives latest frame, so skipping here means "reducing FPS of processing"
        # which is good for CPU.
        if self.count % 3 != 0:  
            return frame, len(self.list_enter), len(self.list_exit)
        
        # Resize to smaller resolution for faster inference
        frame = cv2.resize(frame, (640, 480))
        
        if self.model:
            results = self.model.track(frame, persist=True, verbose=False)
            
            if results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.int().cpu().tolist()
                class_ids = results[0].boxes.cls.int().cpu().tolist()
                track_ids = results[0].boxes.id.int().cpu().tolist()
                confidences = results[0].boxes.conf.cpu().tolist()
                
                for box, class_id, track_id, conf in zip(boxes, class_ids, track_ids, confidences):
                    if class_id in self.names:
                        c = self.names[class_id]
                        if 'person' in c:
                            x1, y1, x2, y2 = box
                            cx, cy = int((x1 + x2) / 2), y2  # bottom-center point
                            
                            # Unique color per person
                            if track_id not in self.colors:
                                self.colors[track_id] = (
                                    random.randint(0, 255),
                                    random.randint(0, 255),
                                    random.randint(0, 255)
                                )
                            color = self.colors[track_id]
                            
                            # Add trajectory point
                            if track_id not in self.trajectories:
                                self.trajectories[track_id] = []
                            self.trajectories[track_id].append((cx, cy))
                            
                            # Draw trajectory
                            for i in range(1, len(self.trajectories[track_id])):
                                cv2.line(frame, self.trajectories[track_id][i-1], self.trajectories[track_id][i], color, 2)
                            
                            # Entry detection
                            result_in = cv2.pointPolygonTest(np.array(self.area2, np.int32), (cx, cy), False)
                            if result_in >= 0:
                                self.enter[track_id] = (cx, cy)
                            if track_id in self.enter:
                                result_out = cv2.pointPolygonTest(np.array(self.area1, np.int32), (cx, cy), False)
                                if result_out >= 0 and track_id not in self.list_enter:
                                    self.list_enter.append(track_id)
                            
                            # Exit detection
                            result_out2 = cv2.pointPolygonTest(np.array(self.area1, np.int32), (cx, cy), False)
                            if result_out2 >= 0:
                                self.exit[track_id] = (cx, cy)
                            if track_id in self.exit:
                                result_in2 = cv2.pointPolygonTest(np.array(self.area2, np.int32), (cx, cy), False)
                                if result_in2 >= 0 and track_id not in self.list_exit:
                                    self.list_exit.append(track_id)
                            
                            # Draw bbox and ID
                            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                            putTextRect(frame, f'ID:{track_id}', (x1,y1), 1, 1, colorR=color, colorT=(255,255,255))
                            cv2.circle(frame, (cx,cy), 4, color, -1)
        
        # Counts
        enter_count = len(self.list_enter)
        exit_count = len(self.list_exit)
        
        # Display counts
        putTextRect(frame, f'Enter : {enter_count}', (5,60), 1, 1)
        putTextRect(frame, f'Exit  : {exit_count}', (5,90), 1, 1)
        
        # Draw zones
        cv2.polylines(frame, [np.array(self.area1, np.int32)], True, (255,0,255), 2)
        cv2.polylines(frame, [np.array(self.area2, np.int32)], True, (0,255,255), 2)
        
        return frame, enter_count, exit_count
    
    def generate_stream(self):
        """Generate video stream"""
        if not self.connect_stream():
            return
        
        try:
            while True:
                ret, frame = self.video_reader.read()
                if not ret or frame is None:
                    time.sleep(0.1)
                    continue
                
                processed_frame, enter_count, exit_count = self.process_frame(frame)
                
                # Save to database periodically
                now = time.time()
                if now - self.last_save >= self.save_interval:
                    if self.collection is not None:
                        doc = {
                            "timestamp": datetime.now(),
                            "enter": enter_count,
                            "exit": exit_count,
                            "service": "enter_exit",
                            "camera_source": str(self.rtsp_url)
                        }
                        try:
                            self.collection.insert_one(doc)
                            print(f"[EnterExit] Saved counts: Enter:{enter_count}, Exit:{exit_count}")
                        except Exception as e:
                            print(f"Error saving to MongoDB: {e}")
                    self.last_save = now
                
                _, buffer = cv2.imencode(".jpg", processed_frame)
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
        except Exception as e:
            print(f"Error in enter_exit stream: {e}")
        finally:
            if self.video_reader:
                self.video_reader.release()
    
    def get_stats(self):
        return {
            "service": "enter_exit",
            "status": "running",
            "rtsp_url": f"{self.rtsp_url}",
            "enter_count": len(self.list_enter),
            "exit_count": len(self.list_exit)
        }
