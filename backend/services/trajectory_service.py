import cv2
import numpy as np
from ultralytics import YOLO
import time
from collections import defaultdict
import json
from datetime import datetime
import os
import sqlite3
from pymongo import MongoClient
from .video_reader import VideoReader

class TrajectoryService:
    def __init__(self, rtsp_url=None):
        self.model = YOLO("yolov8n.pt")
        self.rtsp_url = rtsp_url or 0
        self.video_reader = None
        
        # Tracking variables
        self.track_history = defaultdict(lambda: [])
        self.person_data = defaultdict(lambda: {
            'trajectory': [],
            'first_seen': None,
            'last_seen': None,
            'duration': 0.0,
            'trajectory_length': 0,
            'average_speed': 0.0
        })
        
        # Frame variables
        self.fixed_width = 800
        self.W = None
        self.H = None
        self.line_x = None
        self.max_history_length = 50
        
        # Person X tracking
        self.person_x_id = None
        self.person_x_color = (0, 255, 0)
        
        # Save settings
        self.last_save_time = time.time()
        self.save_interval = 10 * 60
        self.output_dir = "outputs"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Database setup
        self.db_file = os.path.join(self.output_dir, "trajectories.db")
        self.conn = sqlite3.connect(self.db_file, check_same_thread=False)
        self.cursor = self.conn.cursor()
        self.cursor.execute('''
        CREATE TABLE IF NOT EXISTS persons (
            id INTEGER PRIMARY KEY,
            track_id TEXT,
            first_seen REAL,
            last_seen REAL,
            duration REAL,
            trajectory TEXT,
            trajectory_length INTEGER,
            average_speed REAL,
            timestamp TEXT
        )
        ''')
        self.conn.commit()
        
        self.frame_count = 0
        self.start_inference_time = time.time()
        self.frame_skip = 5
        self.colors = {}
        self.names = self.model.names
        self.session_active = False
        self.session_start_time = None
        self.session_duration_sec = 10 * 60
        self.session_tracks = defaultdict(lambda: [])
        self.session_result = None
        
        # MongoDB connection
        try:
            client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017/"))
            self.db = client[os.environ.get("MONGO_DB", "vision_db")]
            self.collection = self.db["trajectory"]
            print("✅ TrajectoryService connected to MongoDB")
        except Exception as e:
            print(f"❌ TrajectoryService MongoDB connection failed: {e}")
            self.collection = None
        
        self.last_mongo_save = 0
        self.mongo_save_interval = 10
        
    def connect_stream(self):
        """Connect using VideoReader"""
        if self.video_reader:
            self.video_reader.release()
            
        print(f"🔗 Connect TrajectoryService to: {self.rtsp_url}")
        is_file = isinstance(self.rtsp_url, str) and not self.rtsp_url.startswith("rtsp")
        self.video_reader = VideoReader(self.rtsp_url, loop=is_file)
        return True
    
    def get_color(self, track_id):
        if track_id == self.person_x_id:
            return self.person_x_color
        if track_id not in self.colors:
            np.random.seed(track_id)
            self.colors[track_id] = tuple(np.random.randint(0, 255, size=3).tolist())
        return self.colors[track_id]
    
    def process_frame(self, frame):
        """Process a single frame for trajectory tracking"""
        if self.W is None or self.H is None:
            ratio = self.fixed_width / frame.shape[1]
            self.H = int(frame.shape[0] * ratio)
            self.W = self.fixed_width
            self.line_x = self.W // 2
        frame = cv2.resize(frame, (self.W, self.H))
        
        current_time = time.time() - self.start_inference_time
        display_frame = frame.copy()
        
        try:
            results = self.model.track(frame, persist=True, conf=0.4, classes=[0], verbose=False)
            
            if results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                class_ids = results[0].boxes.cls.cpu().numpy().astype(np.int64)
                track_ids = results[0].boxes.id.cpu().numpy().astype(np.int64)
                confidences = results[0].boxes.conf.cpu().numpy()
                
                for box, class_id, track_id, conf in zip(boxes, class_ids, track_ids, confidences):
                    c = self.names[class_id]
                    if 'person' in c:
                        x1 = np.int64(box[0])
                        y1 = np.int64(box[1])
                        x2 = np.int64(box[2])
                        y2 = np.int64(box[3])
                        
                        if self.person_x_id is None:
                            self.person_x_id = track_id
                        
                        center_x, center_y = x1, y2
                        track = self.track_history[track_id]
                        track.append((center_x, center_y, current_time))
                        if len(track) > self.max_history_length:
                            track.pop(0)

                        if self.session_active:
                            self.session_tracks[track_id].append((center_x, center_y, current_time))
                        
                        if self.person_data[track_id]['first_seen'] is None:
                            self.person_data[track_id]['first_seen'] = current_time
                        self.person_data[track_id]['last_seen'] = current_time
                        self.person_data[track_id]['trajectory'] = track
                        
                        duration = current_time - self.person_data[track_id]['first_seen']
                        self.person_data[track_id]['duration'] = duration
                        
                        trajectory_length = len(track)
                        self.person_data[track_id]['trajectory_length'] = trajectory_length
                        
                        if trajectory_length > 1:
                            total_distance = 0.0
                            total_time_diff = 0.0
                            for i in range(1, trajectory_length):
                                prev_x, prev_y, prev_t = track[i-1]
                                curr_x, curr_y, curr_t = track[i]
                                distance = np.sqrt((curr_x - prev_x)**2 + (curr_y - prev_y)**2)
                                time_diff = curr_t - prev_t
                                total_distance += distance
                                total_time_diff += time_diff
                            average_speed = total_distance / total_time_diff if total_time_diff > 0 else 0.0
                            self.person_data[track_id]['average_speed'] = average_speed
                        else:
                            self.person_data[track_id]['average_speed'] = 0.0
                        
                        color = self.get_color(track_id)
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(display_frame, f"Track {track_id}", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            for track_id, data in self.person_data.items():
                trajectory = data['trajectory']
                color = self.get_color(track_id)
                for i in range(1, len(trajectory)):
                    x1, y1, _ = trajectory[i - 1]
                    x2, y2, _ = trajectory[i]
                    cv2.line(display_frame, (x1, y1), (x2, y2), color, 2)
                
                if trajectory:
                    x_last, y_last, _ = trajectory[-1]
                    cv2.circle(display_frame, (x_last, y_last), 4, (255, 0, 0), -1)
        
        except Exception as e:
            print(f"⚠️ Error during processing: {e}")
        
        return display_frame
    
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
                
                self.frame_count += 1
                if self.frame_count % self.frame_skip != 0:
                    # Still yield something to keep stream alive? Or just continue loop?
                    # Flask generator needs data periodically.
                    # Best to just loop faster if we skip processing.
                    continue
                
                processed_frame = self.process_frame(frame)
                
                if time.time() - self.last_save_time >= self.save_interval:
                    self.save_data()
                    self.last_save_time = time.time()

                if self.session_active and self.session_start_time is not None:
                    if (time.time() - self.session_start_time) >= self.session_duration_sec:
                        self._finalize_session()
                
                # Save to MongoDB periodically
                now = time.time()
                if now - self.last_mongo_save >= self.mongo_save_interval:
                    if self.collection is not None:
                        doc = {
                            "timestamp": datetime.now(),
                            "tracked_persons": len(self.person_data),
                            "service": "trajectory",
                            "camera_source": str(self.rtsp_url)
                        }
                        try:
                            self.collection.insert_one(doc)
                            print(f"[Trajectory] Saved stats to MongoDB")
                        except Exception as e:
                            print(f"Error saving to MongoDB: {e}")
                    self.last_mongo_save = now
                
                _, buffer = cv2.imencode(".jpg", processed_frame)
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
        except Exception as e:
            print(f"Error in trajectory stream: {e}")
        finally:
            if self.video_reader:
                self.video_reader.release()
    
    def save_data(self):
        try:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            output_json = os.path.join(self.output_dir, f"trajectories_{timestamp}.json")
            save_data = {}
            for track_id, data in self.person_data.items():
                save_data[str(track_id)] = {
                    'trajectory': data['trajectory'],
                    'first_seen': data['first_seen'],
                    'last_seen': data['last_seen'],
                    'duration': data['duration'],
                    'trajectory_length': data['trajectory_length'],
                    'average_speed': data['average_speed']
                }
            with open(output_json, 'w') as f:
                json.dump(save_data, f, indent=4)
            
            for track_id, data in self.person_data.items():
                trajectory_json = json.dumps(data['trajectory'])
                self.cursor.execute('''
                INSERT INTO persons (track_id, first_seen, last_seen, duration, trajectory, trajectory_length, average_speed, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (str(track_id), data['first_seen'], data['last_seen'], data['duration'], trajectory_json, data['trajectory_length'], data['average_speed'], timestamp))
            self.conn.commit()
            print(f"💾 Trajectory data saved")
        except Exception as e:
            print(f"Error saving data: {e}")

    def start_session(self, duration_minutes: int = 10):
        if self.session_active:
            return {"status": "already_running"}
        self.session_active = True
        self.session_start_time = time.time()
        self.session_duration_sec = max(60, int(duration_minutes) * 60)
        self.session_tracks = defaultdict(lambda: [])
        self.session_result = None
        return {"status": "started", "duration_sec": self.session_duration_sec}

    def get_session_status(self):
        if not self.session_active and self.session_result is None:
            return {"active": False, "message": "no_session"}
        if self.session_active:
            elapsed = int(time.time() - (self.session_start_time or time.time()))
            remaining = max(0, self.session_duration_sec - elapsed)
            return {"active": True, "elapsed_sec": elapsed, "remaining_sec": remaining}
        return {"active": False, "result_available": True}

    def get_session_result(self):
        if self.session_active:
            return {"error": "session_running"}
        if self.session_result is None:
            return {"error": "no_result"}
        return self.session_result

    def _finalize_session(self):
        summary = {}
        persons = {}
        for track_id, track in self.session_tracks.items():
            if len(track) == 0:
                continue
            start_t = track[0][2]
            end_t = track[-1][2]
            duration = max(0.0, end_t - start_t)
            trajectory_length = len(track)
            total_distance = 0.0
            total_time_diff = 0.0
            for i in range(1, trajectory_length):
                px, py, pt = track[i-1]
                cx, cy, ct = track[i]
                total_distance += float(np.sqrt((cx - px)**2 + (cy - py)**2))
                total_time_diff += max(0.0, ct - pt)
            avg_speed = total_distance / total_time_diff if total_time_diff > 0 else 0.0
            persons[str(track_id)] = {
                "duration": duration,
                "trajectory_length": trajectory_length,
                "average_speed": avg_speed
            }

        summary["persons"] = persons
        summary["total_persons"] = len(persons)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        session_file = os.path.join(self.output_dir, f"trajectory_session_{timestamp}.json")
        payload = {
            "started_at": self.session_start_time,
            "duration_sec": self.session_duration_sec,
            "summary": summary
        }
        with open(session_file, 'w') as f:
            json.dump(payload, f, indent=4)
        self.session_result = {"summary": summary, "file": session_file}
        self.session_active = False
        self.session_start_time = None
    
    def get_stats(self):
        persons_summary = {}
        for track_id, data in self.person_data.items():
            persons_summary[str(track_id)] = {
                'duration': data.get('duration', 0.0),
                'trajectory_length': data.get('trajectory_length', 0),
                'average_speed': data.get('average_speed', 0.0)
            }
        return {
            "service": "trajectory",
            "status": "running",
            "rtsp_url": f"{self.rtsp_url}",
            "tracked_persons": len(self.person_data),
            "frame_count": self.frame_count,
            "analytics": {
                "persons": persons_summary
            }
        }
    
    def close(self):
        self.conn.close()
