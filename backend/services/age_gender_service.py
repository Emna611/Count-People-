import cv2
import numpy as np
from ultralytics import YOLO
from deepface import DeepFace
import time
from datetime import datetime
from collections import defaultdict
import threading
from pymongo import MongoClient
import os
from .video_reader import VideoReader

class AgeGenderService:
    def __init__(self, rtsp_url=None):
        self.model = YOLO("yolov8n.pt")
        self.rtsp_url = rtsp_url or 0
        self.video_reader = None
        self.last_save = 0
        self.save_interval = 10  # Seconds
        
        # MongoDB connection
        try:
            client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017/"))
            self.db = client[os.environ.get("MONGO_DB", "vision_db")]
            self.collection = self.db["age_gender"]
            print("✅ AgeGenderService connected to MongoDB")
        except Exception as e:
            print(f"❌ AgeGenderService MongoDB connection failed: {e}")
            self.collection = None
        
        # === CONFIGURATION OPTIMISÉE ===
        self.analysis_interval = 60
        self.frame_count = 0
        self.confidence_threshold = 0.5
        self.face_confidence_threshold = 0.6
        self.smoothing_window = 5
        
        # === TRACKING DES PERSONNES ===
        self.person_tracker = {}
        self.next_person_id = 0
        self.max_distance_threshold = 100
        self.person_timeout = 30
        
        # Aggregated analytics
        self.total_detections = 0
        self.male_count = 0
        self.female_count = 0
        self.age_sum = 0
        self.age_count = 0
        self.unique_persons = 0
        
        # Face cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        self.lock = threading.Lock()
        
    def connect_stream(self):
        """Connect using VideoReader"""
        if self.video_reader:
            self.video_reader.release()
            
        print(f"🔗 Connect AgeGenderService to: {self.rtsp_url}")
        is_file = isinstance(self.rtsp_url, str) and not self.rtsp_url.startswith("rtsp")
        self.video_reader = VideoReader(self.rtsp_url, loop=is_file)
        return True
    
    def _get_box_center(self, box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    def _calculate_distance(self, center1, center2):
        return np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
    
    def _match_person(self, box):
        center = self._get_box_center(box)
        best_match_id = None
        best_distance = float('inf')
        
        for person_id, data in self.person_tracker.items():
            if data['frames_since_seen'] < self.person_timeout:
                distance = self._calculate_distance(center, data['last_center'])
                if distance < best_distance and distance < self.max_distance_threshold:
                    best_distance = distance
                    best_match_id = person_id
        
        if best_match_id is not None:
            return best_match_id
        else:
            new_id = self.next_person_id
            self.next_person_id += 1
            self.unique_persons += 1
            self.person_tracker[new_id] = {
                'last_center': center,
                'frames_since_seen': 0,
                'age_predictions': [],
                'gender_predictions': [],
                'stable_age': None,
                'stable_gender': None,
                'analyzed': False
            }
            return new_id
    
    def _update_tracker(self):
        to_remove = []
        for person_id, data in self.person_tracker.items():
            data['frames_since_seen'] += 1
            if data['frames_since_seen'] > self.person_timeout * 2:
                to_remove.append(person_id)
        
        for person_id in to_remove:
            del self.person_tracker[person_id]
    
    def _extract_face(self, person_crop):
        if person_crop.size == 0:
            return None
        gray = cv2.cvtColor(person_crop, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        
        if len(faces) > 0:
            largest_face = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = largest_face
            margin = int(0.2 * min(w, h))
            x = max(0, x - margin)
            y = max(0, y - margin)
            w = min(person_crop.shape[1] - x, w + 2 * margin)
            h = min(person_crop.shape[0] - y, h + 2 * margin)
            face_crop = person_crop[y:y+h, x:x+w]
            if face_crop.size > 0:
                return face_crop
        
        h = person_crop.shape[0]
        head_region = person_crop[0:int(h * 0.4), :]
        if head_region.size > 0:
            return head_region
        return None
    
    def _analyze_face(self, face, person_id):
        if face is None or face.size == 0:
            return None, None
        
        try:
            try:
                result = DeepFace.analyze(face, actions=['age', 'gender'], enforce_detection=False, detector_backend='retinaface', silent=True)
            except:
                result = DeepFace.analyze(face, actions=['age', 'gender'], enforce_detection=False, detector_backend='opencv', silent=True)
            
            if result and len(result) > 0:
                age = result[0].get('age', 0)
                gender_data = result[0].get('gender', {})
                if isinstance(gender_data, dict):
                    man_conf = gender_data.get('Man', 0)
                    woman_conf = gender_data.get('Woman', 0)
                    gender = 'Male' if man_conf > woman_conf else 'Female'
                else:
                    gender_en = result[0].get('dominant_gender', 'Unknown')
                    gender = 'Male' if gender_en == 'Man' else 'Female'
                
                with self.lock:
                    if person_id in self.person_tracker:
                        tracker = self.person_tracker[person_id]
                        tracker['age_predictions'].append(age)
                        tracker['gender_predictions'].append(gender)
                        if len(tracker['age_predictions']) > self.smoothing_window:
                            tracker['age_predictions'] = tracker['age_predictions'][-self.smoothing_window:]
                            tracker['gender_predictions'] = tracker['gender_predictions'][-self.smoothing_window:]
                        
                        if len(tracker['age_predictions']) >= 2:
                            tracker['stable_age'] = int(np.median(tracker['age_predictions']))
                            tracker['stable_gender'] = max(set(tracker['gender_predictions']), key=tracker['gender_predictions'].count)
                        else:
                            tracker['stable_age'] = age
                            tracker['stable_gender'] = gender
                        
                        tracker['analyzed'] = True
                        return tracker['stable_age'], tracker['stable_gender']
                return age, gender
        except Exception as e:
            print(f"DeepFace error: {e}")
        return None, None
    
    def process_frame(self, frame):
        self.frame_count += 1
        frame = cv2.resize(frame, (1280, 720))
        self._update_tracker()
        results = self.model(frame, conf=self.confidence_threshold, classes=[0], verbose=False)
        
        if results and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            for box, conf in zip(boxes, confs):
                if conf < self.confidence_threshold:
                    continue
                x1, y1, x2, y2 = map(int, box)
                person_id = self._match_person(box)
                
                with self.lock:
                    if person_id in self.person_tracker:
                        self.person_tracker[person_id]['last_center'] = self._get_box_center(box)
                        self.person_tracker[person_id]['frames_since_seen'] = 0
                
                person_data = self.person_tracker.get(person_id, {})
                stable_age = person_data.get('stable_age')
                stable_gender = person_data.get('stable_gender')
                analyzed = person_data.get('analyzed', False)
                should_analyze = (self.frame_count % self.analysis_interval == 0) or (not analyzed)
                
                if should_analyze:
                    person_crop = frame[y1:y2, x1:x2]
                    if person_crop.size > 0:
                        face = self._extract_face(person_crop)
                        if face is not None:
                            age, gender = self._analyze_face(face, person_id)
                            if age is not None and gender is not None:
                                stable_age = age
                                stable_gender = gender
                                if not analyzed:
                                    self.total_detections += 1
                                    if gender == 'Male':
                                        self.male_count += 1
                                    else:
                                        self.female_count += 1
                                    if isinstance(age, (int, float)):
                                        self.age_sum += float(age)
                                        self.age_count += 1
                
                if stable_age is not None and stable_gender is not None:
                    label = f"ID:{person_id} {stable_gender}, {stable_age} ans"
                    color = (0, 200, 255) if stable_gender == 'Male' else (255, 100, 200)
                else:
                    label = f"ID:{person_id} Analyse..."
                    color = (128, 128, 128)
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        stats_text = f"Personnes uniques: {self.unique_persons} | H: {self.male_count} F: {self.female_count}"
        cv2.putText(frame, stats_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        return frame
    
    def generate_stream(self):
        """Generate video stream"""
        if not self.connect_stream():
            return
        
        try:
            while True:
                # Grab latest frame
                ret, frame = self.video_reader.read()
                if not ret or frame is None:
                    time.sleep(0.1)
                    continue
                
                processed_frame = self.process_frame(frame)
                
                # Save to database periodically
                now = time.time()
                if now - self.last_save >= self.save_interval:
                    if self.collection is not None:
                        avg_age = (self.age_sum / self.age_count) if self.age_count > 0 else 0
                        doc = {
                            "timestamp": datetime.now(),
                            "age": avg_age,
                            "male": self.male_count,
                            "female": self.female_count,
                            "unique_count": self.unique_persons,
                            "service": "age_gender",
                            "camera_source": str(self.rtsp_url)
                        }
                        try:
                            self.collection.insert_one(doc)
                            print(f"[AgeGender] Saved stats to MongoDB")
                        except Exception as e:
                            print(f"Error saving to MongoDB: {e}")
                    self.last_save = now
                
                # Compress JPG quality slightly for speed if needed
                _, buffer = cv2.imencode(".jpg", processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
        except Exception as e:
            print(f"Error in age_gender stream: {e}")
        finally:
            if self.video_reader:
                self.video_reader.release()
    
    def get_stats(self):
        avg_age = (self.age_sum / self.age_count) if self.age_count > 0 else 0
        gender_ratio = (self.male_count / (self.male_count + self.female_count) * 100) if (self.male_count + self.female_count) > 0 else 0
        
        return {
            "service": "age_gender",
            "status": "running",
            "rtsp_url": f"{self.rtsp_url}",
            "analytics": {
                "total_detections": self.total_detections,
                "unique_persons": self.unique_persons,
                "male_count": self.male_count,
                "female_count": self.female_count,
                "male_percentage": round(gender_ratio, 1),
                "female_percentage": round(100 - gender_ratio, 1),
                "average_age": round(avg_age, 1),
                "tracked_persons": len(self.person_tracker)
            }
        }
    
    def reset_stats(self):
        with self.lock:
            self.total_detections = 0
            self.male_count = 0
            self.female_count = 0
            self.age_sum = 0
            self.age_count = 0
            self.unique_persons = 0
            self.person_tracker = {}
            self.next_person_id = 0
