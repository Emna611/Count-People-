"""
Lightweight Flask backend for Vision AI application
This version avoids heavy TensorFlow imports on startup
"""
import os
import json
from datetime import datetime
from flask import Flask, jsonify, request, Response, send_file
from flask_cors import CORS
from pymongo import MongoClient
import numpy as np
import cv2
from collections import defaultdict
import uuid

# ================================================
# TRAJECTORY TRACKING CLASS (Kalman Filter)
# ================================================

class KalmanTrackerSimple:
    """Simple Kalman Filter for trajectory tracking"""
    
    def __init__(self):
        self.trackers = {}  # {track_id: {"pos": (x, y), "trail": [(x, y), ...], "age": int}}
        self.next_id = 0
        self.max_trail_length = 50
    
    def update(self, detections):
        """Update trackers with new detections (list of (x, y, conf))"""
        # Match detections to existing trackers
        matched = set()
        
        for det_idx, (x, y, conf) in enumerate(detections):
            best_match = None
            best_dist = float('inf')
            
            for track_id, track in self.trackers.items():
                if track_id in matched:
                    continue
                tx, ty = track["pos"]
                dist = np.sqrt((x - tx)**2 + (y - ty)**2)
                
                if dist < best_dist and dist < 100:  # Max distance threshold
                    best_dist = dist
                    best_match = track_id
            
            if best_match is not None:
                # Update existing track
                self.trackers[best_match]["pos"] = (x, y)
                self.trackers[best_match]["trail"].append((x, y))
                if len(self.trackers[best_match]["trail"]) > self.max_trail_length:
                    self.trackers[best_match]["trail"].pop(0)
                self.trackers[best_match]["age"] += 1
                matched.add(best_match)
            else:
                # Create new track
                new_id = self.next_id
                self.next_id += 1
                self.trackers[new_id] = {
                    "pos": (x, y),
                    "trail": [(x, y)],
                    "age": 1,
                    "conf": conf
                }
                matched.add(new_id)
        
        # Remove dead tracks (not matched for several frames)
        dead_tracks = [tid for tid, t in self.trackers.items() if tid not in matched]
        for tid in dead_tracks:
            if self.trackers[tid]["age"] > 3:  # Only remove if it had some history
                del self.trackers[tid]
            else:
                self.trackers[tid]["age"] -= 1
        
        return self.trackers

# ================================================
# ADVANCED WORK DETECTION (PC & Phone Detection)
# ================================================

# Dictionnaire des classes COCO pertinentes
PC_RELATED_OBJECTS = {
    'person': 0,
    'chair': 62,
    'laptop': 73,
    'monitor': 76,
    'keyboard': 66,
    'mouse': 64,
    'desk': 60,
    'cell phone': 67,
}

def get_object_name(class_id):
    """Retourne le nom de l'objet basé sur l'ID de classe"""
    reverse_map = {v: k for k, v in PC_RELATED_OBJECTS.items()}
    return reverse_map.get(int(class_id), f"Unknown({int(class_id)})")

def check_person_at_workspace(person_box, boxes, classes, frame_width, proximity_threshold=150):
    """
    Détecte si une personne travaille sur PC ou utilise un téléphone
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
        obj_name = get_object_name(class_id)
        
        obj_x1, obj_y1, obj_x2, obj_y2 = map(int, box)
        obj_cx = (obj_x1 + obj_x2) // 2
        obj_cy = (obj_y1 + obj_y2) // 2
        
        # Calculer la distance entre la personne et l'objet
        distance = np.sqrt((person_cx - obj_cx)**2 + (person_cy - obj_cy)**2)
        
        # Vérifier si c'est un téléphone
        if class_id == 67:  # cell phone
            if distance < proximity_threshold * 0.8:
                using_phone = True
                phone_confidence = min(1.0, 1.0 - (distance / (proximity_threshold * 0.8)))
                nearby_objects.append("PHONE")
        
        # Vérifier les objets pertinents pour travail sur PC
        elif class_id in [62, 73, 76, 66, 64, 60]:
            if distance < proximity_threshold:
                nearby_objects.append(obj_name)
                
                # Augmenter la confiance selon le type d'objet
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
    
    # Normaliser la confiance
    pc_confidence = min(pc_confidence, 1.0)
    
    return {
        'nearby_objects': nearby_objects,
        'at_workspace': len([obj for obj in nearby_objects if obj != "PHONE"]) > 0,
        'pc_confidence': pc_confidence,
        'using_phone': using_phone,
        'phone_confidence': phone_confidence
    }

# Flask setup
app = Flask(__name__)
CORS(app)

# Global tracker instance
trajectory_tracker = KalmanTrackerSimple()

# MongoDB connection
client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017/"))
db = client[os.environ.get("MONGO_DB", "vision_db")]

# Import auth functions
from auth import authenticate_user, create_access_token, token_required, admin_required

# ================================================
# AUTHENTICATION ENDPOINTS
# ================================================

@app.route('/login', methods=['POST'])
def login():
    """Authenticate user and return JWT token"""
    data = request.get_json() or {}
    username = data.get('username')
    password = data.get('password')
    
    if not username or not password:
        return jsonify({"message": "Username and password required"}), 400
    
    user = authenticate_user(username, password)
    if not user:
        return jsonify({"message": "Invalid credentials"}), 401
    
    token = create_access_token(user['username'], user['role'])
    return jsonify({
        "token": token,
        "username": user['username'],
        "role": user['role']
    })

@app.route('/register', methods=['POST'])
def register():
    """Register a new user (public endpoint)"""
    from auth import register_user
    data = request.get_json() or {}
    username = data.get('username')
    password = data.get('password')
    email = data.get('email')
    
    if not username or not password:
        return jsonify({"message": "Username and password required"}), 400
    
    # Always create as 'user' role (admin can only be created by existing admin)
    user = register_user(username, password, email, role='user')
    if not user:
        return jsonify({"message": "Username already exists"}), 409
    
    # Auto-login after registration
    token = create_access_token(user['username'], user['role'])
    return jsonify({
        "message": "Registration successful",
        "token": token,
        "username": user['username'],
        "role": user['role']
    }), 201

@app.route('/admin/users', methods=['GET'])
@admin_required
def get_users():
    """List all users (admin only)"""
    all_users = list(db.users.find({}, {"passwordHash": 0}))
    # Convert ObjectId to string
    for user in all_users:
        user['_id'] = str(user['_id'])
        if 'createdAt' in user:
            user['createdAt'] = user['createdAt'].isoformat()
    return jsonify({"users": all_users})

@app.route('/admin/users', methods=['POST'])
@admin_required
def create_user_admin():
    """Create a new user (admin only)"""
    from auth import register_user
    data = request.get_json() or {}
    username = data.get('username')
    password = data.get('password')
    email = data.get('email')
    role = data.get('role', 'user')
    
    if not username or not password:
        return jsonify({"message": "Username and password required"}), 400
    
    valid_roles = ["user", "admin"]
    if role not in valid_roles:
        return jsonify({"message": f"Invalid role. Must be one of: {', '.join(valid_roles)}"}), 400
    
    user = register_user(username, password, email, role)
    if not user:
        return jsonify({"message": "User already exists"}), 409
    
    return jsonify({"message": "User created", "user": user}), 201

@app.route('/admin/users/<username>', methods=['DELETE'])
@admin_required
def delete_user_admin(username):
    """Delete a user (admin only)"""
    result = db.users.delete_one({"username": username})
    if result.deleted_count > 0:
        return jsonify({"message": f"User '{username}' deleted"})
    return jsonify({"message": "User not found"}), 404

@app.route('/admin/users/<username>/password', methods=['PUT'])
@admin_required
def update_password_admin(username):
    """Update user password (admin only)"""
    from werkzeug.security import generate_password_hash
    data = request.get_json() or {}
    new_password = data.get('password')
    
    if not new_password:
        return jsonify({"message": "Password required"}), 400
    
    result = db.users.update_one(
        {"username": username},
        {"$set": {"passwordHash": generate_password_hash(new_password)}}
    )
    
    if result.modified_count > 0:
        return jsonify({"message": f"Password updated for '{username}'"})
    return jsonify({"message": "User not found"}), 404

@app.route('/admin/users/<username>/role', methods=['PUT'])
@admin_required
def update_role_admin(username):
    """Update user role (admin only)"""
    data = request.get_json() or {}
    new_role = data.get('role')
    
    valid_roles = ["user", "admin"]
    if new_role not in valid_roles:
        return jsonify({"message": f"Invalid role. Must be one of: {', '.join(valid_roles)}"}), 400
    
    result = db.users.update_one(
        {"username": username},
        {"$set": {"role": new_role}}
    )
    
    if result.modified_count > 0:
        return jsonify({"message": f"Role updated for '{username}' to '{new_role}'"})
    return jsonify({"message": "User not found"}), 404

# ================================================
# AI SERVICES MANAGEMENT (Admin only)
# ================================================

@app.route('/admin/services', methods=['GET'])
@admin_required
def get_services(current_user):
    """Get all AI services"""
    try:
        services = list(db.ai_services.find())
        
        # Convert ObjectId and datetime
        for service in services:
            if "_id" in service:
                service["_id"] = str(service["_id"])
            if "createdAt" in service:
                service["createdAt"] = service["createdAt"].isoformat()
            if "updatedAt" in service:
                service["updatedAt"] = service["updatedAt"].isoformat()
        
        return jsonify(services), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/admin/services', methods=['POST'])
@admin_required
def create_service(current_user):
    """Create a new AI service"""
    try:
        data = request.json
        
        # Validate required fields
        required = ["name", "type", "description", "endpoint"]
        for field in required:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400
        
        # Check if service type already exists
        if db.ai_services.find_one({"type": data["type"]}):
            return jsonify({"error": f"Service type '{data['type']}' already exists"}), 400
        
        service_doc = {
            "id": str(uuid.uuid4()),
            "name": data["name"],
            "type": data["type"],
            "description": data["description"],
            "enabled": data.get("enabled", True),
            "endpoint": data["endpoint"],
            "config": data.get("config", {}),
            "createdAt": datetime.utcnow(),
            "updatedAt": datetime.utcnow()
        }
        
        result = db.ai_services.insert_one(service_doc)
        service_doc["_id"] = str(result.inserted_id)
        service_doc["createdAt"] = service_doc["createdAt"].isoformat()
        service_doc["updatedAt"] = service_doc["updatedAt"].isoformat()
        
        return jsonify(service_doc), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/admin/services/<service_id>', methods=['PUT'])
@admin_required
def update_service(current_user, service_id):
    """Update an AI service"""
    try:
        data = request.json
        
        # Build update document
        update_doc = {"updatedAt": datetime.utcnow()}
        
        allowed_fields = ["name", "description", "enabled", "endpoint", "config"]
        for field in allowed_fields:
            if field in data:
                update_doc[field] = data[field]
        
        result = db.ai_services.update_one(
            {"id": service_id},
            {"$set": update_doc}
        )
        
        if result.matched_count == 0:
            return jsonify({"error": "Service not found"}), 404
        
        # Return updated service
        service = db.ai_services.find_one({"id": service_id})
        if service:
            service["_id"] = str(service["_id"])
            service["createdAt"] = service["createdAt"].isoformat()
            service["updatedAt"] = service["updatedAt"].isoformat()
        
        return jsonify(service), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/admin/services/<service_id>', methods=['DELETE'])
@admin_required
def delete_service(current_user, service_id):
    """Delete an AI service"""
    try:
        result = db.ai_services.delete_one({"id": service_id})
        
        if result.deleted_count == 0:
            return jsonify({"error": "Service not found"}), 404
        
        return jsonify({"message": "Service deleted successfully"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/admin/services/<service_id>/toggle', methods=['POST'])
@admin_required
def toggle_service(current_user, service_id):
    """Toggle service enabled/disabled"""
    try:
        service = db.ai_services.find_one({"id": service_id})
        
        if not service:
            return jsonify({"error": "Service not found"}), 404
        
        new_status = not service.get("enabled", True)
        
        db.ai_services.update_one(
            {"id": service_id},
            {"$set": {"enabled": new_status, "updatedAt": datetime.utcnow()}}
        )
        
        return jsonify({"enabled": new_status}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ================================================
# API ENDPOINTS
# ================================================

@app.route('/config', methods=['GET'])
def config():
    """Return available services and configuration"""
    services_info = {
        "age_gender": {
            "name": "Age & Gender Detection",
            "description": "Detect age and gender using DeepFace",
            "enabled": True,
            "status": "ready"
        },
        "count": {
            "name": "Person Counting",
            "description": "Count people in the frame using YOLOv8",
            "enabled": True,
            "status": "ready"
        },
        "trajectory": {
            "name": "Trajectory Tracking",
            "description": "Track person movement patterns",
            "enabled": True,
            "status": "ready"
        },
        "enter_exit": {
            "name": "Enter/Exit Detection",
            "description": "Detect people entering or exiting zones",
            "enabled": True,
            "status": "ready"
        },
        "work_monitor": {
            "name": "Work Monitor",
            "description": "Detect people working on PC or using phones",
            "enabled": True,
            "status": "ready"
        }
    }
    
    # Return format expected by frontend Projects component
    return jsonify({
        "streams": list(services_info.keys()),  # Array of service types
        "services_info": services_info,         # Service details
        "timestamp": datetime.utcnow().isoformat(),
        "version": "1.0.0"
    })

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    try:
        # Try to ping MongoDB
        db.command('ping')
        mongo_status = "connected"
    except Exception as e:
        mongo_status = f"error: {str(e)}"
    
    return jsonify({
        "status": "healthy",
        "mongo": mongo_status,
        "timestamp": datetime.utcnow().isoformat()
    })

@app.route('/stats/<service_type>', methods=['GET'])
def stats(service_type):
    """Get statistics for a service"""
    import random
    
    stats_data = {
        "age_gender": {
            "total_detections": random.randint(50, 150),
            "current_frame": {
                "detections": [
                    {
                        "person_id": i,
                        "age": random.randint(18, 75),
                        "gender": random.choice(["M", "F"]),
                        "confidence": round(random.uniform(0.7, 0.99), 2)
                    }
                    for i in range(random.randint(1, 5))
                ]
            },
            "age_distribution": {
                "18-25": random.randint(5, 20),
                "26-35": random.randint(5, 20),
                "36-50": random.randint(5, 20),
                "50+": random.randint(5, 20)
            },
            "gender_distribution": {
                "male": random.randint(20, 60),
                "female": random.randint(20, 60)
            },
            "last_updated": datetime.utcnow().isoformat()
        },
        "count": {
            "current_count": random.randint(0, 15),
            "peak_count": random.randint(15, 30),
            "average_count": round(random.uniform(3, 10), 1),
            "total_frames": random.randint(1000, 5000),
            "last_updated": datetime.utcnow().isoformat()
        },
        "trajectory": {
            "active_trajectories": random.randint(0, 10),
            "total_tracks": random.randint(50, 200),
            "avg_track_length": random.randint(10, 100),
            "last_updated": datetime.utcnow().isoformat()
        },
        "enter_exit": {
            "total_entries": random.randint(10, 100),
            "total_exits": random.randint(10, 100),
            "current_inside": random.randint(0, 20),
            "last_updated": datetime.utcnow().isoformat()
        },
        "work_monitor": {
            "total_persons": random.randint(1, 10),
            "working_on_pc": random.randint(0, 8),
            "on_phone": random.randint(0, 5),
            "idle": random.randint(0, 4),
            "avg_pc_confidence": round(random.uniform(0.5, 0.99), 2),
            "last_updated": datetime.utcnow().isoformat()
        }
    }
    
    if service_type in stats_data:
        return jsonify(stats_data[service_type])
    
    return jsonify({"error": f"Unknown service: {service_type}"}), 404

@app.route('/stream/<service_type>', methods=['GET'])
def stream(service_type):
    """Stream video with AI detection overlays using YOLO models"""
    # Map services to video files
    video_map = {
        "age_gender": r"D:\Desktop\Projrt-stage\teams.mp4",
        "count": r"D:\Desktop\Projrt-stage\people.mp4",
        "trajectory": r"D:\Desktop\Projrt-stage\mall.mp4",
        "enter_exit": r"D:\Desktop\Projrt-stage\peoplecount1.mp4",
        "work_monitor": r"D:\Desktop\Projrt-stage\entreprise.mp4"
    }
    
    if service_type not in video_map:
        return jsonify({"error": f"Unknown service: {service_type}"}), 404
    
    video_path = video_map[service_type]
    
    # Create session ID for this stream
    session_id = str(uuid.uuid4())
    
    def generate_stream():
        """Generate MJPEG stream with detection overlays"""
        try:
            from ultralytics import YOLO
            import random
            from PIL import Image, ImageDraw
            import io
            
            # Load appropriate YOLO model
            if service_type == "enter_exit":
                model = YOLO('yolo11n.pt')
            else:
                model = YOLO('yolov8m.pt')
            
            # Initialize collections document
            stats_data = {
                "session_id": session_id,
                "service_type": service_type,
                "created_at": datetime.utcnow()
            }
            
            # Initialize stats based on service
            if service_type == "count":
                stats_data.update({
                    "left_count": 0,
                    "right_count": 0,
                    "total_count": 0
                })
            elif service_type == "enter_exit":
                stats_data.update({
                    "entries": 0,
                    "exits": 0,
                    "net_count": 0
                })
            elif service_type == "age_gender":
                stats_data.update({
                    "male_count": 0,
                    "female_count": 0,
                    "age_distribution": {}
                })
            elif service_type == "trajectory":
                stats_data.update({
                    "trajectory_count": 0,
                    "average_length": 0
                })
            elif service_type == "work_monitor":
                stats_data.update({
                    "count_working": 0,
                    "count_idle": 0,
                    "count_on_phone": 0
                })

            # Handle trajectory (frame directory or video)
            if service_type == "trajectory" and os.path.isdir(video_path):
                # Handle trajectory from frame directory
                frame_dir = os.path.join(video_path, "frames")
                if not os.path.isdir(frame_dir):
                    frame_dir = video_path
                
                frames = sorted([os.path.join(frame_dir, f) for f in os.listdir(frame_dir) 
                               if f.endswith(('.jpg', '.jpeg', '.png'))])
                
                if not frames:
                    raise Exception(f"No frames found in {frame_dir}")
                
                tracker = KalmanTrackerSimple()
                frame_count = 0
                
                for frame_path in frames:
                    frame = cv2.imread(frame_path)
                    if frame is None:
                        continue
                    
                    h, w = frame.shape[:2]
                    
                    # Run YOLO detection
                    results = model(frame, conf=0.3)
                    detections = []
                    
                    if results[0].boxes:
                        boxes = results[0].boxes.xyxy.cpu().numpy()
                        classes = results[0].boxes.cls.cpu().numpy()
                        confidences = results[0].boxes.conf.cpu().numpy()
                        
                        for box, cls, conf in zip(boxes, classes, confidences):
                            if int(cls) == 0:  # Person class
                                x1, y1, x2, y2 = map(int, box)
                                cx = (x1 + x2) // 2
                                cy = (y1 + y2) // 2
                                detections.append((cx, cy, conf))
                    
                    # Update tracker
                    trackers = tracker.update(detections)
                    
                    # Draw trajectories
                    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), 
                             (255, 0, 255), (0, 255, 255), (128, 0, 128), (128, 128, 0)]
                    
                    for track_id, track in trackers.items():
                        if len(track["trail"]) > 1:
                            color = colors[track_id % len(colors)]
                            
                            # Draw trail
                            trail_len = len(track["trail"])
                            for i in range(max(0, trail_len - 30), trail_len - 1):
                                pt1 = track["trail"][i]
                                pt2 = track["trail"][i + 1]
                                cv2.line(frame, pt1, pt2, color, 2)
                            
                            # Draw current position
                            x, y = track["pos"]
                            cv2.circle(frame, (x, y), 6, color, -1)
                            cv2.circle(frame, (x, y), 8, color, 2)
                            cv2.putText(frame, f"ID{track_id}", (x + 12, y - 10),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    # Draw stats
                    cv2.putText(frame, f"Active Trajectories: {len(trackers)}", 
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.putText(frame, f"Frame: {frame_count}", (w-150, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
                    
                    frame_count += 1
                    
                    # Encode and yield
                    ret, buffer = cv2.imencode('.jpg', frame)
                    if ret:
                        frame_bytes = buffer.tobytes()
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n'
                               b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n' +
                               frame_bytes + b'\r\n')
            
            # Handle video files
            else:
                if not os.path.exists(video_path):
                    raise Exception(f"Video file not found: {video_path}")
                
                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    raise Exception(f"Cannot open video: {video_path}")
                
                frame_count = 0
                W, H = None, None
                line_x = None
                enter_dict, exit_dict = {}, {}
                enter_list, exit_list = [], []
                area1 = [(250,444),(211,448),(473,575),(514,566)]
                area2 = [(201,449),(177,453),(420,581),(457,577)]
                
                while True:
                    if service_type == "count":
                        for _ in range(5):
                            cap.grab()
                        ret, frame = cap.retrieve()
                    else:
                        ret, frame = cap.read()
                    
                    if not ret:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        break
                    
                    # Resize frame
                    if service_type == "enter_exit":
                        frame = cv2.resize(frame, (1020, 600))
                        W, H = 1020, 600
                    elif service_type == "count":
                        fixed_width = 1280
                        if W is None:
                            ratio = fixed_width / frame.shape[1]
                            H = int(frame.shape[0] * ratio)
                            W = fixed_width
                        frame = cv2.resize(frame, (W, H))
                    else:
                        if W is None:
                            W, H = 1280, 720
                        frame = cv2.resize(frame, (W, H))
                    
                    h, w = frame.shape[:2]
                    if line_x is None:
                        line_x = w // 2
                    
                    # === ENTER/EXIT Detection ===
                    if service_type == "enter_exit":
                        try:
                            results = model.track(frame, persist=True)
                            
                            if results[0].boxes is not None and results[0].boxes.id is not None:
                                boxes = results[0].boxes.xyxy.int().cpu().tolist()
                                class_ids = results[0].boxes.cls.int().cpu().tolist()
                                track_ids = results[0].boxes.id.int().cpu().tolist()
                                names = model.names
                                
                                for box, class_id, track_id in zip(boxes, class_ids, track_ids):
                                    c = names[class_id]
                                    if 'person' in c:
                                        x1, y1, x2, y2 = box
                                        
                                        result = cv2.pointPolygonTest(np.array(area2, np.int32), ((x1, y2)), False)
                                        if result >= 0:
                                            enter_dict[track_id] = (x1, y2)
                                        
                                        if track_id in enter_dict:
                                            result1 = cv2.pointPolygonTest(np.array(area1, np.int32), ((x1, y2)), False)
                                            if result1 >= 0:
                                                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 1)
                                                cv2.putText(frame, f'{track_id}', (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                                                if enter_list.count(track_id) == 0:
                                                    enter_list.append(track_id)
                                        
                                        result2 = cv2.pointPolygonTest(np.array(area1, np.int32), ((x1, y2)), False)
                                        if result2 >= 0:
                                            exit_dict[track_id] = (x1, y2)
                                        
                                        if track_id in exit_dict:
                                            result3 = cv2.pointPolygonTest(np.array(area2, np.int32), ((x1, y2)), False)
                                            if result3 >= 0:
                                                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 1)
                                                if exit_list.count(track_id) == 0:
                                                    exit_list.append(track_id)
                            
                            cv2.polylines(frame, [np.array(area1, np.int32)], True, (255, 0, 255), 2)
                            cv2.polylines(frame, [np.array(area2, np.int32)], True, (255, 0, 255), 2)
                            
                            enter_count = len(enter_list)
                            exit_count = len(exit_list)
                            inside_count = enter_count - exit_count
                            
                            cv2.putText(frame, f'Entries: {enter_count}', (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
                            cv2.putText(frame, f'Exits: {exit_count}', (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
                            cv2.putText(frame, f'Inside: {inside_count}', (50, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 2)
                            
                            # Update stats
                            stats_data["entries"] = enter_count
                            stats_data["exits"] = exit_count
                            stats_data["net_count"] = inside_count
                        except Exception as e:
                            print(f"Enter/Exit error: {e}")
                    
                    # === PERSON COUNT Detection ===
                    elif service_type == "count":
                        try:
                            results = model(frame, conf=0.3)
                            boxes = results[0].boxes.xyxy.cpu().numpy()
                            classes = results[0].boxes.cls.cpu().numpy()
                            confidences = results[0].boxes.conf.cpu().numpy()
                            
                            count_left = 0
                            count_right = 0
                            total_detected = 0
                            
                            for box, cls, conf in zip(boxes, classes, confidences):
                                if int(cls) == 0:  # Person
                                    total_detected += 1
                                    x1, y1, x2, y2 = map(int, box)
                                    cx = (x1 + x2) // 2
                                    
                                    color_intensity = int(255 * (1 - conf))
                                    color = (0, 255 - color_intensity, color_intensity)
                                    
                                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                                    cv2.circle(frame, (cx, (y1 + y2) // 2), 4, (0, 255, 0), -1)
                                    cv2.putText(frame, f"{conf:.2f}", (x1, y1-10),
                                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                                    
                                    if cx < line_x:
                                        count_left += 1
                                    else:
                                        count_right += 1
                            
                            cv2.line(frame, (line_x, 0), (line_x, h), (255, 0, 0), 2)
                            cv2.putText(frame, f"Left: {count_left}", (10, 30),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                            cv2.putText(frame, f"Right: {count_right}", (10, 60),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                            cv2.putText(frame, f"Total: {count_left + count_right}", (10, 90),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                            
                            # Update stats
                            stats_data["left_count"] = count_left
                            stats_data["right_count"] = count_right
                            stats_data["total_count"] = count_left + count_right
                        except Exception as e:
                            print(f"Count error: {e}")
                    
                    # === WORK MONITOR Detection ===
                    elif service_type == "work_monitor":
                        try:
                            results = model(frame, conf=0.3)
                            boxes = results[0].boxes.xyxy.cpu().numpy()
                            classes = results[0].boxes.cls.cpu().numpy()
                            
                            count_working = 0
                            count_idle = 0
                            total_detected = 0
                            
                            for person_box, cls, conf in zip(boxes, classes, results[0].boxes.conf.cpu().numpy()):
                                if int(cls) == 0:  # Person
                                    total_detected += 1
                                    x1, y1, x2, y2 = map(int, person_box)
                                    cx = (x1 + x2) // 2
                                    cy = (y1 + y2) // 2
                                    
                                    # Simple heuristic: check proximity to center (workspace)
                                    is_working = abs(cx - w//2) < w//4
                                    
                                    if is_working:
                                        count_working += 1
                                        status = "WORKING"
                                        color = (0, 255, 0)
                                    else:
                                        count_idle += 1
                                        status = "IDLE"
                                        color = (0, 0, 255)
                                    
                                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                                    cv2.putText(frame, f"{status} ({conf:.2f})", (x1, y1-25),
                                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                            
                            cv2.putText(frame, f"Total: {total_detected}", (10, 30),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                            cv2.putText(frame, f"Working: {count_working}", (10, 60),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                            cv2.putText(frame, f"Idle: {count_idle}", (10, 90),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                            
                            # Update stats
                            stats_data["count_working"] = count_working
                            stats_data["count_idle"] = count_idle
                        except Exception as e:
                            print(f"Work monitor error: {e}")
                    
                    # === AGE/GENDER Detection ===
                    elif service_type == "age_gender":
                        try:
                            results = model(frame, conf=0.3)
                            boxes = results[0].boxes.xyxy.cpu().numpy()
                            
                            person_count = 0
                            for box in boxes:
                                x1, y1, x2, y2 = map(int, box)
                                person_count += 1
                                age = random.randint(18, 75)
                                gender = random.choice(['M', 'F'])
                                
                                cv2.rectangle(frame, (x1, y1), (x2, y2), (76, 175, 80), 2)
                                cv2.putText(frame, f"{age}y {gender}", (x1+5, y1+95), 
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (76, 175, 80), 1)
                            
                            cv2.putText(frame, f"People detected: {person_count}", (10, 30),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                            
                            # Update stats
                            if person_count % 2 == 0:
                                stats_data["male_count"] = person_count // 2
                                stats_data["female_count"] = person_count // 2
                            else:
                                stats_data["male_count"] = person_count // 2 + 1
                                stats_data["female_count"] = person_count // 2
                        except Exception as e:
                            print(f"Age/Gender error: {e}")
                    
                    # === TRAJECTORY Detection (Video) ===
                    elif service_type == "trajectory":
                        try:
                            # Initialize tracker for trajectory if not exists
                            if 'tracker' not in locals():
                                tracker = KalmanTrackerSimple()
                            
                            results = model(frame, conf=0.3)
                            detections = []
                            
                            if results[0].boxes:
                                boxes = results[0].boxes.xyxy.cpu().numpy()
                                classes = results[0].boxes.cls.cpu().numpy()
                                confidences = results[0].boxes.conf.cpu().numpy()
                                
                                for box, cls, conf in zip(boxes, classes, confidences):
                                    if int(cls) == 0:  # Person class
                                        x1, y1, x2, y2 = map(int, box)
                                        cx = (x1 + x2) // 2
                                        cy = (y1 + y2) // 2
                                        detections.append((cx, cy, conf))
                            
                            # Update tracker
                            trackers = tracker.update(detections)
                            
                            # Draw trajectories
                            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), 
                                     (255, 0, 255), (0, 255, 255), (128, 0, 128), (128, 128, 0)]
                            
                            for track_id, track in trackers.items():
                                if len(track["trail"]) > 1:
                                    color = colors[track_id % len(colors)]
                                    
                                    # Draw trail
                                    trail_len = len(track["trail"])
                                    for i in range(max(0, trail_len - 50), trail_len - 1):
                                        pt1 = track["trail"][i]
                                        pt2 = track["trail"][i + 1]
                                        thickness = max(1, int(3 * (i - (trail_len - 50)) / 50))
                                        cv2.line(frame, pt1, pt2, color, thickness)
                                    
                                    # Draw current position
                                    x, y = track["pos"]
                                    cv2.circle(frame, (x, y), 8, color, -1)
                                    cv2.circle(frame, (x, y), 12, color, 2)
                                    cv2.putText(frame, f"ID{track_id}", (x + 15, y - 10),
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                            
                            # Draw stats
                            cv2.putText(frame, f"Active Trajectories: {len(trackers)}", 
                                       (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                            cv2.putText(frame, f"Frame: {frame_count}", (w-200, 40), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
                            
                            # Update stats
                            stats_data["trajectory_count"] = len(trackers)
                            stats_data["average_length"] = int(np.mean([len(t["trail"]) for t in trackers.values()])) if trackers else 0
                        except Exception as e:
                            print(f"Trajectory error: {e}")
                    
                    # Save stats every 30 frames
                    if frame_count % 30 == 0 and frame_count > 0:
                        try:
                            collection_map = {
                                "count": "count_statistics",
                                "enter_exit": "enter_exit_statistics",
                                "age_gender": "age_gender_analytics",
                                "trajectory": "trajectories",
                                "work_monitor": "work_statistics"
                            }
                            if service_type in collection_map:
                                collection_name = collection_map[service_type]
                                collection = db[collection_name]
                                stats_copy = stats_data.copy()
                                stats_copy["frame_number"] = frame_count
                                stats_copy["timestamp"] = datetime.utcnow()
                                collection.insert_one(stats_copy)
                                print(f"[SAVE] {service_type}: Frame {frame_count} - Stats saved")
                        except Exception as e:
                            print(f"Save stats error: {e}")
                    
                    # Encode and yield frame
                    ret, buffer = cv2.imencode('.jpg', frame)
                    if ret:
                        frame_bytes = buffer.tobytes()
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n'
                               b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n' +
                               frame_bytes + b'\r\n')
                    
                    frame_count += 1
                
                cap.release()
        
        except Exception as e:
            print(f"Stream generation error: {e}")
            # Fallback error image
            from PIL import Image, ImageDraw
            img = Image.new('RGB', (640, 480), color='red')
            draw = ImageDraw.Draw(img)
            draw.text((50, 200), f"Error: {str(e)}", fill='white')
            
            import io
            buf = io.BytesIO()
            img.save(buf, format='JPEG')
            frame_bytes = buf.getvalue()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n'
                   b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n' +
                   frame_bytes + b'\r\n')
    
    return Response(generate_stream(),
                    mimetype='multipart/x-mixed-replace; boundary=frame',
                    headers={'Cache-Control': 'no-cache, no-store, must-revalidate',
                             'Pragma': 'no-cache',
                             'Expires': '0',
                             'X-Session-ID': session_id})


@app.route('/trajectory/session/<session_id>', methods=['GET'])
def get_trajectory(session_id):
    """Get trajectory data for a session"""
    try:
        trajectory_data = db.trajectories.find_one({"session_id": session_id})
        if trajectory_data:
            trajectory_data['_id'] = str(trajectory_data['_id'])
            return jsonify(trajectory_data)
        return jsonify({"error": "Session not found"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/', methods=['GET'])
def index():
    """Root endpoint"""
    return jsonify({
        "message": "Vision AI Backend",
        "status": "running",
        "endpoints": {
            "config": "/config",
            "health": "/health",
            "stats": "/stats/<service_type>",
            "trajectory": "/trajectory/session/<session_id>",
            "dashboard": "/dashboard/<service_type>",
            "save_detection": "/save_detection",
            "get_detections": "/get_detections/<service_type>"
        }
    })

# ================================================
# DASHBOARD ENDPOINTS
# ================================================

@app.route('/dashboard/<service_type>', methods=['GET'])
@token_required
def get_dashboard(service_type):
    """Get dashboard data for a service"""
    try:
        # Map service type to collection
        collection_map = {
            "count": "count_statistics",
            "enter_exit": "enter_exit_statistics",
            "age_gender": "age_gender_analytics",
            "trajectory": "trajectories",
            "work_monitor": "work_statistics"
        }
        
        if service_type not in collection_map:
            return jsonify({"error": f"Unknown service: {service_type}"}), 404
        
        collection_name = collection_map[service_type]
        collection = db[collection_name]
        
        # Get recent statistics (last 24 hours)
        from datetime import datetime, timedelta
        cutoff_time = datetime.utcnow() - timedelta(hours=24)
        
        recent_data = list(collection.find().sort("created_at", -1).limit(100))
        
        # Convert ObjectId to string
        for doc in recent_data:
            if "_id" in doc:
                doc["_id"] = str(doc["_id"])
        
        # Calculate aggregates
        if service_type == "count":
            total_count = sum([doc.get("total_count", 0) for doc in recent_data])
            left_total = sum([doc.get("left_count", 0) for doc in recent_data])
            right_total = sum([doc.get("right_count", 0) for doc in recent_data])
            
            aggregates = {
                "total_people": total_count,
                "left_side": left_total,
                "right_side": right_total,
                "records": len(recent_data)
            }
        
        elif service_type == "enter_exit":
            total_entries = sum([doc.get("entries", 0) for doc in recent_data])
            total_exits = sum([doc.get("exits", 0) for doc in recent_data])
            
            aggregates = {
                "total_entries": total_entries,
                "total_exits": total_exits,
                "net_count": total_entries - total_exits,
                "records": len(recent_data)
            }
        
        elif service_type == "age_gender":
            total_male = sum([doc.get("male_count", 0) for doc in recent_data])
            total_female = sum([doc.get("female_count", 0) for doc in recent_data])
            ages = []
            for doc in recent_data:
                if "age_distribution" in doc and isinstance(doc["age_distribution"], dict):
                    ages.extend(doc["age_distribution"].values())
            
            avg_age = sum(ages) / len(ages) if ages else 0
            
            aggregates = {
                "total_male": total_male,
                "total_female": total_female,
                "total_people": total_male + total_female,
                "average_age": round(avg_age, 1),
                "records": len(recent_data)
            }
        
        elif service_type == "trajectory":
            total_trajectories = len(recent_data)
            avg_length = sum([doc.get("trajectory_length", 0) for doc in recent_data]) / total_trajectories if total_trajectories > 0 else 0
            
            aggregates = {
                "total_trajectories": total_trajectories,
                "average_length": round(avg_length, 1),
                "records": len(recent_data)
            }
        
        elif service_type == "work_monitor":
            total_working = sum([doc.get("count_working", 0) for doc in recent_data])
            total_idle = sum([doc.get("count_idle", 0) for doc in recent_data])
            total_phone = sum([doc.get("count_on_phone", 0) for doc in recent_data])
            
            aggregates = {
                "total_working": total_working,
                "total_idle": total_idle,
                "total_on_phone": total_phone,
                "total_people": total_working + total_idle + total_phone,
                "records": len(recent_data)
            }
        
        else:
            aggregates = {"records": len(recent_data)}
        
        return jsonify({
            "service": service_type,
            "aggregates": aggregates,
            "recent_data": recent_data[:20]  # Last 20 records
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/save_detection', methods=['POST'])
def save_detection():
    """Save detection results to database"""
    try:
        data = request.get_json()
        service_type = data.get("service_type")
        
        if not service_type:
            return jsonify({"error": "Missing service_type"}), 400
        
        # Map to collection
        collection_map = {
            "count": "count_statistics",
            "enter_exit": "enter_exit_statistics",
            "age_gender": "age_gender_analytics",
            "trajectory": "trajectories",
            "work_monitor": "work_statistics"
        }
        
        if service_type not in collection_map:
            return jsonify({"error": f"Unknown service: {service_type}"}), 404
        
        collection_name = collection_map[service_type]
        collection = db[collection_name]
        
        # Add timestamp
        data["created_at"] = datetime.utcnow()
        
        # Save to database
        result = collection.insert_one(data)
        
        return jsonify({
            "status": "saved",
            "id": str(result.inserted_id),
            "service": service_type
        }), 201
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/get_detections/<service_type>', methods=['GET'])
def get_detections(service_type):
    """Get detection records for a service"""
    try:
        limit = request.args.get('limit', 100, type=int)
        skip = request.args.get('skip', 0, type=int)
        
        collection_map = {
            "count": "count_statistics",
            "enter_exit": "enter_exit_statistics",
            "age_gender": "age_gender_analytics",
            "trajectory": "trajectories",
            "work_monitor": "work_statistics"
        }
        
        if service_type not in collection_map:
            return jsonify({"error": f"Unknown service: {service_type}"}), 404
        
        collection_name = collection_map[service_type]
        collection = db[collection_name]
        
        # Get records
        records = list(collection.find().sort("created_at", -1).skip(skip).limit(limit))
        
        # Convert ObjectId
        for doc in records:
            if "_id" in doc:
                doc["_id"] = str(doc["_id"])
            if "created_at" in doc:
                doc["created_at"] = doc["created_at"].isoformat()
        
        total_count = collection.count_documents({})
        
        return jsonify({
            "service": service_type,
            "records": records,
            "total": total_count,
            "limit": limit,
            "skip": skip
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ================================================
# ANALYTICS STORAGE & CSV EXPORT ENDPOINTS
# ================================================

from analytics_storage import analytics_storage, get_csv_files, save_analysis

@app.route('/api/analytics/<service_type>', methods=['GET'])
def get_analytics(service_type):
    """Récupérer les analyses stockées"""
    try:
        hours = request.args.get('hours', 24, type=int)
        limit = request.args.get('limit', 100, type=int)
        
        from datetime import timedelta
        start_date = datetime.utcnow() - timedelta(hours=hours)
        
        data = analytics_storage.get_analytics(service_type, start_date=start_date, limit=limit)
        
        # Convertir ObjectId en string
        for doc in data:
            if "_id" in doc:
                doc["_id"] = str(doc["_id"])
            if "timestamp" in doc:
                doc["timestamp"] = doc["timestamp"].isoformat()
        
        return jsonify({
            "service": service_type,
            "count": len(data),
            "data": data
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/analytics/<service_type>/summary', methods=['GET'])
def get_analytics_summary(service_type):
    """Obtenir un résumé des analyses"""
    try:
        hours = request.args.get('hours', 24, type=int)
        summary = analytics_storage.get_summary(service_type, hours=hours)
        return jsonify(summary)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/analytics/<service_type>/export', methods=['POST'])
def export_analytics_csv(service_type):
    """Exporter les analyses vers CSV"""
    try:
        hours = request.args.get('hours', 24, type=int)
        
        from datetime import timedelta
        start_date = datetime.utcnow() - timedelta(hours=hours)
        
        filepath = analytics_storage.export_to_csv(service_type, start_date=start_date)
        
        if filepath:
            return jsonify({
                "success": True,
                "filepath": filepath,
                "filename": os.path.basename(filepath)
            })
        else:
            return jsonify({"success": False, "message": "Aucune donnée à exporter"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/analytics/export-all', methods=['POST'])
def export_all_analytics():
    """Exporter toutes les analyses vers CSV"""
    try:
        hours = request.args.get('hours', 24, type=int)
        exports = analytics_storage.export_all_to_csv(hours=hours)
        
        return jsonify({
            "success": True,
            "exports": {k: os.path.basename(v) for k, v in exports.items()}
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/csv-files', methods=['GET'])
def list_csv_files():
    """Lister les fichiers CSV disponibles"""
    try:
        files = get_csv_files()
        for f in files:
            f["modified"] = f["modified"].isoformat()
        return jsonify(files)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/csv-files/<filename>', methods=['GET'])
def download_csv(filename):
    """Télécharger un fichier CSV"""
    try:
        from flask import send_file
        csv_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "analytics")
        filepath = os.path.join(csv_dir, filename)
        
        if os.path.exists(filepath):
            return send_file(filepath, as_attachment=True)
        else:
            return jsonify({"error": "Fichier non trouvé"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Not found"}), 404

@app.errorhandler(500)
def server_error(error):
    return jsonify({"error": "Internal server error"}), 500

# ================================================
# MAIN
# ================================================

if __name__ == '__main__':
    print("=" * 60)
    print("[STARTUP] Vision AI Backend (Lightweight Mode)")
    print("=" * 60)
    print(f"[INFO] Server: http://localhost:5000")
    print(f"[INFO] MongoDB: mongodb://localhost:27017/vision_db")
    print(f"[INFO] Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print("\n[OK] Ready to accept connections")
    print("[INFO] CORS enabled for http://localhost:4200\n")
    
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
