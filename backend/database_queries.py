"""
MongoDB Query Tools - Vision Processing System
Utility functions for common database operations
"""

from pymongo import MongoClient
from datetime import datetime, timedelta
import os
import json

class DatabaseQueries:
    def __init__(self):
        self.client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017/"))
        self.db = self.client[os.environ.get("MONGO_DB", "vision_db")]
    
    # ==================== USERS ====================
    def get_user(self, username: str):
        """Get user by username"""
        return self.db['users'].find_one({"username": username})
    
    def get_all_users(self):
        """Get all users"""
        return list(self.db['users'].find({}))
    
    def create_user(self, username: str, email: str, role: str):
        """Create a new user"""
        user = {
            "username": username,
            "email": email,
            "role": role,
            "created_at": datetime.utcnow(),
            "last_login": None,
            "is_active": True
        }
        return self.db['users'].insert_one(user).inserted_id
    
    # ==================== TRAJECTORIES ====================
    def get_trajectories(self, session_id: str):
        """Get all trajectories for a session"""
        return list(self.db['trajectories'].find({"session_id": session_id}))
    
    def save_trajectory(self, track_id: str, person_id: int, session_id: str, 
                       points: list, first_seen, last_seen, duration, 
                       trajectory_length, average_speed):
        """Save trajectory data"""
        doc = {
            "track_id": track_id,
            "person_id": person_id,
            "session_id": session_id,
            "points": points,
            "first_seen": first_seen,
            "last_seen": last_seen,
            "duration": duration,
            "trajectory_length": trajectory_length,
            "average_speed": average_speed,
            "created_at": datetime.utcnow()
        }
        return self.db['trajectories'].insert_one(doc).inserted_id
    
    def get_trajectory_by_track_id(self, track_id: str):
        """Get trajectory by track ID"""
        return self.db['trajectories'].find_one({"track_id": track_id})
    
    # ==================== COUNT STATISTICS ====================
    def save_count_stats(self, left_count: int, right_count: int, total_count: int,
                        average_confidence: float, session_id: str):
        """Save count statistics"""
        doc = {
            "timestamp": datetime.utcnow(),
            "session_id": session_id,
            "left_count": left_count,
            "right_count": right_count,
            "total_count": total_count,
            "average_confidence": average_confidence,
            "created_at": datetime.utcnow()
        }
        return self.db['count_statistics'].insert_one(doc).inserted_id
    
    def get_count_stats(self, session_id: str):
        """Get count statistics for a session"""
        return list(self.db['count_statistics'].find({"session_id": session_id}))
    
    def get_latest_count_stats(self):
        """Get latest count statistics"""
        return self.db['count_statistics'].find_one({}, sort=[("created_at", -1)])
    
    # ==================== AGE & GENDER ====================
    def save_age_gender_stats(self, total_detections: int, male_count: int, 
                             female_count: int, average_age: float,
                             age_distribution: dict, session_id: str):
        """Save age and gender statistics"""
        doc = {
            "timestamp": datetime.utcnow(),
            "session_id": session_id,
            "total_detections": total_detections,
            "male_count": male_count,
            "female_count": female_count,
            "average_age": average_age,
            "age_distribution": age_distribution,
            "created_at": datetime.utcnow()
        }
        return self.db['age_gender_analytics'].insert_one(doc).inserted_id
    
    def get_age_gender_stats(self, session_id: str):
        """Get age and gender statistics for a session"""
        return list(self.db['age_gender_analytics'].find({"session_id": session_id}))
    
    def get_latest_age_gender_stats(self):
        """Get latest age and gender statistics"""
        return self.db['age_gender_analytics'].find_one({}, sort=[("created_at", -1)])
    
    # ==================== ENTER/EXIT ====================
    def save_enter_exit_stats(self, entries: int, exits: int, net_count: int, session_id: str):
        """Save enter/exit statistics"""
        doc = {
            "timestamp": datetime.utcnow(),
            "session_id": session_id,
            "entries": entries,
            "exits": exits,
            "net_count": net_count,
            "created_at": datetime.utcnow()
        }
        return self.db['enter_exit_statistics'].insert_one(doc).inserted_id
    
    def get_enter_exit_stats(self, session_id: str):
        """Get enter/exit statistics for a session"""
        return list(self.db['enter_exit_statistics'].find({"session_id": session_id}))
    
    # ==================== SESSIONS ====================
    def create_session(self, session_id: str, service_type: str, rtsp_url: str):
        """Create a new session"""
        doc = {
            "session_id": session_id,
            "start_time": datetime.utcnow(),
            "service_type": service_type,
            "rtsp_url": rtsp_url,
            "status": "running",
            "created_at": datetime.utcnow()
        }
        return self.db['sessions'].insert_one(doc).inserted_id
    
    def end_session(self, session_id: str, total_frames: int = 0, fps: int = 30):
        """End a session"""
        self.db['sessions'].update_one(
            {"session_id": session_id},
            {
                "$set": {
                    "end_time": datetime.utcnow(),
                    "status": "completed",
                    "total_frames": total_frames,
                    "fps": fps
                }
            }
        )
    
    def get_session(self, session_id: str):
        """Get session by ID"""
        return self.db['sessions'].find_one({"session_id": session_id})
    
    def get_all_sessions(self):
        """Get all sessions"""
        return list(self.db['sessions'].find({}).sort("created_at", -1))
    
    # ==================== ANALYTICS ====================
    def get_statistics_summary(self, days: int = 7):
        """Get summary statistics for the last N days"""
        start_date = datetime.utcnow() - timedelta(days=days)
        
        summary = {
            "period_days": days,
            "trajectories": self.db['trajectories'].count_documents(
                {"created_at": {"$gte": start_date}}
            ),
            "count_records": self.db['count_statistics'].count_documents(
                {"created_at": {"$gte": start_date}}
            ),
            "age_gender_records": self.db['age_gender_analytics'].count_documents(
                {"created_at": {"$gte": start_date}}
            ),
            "enter_exit_records": self.db['enter_exit_statistics'].count_documents(
                {"created_at": {"$gte": start_date}}
            ),
            "total_sessions": self.db['sessions'].count_documents(
                {"created_at": {"$gte": start_date}}
            )
        }
        return summary
    
    def get_total_counts(self):
        """Get total people counted (all sessions)"""
        pipeline = [
            {
                "$group": {
                    "_id": None,
                    "total_left": {"$sum": "$left_count"},
                    "total_right": {"$sum": "$right_count"},
                    "total": {"$sum": "$total_count"}
                }
            }
        ]
        result = list(self.db['count_statistics'].aggregate(pipeline))
        return result[0] if result else {"total": 0}
    
    def get_demographic_summary(self):
        """Get demographic summary from all sessions"""
        pipeline = [
            {
                "$group": {
                    "_id": None,
                    "total_detections": {"$sum": "$total_detections"},
                    "avg_male_count": {"$avg": "$male_count"},
                    "avg_female_count": {"$avg": "$female_count"},
                    "avg_age": {"$avg": "$average_age"}
                }
            }
        ]
        result = list(self.db['age_gender_analytics'].aggregate(pipeline))
        return result[0] if result else {}
    
    def get_traffic_summary(self):
        """Get traffic summary (entries/exits)"""
        pipeline = [
            {
                "$group": {
                    "_id": None,
                    "total_entries": {"$sum": "$entries"},
                    "total_exits": {"$sum": "$exits"},
                    "avg_net": {"$avg": "$net_count"}
                }
            }
        ]
        result = list(self.db['enter_exit_statistics'].aggregate(pipeline))
        return result[0] if result else {}
    
    def close(self):
        """Close database connection"""
        self.client.close()


def print_summary():
    """Print database summary"""
    db = DatabaseQueries()
    
    print("\n" + "="*50)
    print("DATABASE SUMMARY")
    print("="*50)
    
    # Collections info
    collections = db.db.list_collection_names()
    print(f"\n📊 Collections ({len(collections)}):")
    for col in collections:
        count = db.db[col].count_documents({})
        print(f"  • {col}: {count} documents")
    
    # Users
    print(f"\n👥 Users: {db.db['users'].count_documents({})}")
    for user in db.get_all_users():
        print(f"  • {user['username']} ({user['role']})")
    
    # Statistics
    print(f"\n📈 Statistics (last 7 days):")
    stats = db.get_statistics_summary(7)
    for key, value in stats.items():
        print(f"  • {key}: {value}")
    
    # Traffic
    traffic = db.get_traffic_summary()
    if traffic:
        print(f"\n🚪 Traffic Summary:")
        print(f"  • Total entries: {traffic.get('total_entries', 0)}")
        print(f"  • Total exits: {traffic.get('total_exits', 0)}")
    
    # Demographics
    demo = db.get_demographic_summary()
    if demo:
        print(f"\n👤 Demographics:")
        print(f"  • Average age: {demo.get('avg_age', 0):.1f}")
        print(f"  • Average male: {demo.get('avg_male_count', 0):.1f}")
        print(f"  • Average female: {demo.get('avg_female_count', 0):.1f}")
    
    print("\n" + "="*50 + "\n")
    
    db.close()


if __name__ == "__main__":
    print_summary()
