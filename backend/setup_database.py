"""
MongoDB Database Schema and Initialization Script
Compatible with Vision Processing System
"""

from pymongo import MongoClient
from datetime import datetime, timedelta
import os
import sys

# MongoDB Configuration
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB = os.environ.get("MONGO_DB", "vision_db")

class DatabaseSetup:
    def __init__(self):
        self.client = MongoClient(MONGO_URI)
        self.db = self.client[MONGO_DB]
        # Option: désactiver insertion de données exemple via variable env
        self.insert_samples = os.environ.get("DB_INSERT_SAMPLES", "1") == "1"
    
    def setup_collections(self):
        """Create all collections with proper indexes"""
        
        print("🔧 Initialisation de la base de données MongoDB...")
        
        # 1. Users Collection
        self._create_users_collection()
        
        # 2. Trajectories Collection
        self._create_trajectories_collection()
        
        # 3. Count Statistics Collection
        self._create_count_collection()
        
        # 4. Age & Gender Analytics Collection
        self._create_age_gender_collection()
        
        # 5. Enter/Exit Statistics Collection
        self._create_enter_exit_collection()
        
        # 6. Sessions Collection
        self._create_sessions_collection()

        # 7. (Re)Apply JSON Schema Validation (idempotent)
        self._apply_schema_validation()
        
        print("✅ Base de données initialisée avec succès!")
    
    def _create_users_collection(self):
        """Create users collection with authentication data"""
        collection = self.db['users']
        
        # Create index
        collection.create_index("username", unique=True)
        collection.create_index("email", unique=True)
        collection.create_index("created_at")
        
        # Check if collection is empty and add default users
        if collection.count_documents({}) == 0:
            users = [
                {
                    "username": "admin",
                    "email": "admin@example.com",
                    "role": "admin",
                    "created_at": datetime.utcnow(),
                    "last_login": None,
                    "is_active": True
                },
                {
                    "username": "user",
                    "email": "user@example.com",
                    "role": "user",
                    "created_at": datetime.utcnow(),
                    "last_login": None,
                    "is_active": True
                },
                {
                    "username": "guest",
                    "email": "guest@example.com",
                    "role": "guest",
                    "created_at": datetime.utcnow(),
                    "last_login": None,
                    "is_active": True
                }
            ]
            collection.insert_many(users)
            print("✅ Collection 'users' créée avec utilisateurs par défaut")
        else:
            print("✅ Collection 'users' existe déjà")
    
    def _create_trajectories_collection(self):
        """Create trajectories collection for person tracking"""
        collection = self.db['trajectories']
        
        # Create indexes
        collection.create_index([("session_id", 1), ("track_id", 1)], name="session_track")
        collection.create_index([("session_id", 1), ("created_at", -1)], name="session_created_at")
        collection.create_index("track_id", name="track_id")
        collection.create_index("created_at", name="created_at")
        
        print("✅ Collection 'trajectories' créée/vérifiée")
    
    def _create_count_collection(self):
        """Create count statistics collection"""
        collection = self.db['count_statistics']
        
        # Create indexes
        collection.create_index([("session_id", 1), ("timestamp", -1)], name="session_timestamp")
        collection.create_index([("session_id", 1), ("created_at", -1)], name="session_created_at")
        collection.create_index("timestamp", name="timestamp")
        
        print("✅ Collection 'count_statistics' créée/vérifiée")
    
    def _create_age_gender_collection(self):
        """Create age & gender analytics collection"""
        collection = self.db['age_gender_analytics']
        
        # Create indexes
        collection.create_index([("session_id", 1), ("timestamp", -1)], name="session_timestamp")
        collection.create_index([("session_id", 1), ("created_at", -1)], name="session_created_at")
        collection.create_index("timestamp", name="timestamp")
        
        print("✅ Collection 'age_gender_analytics' créée/vérifiée")
    
    def _create_enter_exit_collection(self):
        """Create enter/exit statistics collection"""
        collection = self.db['enter_exit_statistics']
        
        # Create indexes
        collection.create_index([("session_id", 1), ("timestamp", -1)], name="session_timestamp")
        collection.create_index([("session_id", 1), ("created_at", -1)], name="session_created_at")
        collection.create_index("timestamp", name="timestamp")
        
        print("✅ Collection 'enter_exit_statistics' créée/vérifiée")
    
    def _create_sessions_collection(self):
        """Create sessions collection for tracking analysis sessions"""
        collection = self.db['sessions']
        
        # Create indexes
        collection.create_index("session_id", unique=True)
        collection.create_index("start_time")
        collection.create_index("end_time")
        collection.create_index([("created_at", -1)])
        # TTL index option (auto purge) configurable via env (hours)
        ttl_hours = int(os.environ.get("SESSION_TTL_HOURS", "0") or 0)
        if ttl_hours > 0:
            # Use a field 'purge_at' computed from start_time + ttl
            collection.update_many({"purge_at": {"$exists": False}}, [
                {"$set": {"purge_at": {"$add": ["$start_time", {"$multiply": [ttl_hours, 3600*1000]}]}}}
            ])
            try:
                collection.create_index("purge_at", expireAfterSeconds=0, name="purge_ttl")
            except Exception:
                pass
        
        print("✅ Collection 'sessions' créée/vérifiée")
    
    def insert_sample_data(self):
        """Insert sample data for testing"""
        
        print("\n📊 Insertion de données d'exemple...")
        
        # Sample Trajectory Data
        trajectory_data = [
            {
                "track_id": "track_001",
                "person_id": 1,
                "points": [
                    {"x": 100, "y": 150, "time": 0},
                    {"x": 105, "y": 155, "time": 1},
                    {"x": 110, "y": 160, "time": 2},
                ],
                "first_seen": datetime.utcnow() - timedelta(hours=2),
                "last_seen": datetime.utcnow() - timedelta(hours=1, minutes=50),
                "duration": 600,
                "trajectory_length": 150.5,
                "average_speed": 15.2,
                "session_id": "session_001",
                "created_at": datetime.utcnow()
            },
            {
                "track_id": "track_002",
                "person_id": 2,
                "points": [
                    {"x": 200, "y": 250, "time": 5},
                    {"x": 210, "y": 260, "time": 6},
                ],
                "first_seen": datetime.utcnow() - timedelta(hours=1),
                "last_seen": datetime.utcnow() - timedelta(minutes=30),
                "duration": 1800,
                "trajectory_length": 200.0,
                "average_speed": 10.5,
                "session_id": "session_001",
                "created_at": datetime.utcnow()
            }
        ]
        
        # Sample Count Statistics
        count_data = [
            {
                "timestamp": datetime.utcnow() - timedelta(hours=2),
                "left_count": 15,
                "right_count": 22,
                "total_count": 37,
                "average_confidence": 0.87,
                "session_id": "session_001",
                "created_at": datetime.utcnow()
            },
            {
                "timestamp": datetime.utcnow() - timedelta(hours=1),
                "left_count": 18,
                "right_count": 25,
                "total_count": 43,
                "average_confidence": 0.89,
                "session_id": "session_001",
                "created_at": datetime.utcnow()
            }
        ]
        
        # Sample Age & Gender Analytics
        age_gender_data = [
            {
                "timestamp": datetime.utcnow() - timedelta(hours=2),
                "total_detections": 37,
                "male_count": 20,
                "female_count": 17,
                "average_age": 32.5,
                "age_distribution": {
                    "0-10": 2,
                    "11-20": 5,
                    "21-30": 12,
                    "31-40": 10,
                    "41-50": 5,
                    "51-60": 3
                },
                "session_id": "session_001",
                "created_at": datetime.utcnow()
            }
        ]
        
        # Sample Enter/Exit Statistics
        enter_exit_data = [
            {
                "timestamp": datetime.utcnow() - timedelta(hours=2),
                "entries": 25,
                "exits": 12,
                "net_count": 13,
                "session_id": "session_001",
                "created_at": datetime.utcnow()
            }
        ]
        
        # Sample Session
        session_data = [
            {
                "session_id": "session_001",
                "start_time": datetime.utcnow() - timedelta(hours=2),
                "end_time": datetime.utcnow(),
                "duration_minutes": 120,
                "service_type": "trajectory",
                "rtsp_url": "video.mp4",
                "total_frames": 7200,
                "fps": 30,
                "resolution": "800x600",
                "status": "completed",
                "created_at": datetime.utcnow()
            }
        ]
        
        if not self.insert_samples:
            print("ℹ️ Insertion de données d'exemple désactivée (DB_INSERT_SAMPLES=0)")
            return
        # Insert sample data (idempotent)
        try:
            def batch(col, data, label):
                if self.db[col].count_documents({}) == 0:
                    self.db[col].insert_many(data)
                    print(f"✅ Données d'exemple pour '{col}' insérées")
                else:
                    print(f"ℹ️ Données existantes pour '{col}', saut")
            batch('trajectories', trajectory_data, 'trajectories')
            batch('count_statistics', count_data, 'count_statistics')
            batch('age_gender_analytics', age_gender_data, 'age_gender_analytics')
            batch('enter_exit_statistics', enter_exit_data, 'enter_exit_statistics')
            batch('sessions', session_data, 'sessions')
        except Exception as e:
            print(f"⚠️  Erreur lors de l'insertion des données: {e}")

    def _apply_schema_validation(self):
        """Apply JSON schema validation to collections (Mongo >= 3.6)"""
        try:
            # Define simple validators (can be expanded)
            validators = {
                "users": {
                    "$jsonSchema": {
                        "bsonType": "object",
                        "required": ["username", "role", "created_at"],
                        "properties": {
                            "username": {"bsonType": "string", "minLength": 2},
                            "email": {"bsonType": "string"},
                            "role": {"bsonType": "string"},
                            "is_active": {"bsonType": "bool"},
                            "created_at": {"bsonType": "date"}
                        }
                    }
                },
                "sessions": {
                    "$jsonSchema": {
                        "bsonType": "object",
                        "required": ["session_id", "service_type", "start_time"],
                        "properties": {
                            "session_id": {"bsonType": "string"},
                            "service_type": {"bsonType": "string"},
                            "start_time": {"bsonType": "date"},
                            "status": {"bsonType": "string"}
                        }
                    }
                },
                "trajectories": {
                    "$jsonSchema": {
                        "bsonType": "object",
                        "required": ["track_id", "person_id", "session_id", "created_at"],
                        "properties": {
                            "track_id": {"bsonType": "string"},
                            "person_id": {"bsonType": ["int", "long"]},
                            "session_id": {"bsonType": "string"},
                            "points": {
                                "bsonType": "array",
                                "items": {
                                    "bsonType": "object",
                                    "required": ["x", "y"],
                                    "properties": {
                                        "x": {"bsonType": ["int", "long", "double"]},
                                        "y": {"bsonType": ["int", "long", "double"]},
                                        "time": {"bsonType": ["int", "long", "double"], "description": "seconds or ms"}
                                    }
                                }
                            },
                            "first_seen": {"bsonType": ["date", "null"]},
                            "last_seen": {"bsonType": ["date", "null"]},
                            "duration": {"bsonType": ["int", "long", "double"]},
                            "trajectory_length": {"bsonType": ["int", "long", "double"]},
                            "average_speed": {"bsonType": ["int", "long", "double"]},
                            "created_at": {"bsonType": "date"}
                        }
                    }
                },
                "count_statistics": {
                    "$jsonSchema": {
                        "bsonType": "object",
                        "required": ["timestamp", "session_id", "total_count", "created_at"],
                        "properties": {
                            "timestamp": {"bsonType": "date"},
                            "session_id": {"bsonType": "string"},
                            "left_count": {"bsonType": ["int", "long"], "minimum": 0},
                            "right_count": {"bsonType": ["int", "long"], "minimum": 0},
                            "total_count": {"bsonType": ["int", "long"], "minimum": 0},
                            "average_confidence": {"bsonType": ["double", "int", "long"]},
                            "created_at": {"bsonType": "date"}
                        }
                    }
                },
                "age_gender_analytics": {
                    "$jsonSchema": {
                        "bsonType": "object",
                        "required": ["timestamp", "session_id", "total_detections", "created_at"],
                        "properties": {
                            "timestamp": {"bsonType": "date"},
                            "session_id": {"bsonType": "string"},
                            "total_detections": {"bsonType": ["int", "long"], "minimum": 0},
                            "male_count": {"bsonType": ["int", "long"], "minimum": 0},
                            "female_count": {"bsonType": ["int", "long"], "minimum": 0},
                            "average_age": {"bsonType": ["double", "int", "long"], "minimum": 0},
                            "age_distribution": {"bsonType": ["object", "null"]},
                            "created_at": {"bsonType": "date"}
                        }
                    }
                },
                "enter_exit_statistics": {
                    "$jsonSchema": {
                        "bsonType": "object",
                        "required": ["timestamp", "session_id", "entries", "exits", "created_at"],
                        "properties": {
                            "timestamp": {"bsonType": "date"},
                            "session_id": {"bsonType": "string"},
                            "entries": {"bsonType": ["int", "long"], "minimum": 0},
                            "exits": {"bsonType": ["int", "long"], "minimum": 0},
                            "net_count": {"bsonType": ["int", "long", "double"]},
                            "created_at": {"bsonType": "date"}
                        }
                    }
                }
            }
            for name, validator in validators.items():
                try:
                    self.db.command({"collMod": name, "validator": validator, "validationLevel": "moderate"})
                    print(f"🔒 Validation JSON appliquée: {name}")
                except Exception as e:
                    # If collection not existing at collMod time, skip silently
                    print(f"ℹ️ Impossible d'appliquer collMod sur '{name}': {e}")
        except Exception as e:
            print(f"⚠️  Erreur validation schéma: {e}")

    def rebuild_indexes(self, drop_extra: bool = False):
        """Ensure required indexes exist; optionally drop extra ones.
        This is safe to run multiple times.
        """
        expected = {
            "trajectories": [
                ("session_track", [("session_id", 1), ("track_id", 1)], {"unique": False}),
                ("session_created_at", [("session_id", 1), ("created_at", -1)], {}),
                ("track_id", [("track_id", 1)], {}),
                ("created_at", [("created_at", 1)], {}),
            ],
            "count_statistics": [
                ("session_timestamp", [("session_id", 1), ("timestamp", -1)], {}),
                ("session_created_at", [("session_id", 1), ("created_at", -1)], {}),
                ("timestamp", [("timestamp", 1)], {}),
            ],
            "age_gender_analytics": [
                ("session_timestamp", [("session_id", 1), ("timestamp", -1)], {}),
                ("session_created_at", [("session_id", 1), ("created_at", -1)], {}),
                ("timestamp", [("timestamp", 1)], {}),
            ],
            "enter_exit_statistics": [
                ("session_timestamp", [("session_id", 1), ("timestamp", -1)], {}),
                ("session_created_at", [("session_id", 1), ("created_at", -1)], {}),
                ("timestamp", [("timestamp", 1)], {}),
            ],
            "users": [
                ("username_1", [("username", 1)], {"unique": True}),
                ("email_1", [("email", 1)], {"unique": True}),
                ("created_at_1", [("created_at", 1)], {}),
            ],
            "sessions": [
                ("session_id_1", [("session_id", 1)], {"unique": True}),
                ("start_time_1", [("start_time", 1)], {}),
                ("end_time_1", [("end_time", 1)], {}),
                ("created_at_-1", [("created_at", -1)], {}),
            ]
        }
        for col, idx_list in expected.items():
            c = self.db[col]
            existing = c.index_information()
            existing_names = set(existing.keys())
            for name, keys, opts in idx_list:
                if name not in existing_names:
                    try:
                        c.create_index(keys, name=name, **opts)
                        print(f"✅ Index ajouté: {col}.{name}")
                    except Exception as e:
                        print(f"⚠️  Échec création index {col}.{name}: {e}")
            if drop_extra:
                desired = {name for name, _, _ in idx_list} | {"_id_"}
                for name in existing_names - desired:
                    try:
                        c.drop_index(name)
                        print(f"🧹 Index supprimé: {col}.{name}")
                    except Exception:
                        pass
    
    def close(self):
        """Close database connection"""
        self.client.close()

if __name__ == "__main__":
    try:
        setup = DatabaseSetup()
        args = sys.argv[1:]
        if args and args[0] == "migrate-indexes":
            drop = "--drop-extra" in args
            setup.rebuild_indexes(drop_extra=drop)
            print("\n✅ Migration d'indexes terminée!")
        elif args and args[0] == "apply-schemas":
            setup._apply_schema_validation()
            print("\n✅ Schémas JSON appliqués!")
        else:
            setup.setup_collections()
            setup.insert_sample_data()
            print("\n✅ Configuration de la base de données terminée!")
        setup.close()
    except Exception as e:
        print(f"❌ Erreur: {e}")
