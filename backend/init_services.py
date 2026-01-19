"""
Initialize default AI services in MongoDB
"""
from pymongo import MongoClient
from datetime import datetime
import uuid

# Connect to MongoDB
client = MongoClient('mongodb://localhost:27017/')
db = client['vision_db']

def init_services():
    """Initialize default AI services"""
    # Check if services already exist
    if db.ai_services.count_documents({}) > 0:
        print("⚠️  Services already exist in database")
        response = input("Do you want to reset all services? (yes/no): ")
        if response.lower() != 'yes':
            print("❌ Cancelled")
            return
        # Delete all existing services
        db.ai_services.delete_many({})
        print("🗑️  All services deleted")
    
    default_services = [
        {
            "id": str(uuid.uuid4()),
            "name": "Comptage de personnes",
            "type": "count",
            "description": "Détection et comptage des personnes dans le flux vidéo en temps réel",
            "enabled": True,
            "endpoint": "/stream/count",
            "config": {
                "model": "yolov8n",
                "confidence": 0.5
            },
            "createdAt": datetime.utcnow(),
            "updatedAt": datetime.utcnow()
        },
        {
            "id": str(uuid.uuid4()),
            "name": "Suivi de trajectoires",
            "type": "trajectory",
            "description": "Analyse des trajectoires et parcours des personnes",
            "enabled": True,
            "endpoint": "/stream/trajectory",
            "config": {
                "model": "yolov8n",
                "track_history": 50
            },
            "createdAt": datetime.utcnow(),
            "updatedAt": datetime.utcnow()
        },
        {
            "id": str(uuid.uuid4()),
            "name": "Détection Entrée/Sortie",
            "type": "enter_exit",
            "description": "Détection des personnes entrant ou sortant des zones définies",
            "enabled": True,
            "endpoint": "/stream/enter_exit",
            "config": {
                "model": "yolov8n",
                "zones": []
            },
            "createdAt": datetime.utcnow(),
            "updatedAt": datetime.utcnow()
        },
        {
            "id": str(uuid.uuid4()),
            "name": "Surveillance du travail",
            "type": "work_monitor",
            "description": "Détection des personnes travaillant sur PC ou utilisant un téléphone",
            "enabled": True,
            "endpoint": "/stream/work_monitor",
            "config": {
                "model": "yolov8n",
                "detect_phone": True,
                "detect_laptop": True
            },
            "createdAt": datetime.utcnow(),
            "updatedAt": datetime.utcnow()
        },
        {
            "id": str(uuid.uuid4()),
            "name": "Détection Âge/Genre",
            "type": "age_gender",
            "description": "Analyse de l'âge et du genre des personnes détectées",
            "enabled": True,
            "endpoint": "/stream/age_gender",
            "config": {
                "model": "deepface",
                "backends": ["opencv", "ssd"]
            },
            "createdAt": datetime.utcnow(),
            "updatedAt": datetime.utcnow()
        }
    ]
    
    # Insert services
    result = db.ai_services.insert_many(default_services)
    print(f"\n✅ {len(result.inserted_ids)} services created successfully:")
    
    for service in default_services:
        print(f"  - {service['name']} ({service['type']})")
    
    print("\n📊 Database statistics:")
    print(f"  Total services: {db.ai_services.count_documents({})}")
    print(f"  Enabled services: {db.ai_services.count_documents({'enabled': True})}")
    print(f"  Disabled services: {db.ai_services.count_documents({'enabled': False})}")

if __name__ == "__main__":
    print("=" * 60)
    print("🚀 AI Services Initialization")
    print("=" * 60)
    print()
    
    try:
        init_services()
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
    
    print("\n" + "=" * 60)
