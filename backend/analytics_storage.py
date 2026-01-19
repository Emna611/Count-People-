"""
Analytics Storage Module - MongoDB + CSV Export
Enregistre les analyses de vision en temps réel dans MongoDB
et permet l'export en fichiers CSV
"""

import os
import csv
from datetime import datetime, timedelta
from pymongo import MongoClient
import pandas as pd

# Configuration
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB = os.environ.get("MONGO_DB", "vision_db")
CSV_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "analytics")

# Créer le dossier de sortie CSV s'il n'existe pas
os.makedirs(CSV_OUTPUT_DIR, exist_ok=True)

# Connexion MongoDB
client = MongoClient(MONGO_URI)
db = client[MONGO_DB]

# Collections pour chaque type d'analyse
COLLECTIONS = {
    "count": "analytics_count",
    "enter_exit": "analytics_enter_exit", 
    "age_gender": "analytics_age_gender",
    "trajectory": "analytics_trajectory",
    "work_monitor": "analytics_work_monitor"
}


class AnalyticsStorage:
    """Gestionnaire de stockage des analyses"""
    
    def __init__(self):
        self.db = db
        self._ensure_indexes()
    
    def _ensure_indexes(self):
        """Créer les index pour des requêtes rapides"""
        for collection_name in COLLECTIONS.values():
            self.db[collection_name].create_index("timestamp")
            self.db[collection_name].create_index("session_id")
    
    # ==========================================
    # ENREGISTREMENT DES ANALYSES
    # ==========================================
    
    def save_count_analysis(self, session_id: str, data: dict):
        """Enregistrer une analyse de comptage"""
        doc = {
            "timestamp": datetime.utcnow(),
            "session_id": session_id,
            "current_count": data.get("current_count", 0),
            "left_count": data.get("left_count", 0),
            "right_count": data.get("right_count", 0),
            "total_count": data.get("total_count", 0),
            "frame_number": data.get("frame_number", 0)
        }
        self.db[COLLECTIONS["count"]].insert_one(doc)
        return doc
    
    def save_enter_exit_analysis(self, session_id: str, data: dict):
        """Enregistrer une analyse entrées/sorties"""
        doc = {
            "timestamp": datetime.utcnow(),
            "session_id": session_id,
            "entries": data.get("entries", 0),
            "exits": data.get("exits", 0),
            "net_count": data.get("net_count", 0),
            "current_inside": data.get("current_inside", 0),
            "frame_number": data.get("frame_number", 0)
        }
        self.db[COLLECTIONS["enter_exit"]].insert_one(doc)
        return doc
    
    def save_age_gender_analysis(self, session_id: str, data: dict):
        """Enregistrer une analyse âge/genre"""
        doc = {
            "timestamp": datetime.utcnow(),
            "session_id": session_id,
            "detections": data.get("detections", []),  # Liste de {age, gender, confidence}
            "male_count": data.get("male_count", 0),
            "female_count": data.get("female_count", 0),
            "avg_age": data.get("avg_age", 0),
            "frame_number": data.get("frame_number", 0)
        }
        self.db[COLLECTIONS["age_gender"]].insert_one(doc)
        return doc
    
    def save_trajectory_analysis(self, session_id: str, data: dict):
        """Enregistrer une analyse de trajectoire"""
        doc = {
            "timestamp": datetime.utcnow(),
            "session_id": session_id,
            "active_tracks": data.get("active_tracks", 0),
            "total_tracks": data.get("total_tracks", 0),
            "trajectories": data.get("trajectories", []),  # Liste de {track_id, points}
            "avg_speed": data.get("avg_speed", 0),
            "frame_number": data.get("frame_number", 0)
        }
        self.db[COLLECTIONS["trajectory"]].insert_one(doc)
        return doc
    
    def save_work_monitor_analysis(self, session_id: str, data: dict):
        """Enregistrer une analyse moniteur de travail"""
        doc = {
            "timestamp": datetime.utcnow(),
            "session_id": session_id,
            "total_persons": data.get("total_persons", 0),
            "working_on_pc": data.get("working_on_pc", 0),
            "on_phone": data.get("on_phone", 0),
            "idle": data.get("idle", 0),
            "detections": data.get("detections", []),  # Détails par personne
            "frame_number": data.get("frame_number", 0)
        }
        self.db[COLLECTIONS["work_monitor"]].insert_one(doc)
        return doc
    
    # ==========================================
    # RÉCUPÉRATION DES ANALYSES
    # ==========================================
    
    def get_analytics(self, service_type: str, start_date: datetime = None, 
                      end_date: datetime = None, session_id: str = None, limit: int = 1000):
        """Récupérer les analyses d'un service"""
        if service_type not in COLLECTIONS:
            return []
        
        query = {}
        if start_date:
            query["timestamp"] = {"$gte": start_date}
        if end_date:
            if "timestamp" in query:
                query["timestamp"]["$lte"] = end_date
            else:
                query["timestamp"] = {"$lte": end_date}
        if session_id:
            query["session_id"] = session_id
        
        cursor = self.db[COLLECTIONS[service_type]].find(query).sort("timestamp", -1).limit(limit)
        return list(cursor)
    
    def get_summary(self, service_type: str, hours: int = 24):
        """Obtenir un résumé des analyses des dernières heures"""
        start_date = datetime.utcnow() - timedelta(hours=hours)
        data = self.get_analytics(service_type, start_date=start_date, limit=10000)
        
        if not data:
            return {"message": "Aucune donnée disponible"}
        
        if service_type == "count":
            return {
                "total_records": len(data),
                "max_count": max(d.get("current_count", 0) for d in data),
                "avg_count": sum(d.get("current_count", 0) for d in data) / len(data),
                "total_left": sum(d.get("left_count", 0) for d in data),
                "total_right": sum(d.get("right_count", 0) for d in data)
            }
        elif service_type == "enter_exit":
            return {
                "total_records": len(data),
                "total_entries": max(d.get("entries", 0) for d in data),
                "total_exits": max(d.get("exits", 0) for d in data),
                "peak_inside": max(d.get("current_inside", 0) for d in data)
            }
        elif service_type == "age_gender":
            total_male = sum(d.get("male_count", 0) for d in data)
            total_female = sum(d.get("female_count", 0) for d in data)
            ages = [d.get("avg_age", 0) for d in data if d.get("avg_age", 0) > 0]
            return {
                "total_records": len(data),
                "total_male": total_male,
                "total_female": total_female,
                "avg_age": sum(ages) / len(ages) if ages else 0
            }
        elif service_type == "work_monitor":
            return {
                "total_records": len(data),
                "avg_working": sum(d.get("working_on_pc", 0) for d in data) / len(data),
                "avg_on_phone": sum(d.get("on_phone", 0) for d in data) / len(data),
                "avg_idle": sum(d.get("idle", 0) for d in data) / len(data)
            }
        
        return {"total_records": len(data)}
    
    # ==========================================
    # EXPORT CSV
    # ==========================================
    
    def export_to_csv(self, service_type: str, start_date: datetime = None, 
                      end_date: datetime = None, filename: str = None):
        """Exporter les analyses vers un fichier CSV"""
        if service_type not in COLLECTIONS:
            return None
        
        data = self.get_analytics(service_type, start_date, end_date, limit=100000)
        
        if not data:
            return None
        
        # Générer le nom du fichier
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{service_type}_{timestamp}.csv"
        
        filepath = os.path.join(CSV_OUTPUT_DIR, filename)
        
        # Convertir en DataFrame et sauvegarder
        df = pd.DataFrame(data)
        
        # Supprimer la colonne _id de MongoDB
        if '_id' in df.columns:
            df = df.drop('_id', axis=1)
        
        # Convertir les listes en strings pour CSV
        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = df[col].apply(lambda x: str(x) if isinstance(x, (list, dict)) else x)
        
        df.to_csv(filepath, index=False, encoding='utf-8')
        
        return filepath
    
    def export_all_to_csv(self, hours: int = 24):
        """Exporter toutes les analyses des dernières heures"""
        start_date = datetime.utcnow() - timedelta(hours=hours)
        exports = {}
        
        for service_type in COLLECTIONS.keys():
            filepath = self.export_to_csv(service_type, start_date=start_date)
            if filepath:
                exports[service_type] = filepath
        
        return exports
    
    # ==========================================
    # NETTOYAGE
    # ==========================================
    
    def cleanup_old_data(self, days: int = 30):
        """Supprimer les données plus anciennes que X jours"""
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        
        deleted = {}
        for service_type, collection_name in COLLECTIONS.items():
            result = self.db[collection_name].delete_many({"timestamp": {"$lt": cutoff_date}})
            deleted[service_type] = result.deleted_count
        
        return deleted


# Instance globale
analytics_storage = AnalyticsStorage()


# ==========================================
# FONCTIONS UTILITAIRES
# ==========================================

def save_analysis(service_type: str, session_id: str, data: dict):
    """Fonction helper pour sauvegarder une analyse"""
    if service_type == "count":
        return analytics_storage.save_count_analysis(session_id, data)
    elif service_type == "enter_exit":
        return analytics_storage.save_enter_exit_analysis(session_id, data)
    elif service_type == "age_gender":
        return analytics_storage.save_age_gender_analysis(session_id, data)
    elif service_type == "trajectory":
        return analytics_storage.save_trajectory_analysis(session_id, data)
    elif service_type == "work_monitor":
        return analytics_storage.save_work_monitor_analysis(session_id, data)
    return None


def get_csv_files():
    """Lister tous les fichiers CSV exportés"""
    if not os.path.exists(CSV_OUTPUT_DIR):
        return []
    
    files = []
    for f in os.listdir(CSV_OUTPUT_DIR):
        if f.endswith('.csv'):
            filepath = os.path.join(CSV_OUTPUT_DIR, f)
            files.append({
                "filename": f,
                "path": filepath,
                "size": os.path.getsize(filepath),
                "modified": datetime.fromtimestamp(os.path.getmtime(filepath))
            })
    
    return sorted(files, key=lambda x: x["modified"], reverse=True)
