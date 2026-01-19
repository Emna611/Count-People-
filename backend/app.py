import os, cv2, time
import numpy as np
from datetime import datetime
from flask import Flask, Response, jsonify, stream_with_context, request
from flask_cors import CORS
from pymongo import MongoClient

# Import our custom services
from services.age_gender_service import AgeGenderService
from services.count_service import CountService
from services.trajectory_service import TrajectoryService
from services.enter_exit_service import EnterExitService
from services.work_monitor_service import WorkMonitorService

# Authentication removed: all endpoints are now public

# ------------------------------------------------
# Flask setup
# ------------------------------------------------
app = Flask(__name__)
CORS(app)  # Enable CORS for frontend integration

# ------------------------------------------------
# MongoDB connection
# ------------------------------------------------
client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017/"))
db = client[os.environ.get("MONGO_DB", "vision_db")]

# ------------------------------------------------
# RTSP sources (or webcam if not set)
# ------------------------------------------------
rtsp_sources = {
    "age_gender": os.environ.get("AGE_GENDER_RTSP", r'd:\Desktop\Projrt-stage\teams.mp4'),
    "count": os.environ.get("COUNT_RTSP", r'd:\Desktop\Projrt-stage\people.mp4'),
    "enter_exit": os.environ.get("ENTER_EXIT_RTSP", r'd:\Desktop\Projrt-stage\peoplecount1.mp4'),
    "trajectory": os.environ.get("TRAJECTORY_RTSP", r'd:\Desktop\Projrt-stage\mall.mp4'),
    "work_monitor": os.environ.get("WORK_MONITOR_RTSP",r'd:\Desktop\Projrt-stage\entreprise.mp4')
}
# ------------------------------------------------
# Initialize services (lazy loading)
# ------------------------------------------------
services = {}

def get_service(service_name):
    """Get or create service instance"""
    if service_name not in services:
        try:
            if service_name == "age_gender":
                print(f"🔧 Initialisation du service {service_name}...")
                services[service_name] = AgeGenderService(rtsp_sources["age_gender"])
                print(f"✅ Service {service_name} initialisé avec succès")
            elif service_name == "count":
                print(f"🔧 Initialisation du service {service_name}...")
                services[service_name] = CountService(rtsp_sources["count"])
                print(f"✅ Service {service_name} initialisé avec succès")
            elif service_name == "enter_exit":
                print(f"🔧 Initialisation du service {service_name}...")
                services[service_name] = EnterExitService(rtsp_sources["enter_exit"])
                print(f"✅ Service {service_name} initialisé avec succès")
            elif service_name == "trajectory":
                print(f"🔧 Initialisation du service {service_name}...")
                services[service_name] = TrajectoryService(rtsp_sources["trajectory"])
                print(f"✅ Service {service_name} initialisé avec succès")
            elif service_name == "work_monitor":
                print(f"🔧 Initialisation du service {service_name}...")
                services[service_name] = WorkMonitorService(rtsp_sources["work_monitor"])
                print(f"✅ Service {service_name} initialisé avec succès")
            else:
                print(f"❌ Service inconnu: {service_name}")
                return None
        except Exception as e:
            print(f"❌ Erreur lors de l'initialisation du service {service_name}: {e}")
            import traceback
            traceback.print_exc()
            return None
    return services.get(service_name)

# ------------------------------------------------
# Helper: generate stream per service
# ------------------------------------------------
def generate_stream(stream_type):
    service = get_service(stream_type)
    if not service:
        return
    
    try:
        for frame_bytes in service.generate_stream():
            yield frame_bytes
    except Exception as e:
        print(f"Error in stream generation for {stream_type}: {e}")
        # Yield an error frame
        error_frame = cv2.imencode('.jpg', np.zeros((480, 640, 3), dtype=np.uint8))[1].tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + error_frame + b"\r\n")

# ------------------------------------------------
# Authentication routes removed


# ------------------------------------------------
# Routes for each service (now protected)
# ------------------------------------------------
@app.route("/stream/<stream_type>")
def stream(stream_type):
    service = get_service(stream_type)
    print(f"📡 Request stream for: {stream_type} (Service: {type(service).__name__ if service else 'None'})")
    if not service:
        return jsonify({"error": "Invalid stream"}), 404
    
    def generate():
        try:
            for frame_bytes in generate_stream(stream_type):
                yield frame_bytes
        except Exception as e:
            print(f"Stream error for {stream_type}: {e}")
            # Return a simple error response
            error_response = f"Error: {str(e)}"
            yield f"--frame\r\nContent-Type: text/plain\r\n\r\n{error_response}\r\n"
    
    response = Response(
        stream_with_context(generate()),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    response.headers['Connection'] = 'keep-alive'
    response.headers['Connection'] = 'keep-alive'
    return response

# ------------------------------------------------
# Analytics & Export API
# ------------------------------------------------
import pandas as pd
from datetime import timedelta

EXPORT_DIR = os.path.join(os.getcwd(), "exports")
os.makedirs(EXPORT_DIR, exist_ok=True)

@app.route("/api/analytics/<service_type>/summary")
def get_analytics_summary(service_type):
    hours = request.args.get("hours", 24, type=int)
    start_time = datetime.now() - timedelta(hours=hours)
    
    collection = db[service_type]
    
    # Generic summary builder
    try:
        if service_type == "count":
            total = collection.count_documents({"timestamp": {"$gte": start_time}})
            # Aggregation for total people detected if stored
             # Assuming document structure {count: N, timestamp: ...}
            pipeline = [
                {"$match": {"timestamp": {"$gte": start_time}}},
                {"$group": {
                    "_id": None, 
                    "avg_count": {"$avg": "$count"}, 
                    "max_count": {"$max": "$count"},
                    "avg_left": {"$avg": "$count_left"},
                    "max_left": {"$max": "$count_left"},
                    "avg_right": {"$avg": "$count_right"},
                    "max_right": {"$max": "$count_right"}
                }}
            ]
            res = list(collection.aggregate(pipeline))
            stats = res[0] if res else {
                "avg_count": 0, "max_count": 0, 
                "avg_left": 0, "max_left": 0,
                "avg_right": 0, "max_right": 0
            }
            return jsonify({
                "records": total,
                "average_count": round(stats.get("avg_count", 0), 2),
                "max_count": stats.get("max_count", 0),
                "average_left": round(stats.get("avg_left", 0), 2),
                "max_left": stats.get("max_left", 0),
                "average_right": round(stats.get("avg_right", 0), 2),
                "max_right": stats.get("max_right", 0)
            })
            
        elif service_type == "enter_exit":
            pipeline = [
                {"$match": {"timestamp": {"$gte": start_time}}},
                {"$group": {
                    "_id": None, 
                    "total_enter": {"$max": "$enter"}, 
                    "total_exit": {"$max": "$exit"}
                }}
            ]
            res = list(collection.aggregate(pipeline))
            stats = res[0] if res else {"total_enter": 0, "total_exit": 0}
            return jsonify({
                "records": total,
                "enter_total": stats.get("total_enter", 0),
                "exit_total": stats.get("total_exit", 0)
            })
            
        elif service_type == "age_gender":
            pipeline = [
                {"$match": {"timestamp": {"$gte": start_time}}},
                {"$group": {
                    "_id": None, 
                    "avg_age": {"$avg": "$age"}, 
                    "male_total": {"$max": "$male"},
                    "female_total": {"$max": "$female"},
                    "unique_persons": {"$max": "$unique_count"}
                }}
            ]
            res = list(collection.aggregate(pipeline))
            stats = res[0] if res else {"avg_age": 0, "male_total": 0, "female_total": 0, "unique_persons": 0}
            return jsonify({
                "average_age": round(stats.get("avg_age", 0), 1),
                "male_total": stats.get("male_total", 0),
                "female_total": stats.get("female_total", 0),
                "unique_persons": stats.get("unique_persons", 0)
            })

        elif service_type == "work_monitor":
            pipeline = [
                {"$match": {"timestamp": {"$gte": start_time}}},
                {"$group": {
                    "_id": None, 
                    "avg_working": {"$avg": "$working"},
                    "avg_phone": {"$avg": "$on_phone"},
                    "avg_idle": {"$avg": "$idle"},
                    "max_total": {"$max": "$total"}
                }}
            ]
            res = list(collection.aggregate(pipeline))
            stats = res[0] if res else {"avg_working": 0, "avg_phone": 0, "avg_idle": 0, "max_total": 0}
            return jsonify({
                "average_working": round(stats.get("avg_working", 0), 1),
                "average_on_phone": round(stats.get("avg_phone", 0), 1),
                "average_idle": round(stats.get("avg_idle", 0), 1),
                "max_simultaneous": stats.get("max_total", 0)
            })

        elif service_type == "trajectory":
            pipeline = [
                {"$match": {"timestamp": {"$gte": start_time}}},
                {"$group": {
                    "_id": None, 
                    "avg_tracked": {"$avg": "$tracked_persons"},
                    "max_tracked": {"$max": "$tracked_persons"}
                }}
            ]
            res = list(collection.aggregate(pipeline))
            stats = res[0] if res else {"avg_tracked": 0, "max_tracked": 0}
            return jsonify({
                "average_tracked": round(stats.get("avg_tracked", 0), 1),
                "max_tracked": stats.get("max_tracked", 0)
            })

        # Default fallback
        count = collection.count_documents({"timestamp": {"$gte": start_time}})
        return jsonify({"message": f"Data for {service_type}", "count": count})

    except Exception as e:
        print(f"Error summary {service_type}: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/analytics/<service_type>")
def get_analytics_data(service_type):
    hours = request.args.get("hours", 24, type=int)
    limit = request.args.get("limit", 100, type=int)
    start_time = datetime.now() - timedelta(hours=hours)
    
    try:
        collection = db[service_type]
        cursor = collection.find({"timestamp": {"$gte": start_time}}).sort("timestamp", -1).limit(limit)
        
        data = []
        for doc in cursor:
            doc["_id"] = str(doc["_id"])
            data.append(doc)
            
        return jsonify({"data": data})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/analytics/<service_type>/export", methods=['POST'])
def export_analytics(service_type):
    hours = request.args.get("hours", 24, type=int)
    start_time = datetime.now() - timedelta(hours=hours)
    
    try:
        collection = db[service_type]
        cursor = collection.find({"timestamp": {"$gte": start_time}}).sort("timestamp", -1)
        
        data = list(cursor)
        
        if not data:
            return jsonify({"success": False, "message": "No data found"})
            
        # Clean mongo Ids
        for doc in data:
            if "_id" in doc:
                del doc["_id"]
        
        df = pd.DataFrame(data)
        filename = f"{service_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        filepath = os.path.join(EXPORT_DIR, filename)
        df.to_csv(filepath, index=False)
        
        return jsonify({"success": True, "filename": filename})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/analytics/export-all", methods=['POST'])
def export_all():
    hours = request.args.get("hours", 24, type=int)
    start_time = datetime.now() - timedelta(hours=hours)
    
    services_list = ["count", "enter_exit", "age_gender", "work_monitor"]
    exported_files = {}
    
    try:
        for service_type in services_list:
            collection = db[service_type]
            cursor = collection.find({"timestamp": {"$gte": start_time}}).sort("timestamp", -1)
            data = list(cursor)
            
            if data:
                for doc in data:
                    if "_id" in doc: del doc["_id"]
                
                df = pd.DataFrame(data)
                filename = f"{service_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                filepath = os.path.join(EXPORT_DIR, filename)
                df.to_csv(filepath, index=False)
                exported_files[service_type] = filename
        
        return jsonify({"success": True, "exports": exported_files})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/csv-files")
def list_csv_files():
    try:
        files = []
        if os.path.exists(EXPORT_DIR):
            for f in os.listdir(EXPORT_DIR):
                if f.endswith(".csv"):
                    path = os.path.join(EXPORT_DIR, f)
                    stats = os.stat(path)
                    files.append({
                        "filename": f,
                        "size": stats.st_size,
                        "created": stats.st_ctime
                    })
        # Sort by created desc
        files.sort(key=lambda x: x["created"], reverse=True)
        return jsonify(files)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/csv-files/<filename>")
def download_csv(filename):
    from flask import send_from_directory
    try:
        return send_from_directory(EXPORT_DIR, filename, as_attachment=True)
    except Exception as e:
        return jsonify({"error": str(e)}), 404

# ------------------------------------------------
# Existing Config Routes
# ------------------------------------------------

@app.route("/config")
def config():
    available_streams = ["age_gender", "count", "enter_exit", "trajectory", "work_monitor"]
    services_info = {}
    
    for stream_type in available_streams:
        service = get_service(stream_type)
        if service:
            services_info[stream_type] = service.get_stats()
        else:
            services_info[stream_type] = {"service": stream_type, "status": "not_initialized"}
    
    return jsonify({
        "streams": available_streams,
        "rtsp_sources": rtsp_sources,
        "services_info": services_info
    })

@app.route("/config/update_source", methods=['POST'])
def update_source():
    data = request.json
    service_name = data.get('service')
    new_source = data.get('source')
    
    if not service_name or not new_source:
        return jsonify({"error": "Missing service or source"}), 400
        
    if service_name not in rtsp_sources:
        return jsonify({"error": "Invalid service name"}), 400

    # Update source
    rtsp_sources[service_name] = new_source
    
    # Remove existing service instance to force re-initialization with new source
    if service_name in services:
        del services[service_name]
        print(f"♻️ Service {service_name} reset with new source: {new_source}")
        
    return jsonify({
        "message": f"Source updated for {service_name}",
        "new_source": new_source
    })

@app.route("/stats/<stream_type>")
def get_stats(stream_type):
    service = get_service(stream_type)
    if not service:
        return jsonify({"error": "Invalid stream"}), 404
    return jsonify(service.get_stats())

@app.route("/api/live_analytics")
def live_analytics():
    """Get real-time analytics from all services"""
    analytics = {
        "timestamp": time.time(),
        "services": {}
    }
    
    # Get stats from each service
    available_services = ["age_gender", "count", "enter_exit", "trajectory", "work_monitor"]
    
    for service_name in available_services:
        try:
            service = get_service(service_name)
            if service:
                stats = service.get_stats()
                analytics["services"][service_name] = stats
            else:
                analytics["services"][service_name] = {"status": "not_initialized"}
        except Exception as e:
            print(f"Error getting stats for {service_name}: {e}")
            analytics["services"][service_name] = {"status": "error", "message": str(e)}
    
    return jsonify(analytics)

# ----------------------------------------------
# Trajectory session control endpoints (protected)
# ----------------------------------------------
@app.route("/trajectory/session/start")
def trajectory_session_start():
    service = get_service("trajectory")
    if not service:
        return jsonify({"error": "trajectory service unavailable"}), 503
    result = service.start_session(10)
    return jsonify(result)

@app.route("/trajectory/session/status")
def trajectory_session_status():
    service = get_service("trajectory")
    if not service:
        return jsonify({"error": "trajectory service unavailable"}), 503
    return jsonify(service.get_session_status())

@app.route("/trajectory/session/result")
def trajectory_session_result():
    service = get_service("trajectory")
    if not service:
        return jsonify({"error": "trajectory service unavailable"}), 503
    return jsonify(service.get_session_result())

@app.route("/health")
def health():
    try:
        db.command("ping")
        return jsonify({"status": "ok", "mongo": True})
    except Exception:
        return jsonify({"status": "ok", "mongo": False})

@app.route("/")
def index():
    return jsonify({
        "message": "Vision Processing API",
        "version": "1.0.0",
        "available_streams": ["age_gender", "count", "enter_exit", "trajectory","work_monitor"],
        "endpoints": {
            "streams": "/stream/<stream_type>",
            "config": "/config",
            "stats": "/stats/<stream_type>",
            "health": "/health",
            "analytics_export": "/api/analytics/<service_type>/export"
        }
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
