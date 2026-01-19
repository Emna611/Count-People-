"""Authentication and role management for the Flask application.

Rôles simplifiés :

- ``user`` : Utilisateur standard qui peut consulter les vidéos et les statistiques.
  Permissions : visualiser les streams, consulter les dashboards.
  
- ``admin`` : Administrateur qui gère la plateforme complète.
  Permissions : toutes celles de l'utilisateur + gestion des scripts IA,
  modification/ajout/suppression de services, accès au dashboard admin.
"""

import os
import jwt
from datetime import datetime, timedelta
from functools import wraps
from flask import request, jsonify
from pymongo import MongoClient
from werkzeug.security import generate_password_hash, check_password_hash

# Secret key for JWT encoding/decoding
SECRET_KEY = os.environ.get("SECRET_KEY", "your-secret-key-change-in-production")
ALGORITHM = "HS256"
TOKEN_EXPIRATION_HOURS = int(os.environ.get("TOKEN_EXPIRATION_HOURS", 24))

# ---------------------------------------------
# Database setup (users collection)
# ---------------------------------------------
_mongo_uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/")
_mongo_db = os.environ.get("MONGO_DB", "vision_db")
_client = MongoClient(_mongo_uri)
_db = _client[_mongo_db]
_users = _db.get_collection("users")

# Ensure default users exist (idempotent)
def _ensure_default_users():
    """Crée le compte admin par défaut si aucun admin n'existe.
    Les utilisateurs normaux peuvent s'inscrire via /register.
    """

    existing_admin = _users.find_one({"role": "admin"})
    if existing_admin:
        return

    _users.insert_one({
        "username": "admin",
        "email": "admin@visionai.com",
        "passwordHash": generate_password_hash("admin123"),
        "role": "admin",
        "created_at": datetime.utcnow()
    })


_ensure_default_users()


def create_access_token(username: str, role: str = "user"):
    """Create a JWT access token"""
    payload = {
        "username": username,
        "role": role,
        "iat": datetime.utcnow(),
        "exp": datetime.utcnow() + timedelta(hours=TOKEN_EXPIRATION_HOURS)
    }
    token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
    return token


def verify_token(token: str):
    """Verify and decode JWT token"""
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except jwt.ExpiredSignatureError:
        return None  # Token expired
    except jwt.InvalidTokenError:
        return None  # Invalid token


def token_required(f):
    """Decorator to protect routes with JWT authentication"""
    @wraps(f)
    def decorated(*args, **kwargs):
        token = None
        
        # Check for token in Authorization header
        if "Authorization" in request.headers:
            try:
                token = request.headers["Authorization"].split(" ")[1]
            except IndexError:
                return jsonify({"message": "Invalid token format"}), 401
        
        if not token:
            return jsonify({"message": "Missing token"}), 401
        
        # Verify token
        payload = verify_token(token)
        if not payload:
            return jsonify({"message": "Invalid or expired token"}), 401
        
        # Store user info in request context
        request.user = payload
        return f(*args, **kwargs)
    
    return decorated


def admin_required(f):
    """Decorator to protect routes requiring admin role"""
    @wraps(f)
    def decorated(*args, **kwargs):
        token = None
        
        if "Authorization" in request.headers:
            try:
                token = request.headers["Authorization"].split(" ")[1]
            except IndexError:
                return jsonify({"message": "Invalid token format"}), 401
        
        if not token:
            return jsonify({"message": "Missing token"}), 401
        
        payload = verify_token(token)
        if not payload:
            return jsonify({"message": "Invalid or expired token"}), 401
        
        if payload.get("role") != "admin":
            return jsonify({"message": "Admin access required"}), 403
        
        request.user = payload
        return f(*args, **kwargs)
    
    return decorated


def authenticate_user(username: str, password: str):
    """Authenticate user against MongoDB users collection"""
    user = _users.find_one({"username": username})
    if not user:
        return None
    if not check_password_hash(user.get("passwordHash", ""), password):
        return None
    return {
        "username": user["username"],
        "role": user.get("role", "user"),
        "email": user.get("email"),
        "id": str(user.get("_id"))
    }

def register_user(username: str, password: str, email: str = None, role: str = "user"):
    """Register a new user. Returns dict or None if user exists."""
    if _users.find_one({"username": username}):
        return None
    doc = {
        "username": username,
        "email": email or f"{username}@example.com",
        "passwordHash": generate_password_hash(password),
        "role": role,
        "created_at": datetime.utcnow()
    }
    _users.insert_one(doc)
    return {
        "username": doc["username"],
        "role": doc["role"],
        "email": doc["email"]
    }

__all__ = [
    "create_access_token",
    "verify_token",
    "token_required",
    "admin_required",
    "authenticate_user",
    "register_user"
]
