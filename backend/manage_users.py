"""
Script de gestion des utilisateurs - Vision IA Platform
Permet de créer, lister, modifier et supprimer des utilisateurs dans MongoDB
"""

import os
import sys
from pymongo import MongoClient
from werkzeug.security import generate_password_hash
from datetime import datetime

# Configuration MongoDB
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB = os.environ.get("MONGO_DB", "vision_db")

client = MongoClient(MONGO_URI)
db = client[MONGO_DB]
users = db.get_collection("users")

def list_users():
    """Afficher tous les utilisateurs"""
    print("\n" + "="*60)
    print("UTILISATEURS EXISTANTS")
    print("="*60)
    
    all_users = list(users.find({}, {"passwordHash": 0}))
    
    if not all_users:
        print("Aucun utilisateur trouvé.")
        return
    
    for user in all_users:
        print(f"\nID: {user.get('_id', 'N/A')}")
        print(f"Username: {user.get('username', 'N/A')}")
        print(f"Email: {user.get('email', 'N/A')}")
        print(f"Rôle: {user.get('role', 'N/A')}")
        print(f"Créé le: {user.get('createdAt', 'N/A')}")
        print("-" * 60)

def create_user(username, password, email, role):
    """Créer un nouvel utilisateur"""
    # Vérifier si l'utilisateur existe déjà
    if users.find_one({"username": username}):
        print(f"❌ Erreur: L'utilisateur '{username}' existe déjà.")
        return False
    
    # Valider le rôle
    valid_roles = ["user", "admin"]
    if role not in valid_roles:
        print(f"❌ Erreur: Rôle invalide. Choix: {', '.join(valid_roles)}")
        return False
    
    # Créer l'utilisateur
    user_doc = {
        "username": username,
        "email": email,
        "passwordHash": generate_password_hash(password),
        "role": role,
        "createdAt": datetime.utcnow()
    }
    
    result = users.insert_one(user_doc)
    print(f"✅ Utilisateur '{username}' créé avec succès (ID: {result.inserted_id})")
    return True

def delete_user(username):
    """Supprimer un utilisateur"""
    result = users.delete_one({"username": username})
    
    if result.deleted_count > 0:
        print(f"✅ Utilisateur '{username}' supprimé avec succès.")
        return True
    else:
        print(f"❌ Utilisateur '{username}' non trouvé.")
        return False

def update_password(username, new_password):
    """Modifier le mot de passe d'un utilisateur"""
    result = users.update_one(
        {"username": username},
        {"$set": {"passwordHash": generate_password_hash(new_password)}}
    )
    
    if result.modified_count > 0:
        print(f"✅ Mot de passe de '{username}' mis à jour.")
        return True
    else:
        print(f"❌ Utilisateur '{username}' non trouvé.")
        return False

def update_role(username, new_role):
    """Modifier le rôle d'un utilisateur"""
    valid_roles = ["user", "admin"]
    if new_role not in valid_roles:
        print(f"❌ Rôle invalide. Choix: {', '.join(valid_roles)}")
        return False
    
    result = users.update_one(
        {"username": username},
        {"$set": {"role": new_role}}
    )
    
    if result.modified_count > 0:
        print(f"✅ Rôle de '{username}' mis à jour vers '{new_role}'.")
        return True
    else:
        print(f"❌ Utilisateur '{username}' non trouvé.")
        return False

def reset_default_users():
    """Réinitialiser les utilisateurs par défaut"""
    print("\n⚠️  Suppression de tous les utilisateurs...")
    users.delete_many({})
    
    print("📝 Création du compte admin par défaut...")
    create_user("admin", "admin123", "admin@visionai.com", "admin")
    print("\n✅ Compte admin réinitialisé.")

def interactive_menu():
    """Menu interactif"""
    while True:
        print("\n" + "="*60)
        print("GESTION DES UTILISATEURS - Vision IA Platform")
        print("="*60)
        print("1. Lister tous les utilisateurs")
        print("2. Créer un utilisateur")
        print("3. Supprimer un utilisateur")
        print("4. Modifier le mot de passe")
        print("5. Modifier le rôle")
        print("6. Réinitialiser les utilisateurs par défaut")
        print("0. Quitter")
        print("="*60)
        
        choice = input("\nChoix: ").strip()
        
        if choice == "1":
            list_users()
        
        elif choice == "2":
            print("\n--- Créer un utilisateur ---")
            username = input("Username: ").strip()
            password = input("Password: ").strip()
            email = input("Email: ").strip()
            print("\nRôles disponibles:")
            print("  1. user (Utilisateur)")
            print("  2. admin (Administrateur)")
            role_choice = input("Rôle (1-2): ").strip()
            
            role_map = {
                "1": "user",
                "2": "admin"
            }
            
            role = role_map.get(role_choice)
            if role:
                create_user(username, password, email, role)
            else:
                print("❌ Choix invalide.")
        
        elif choice == "3":
            print("\n--- Supprimer un utilisateur ---")
            username = input("Username: ").strip()
            confirm = input(f"Confirmer la suppression de '{username}' ? (oui/non): ").strip().lower()
            if confirm == "oui":
                delete_user(username)
        
        elif choice == "4":
            print("\n--- Modifier le mot de passe ---")
            username = input("Username: ").strip()
            new_password = input("Nouveau mot de passe: ").strip()
            update_password(username, new_password)
        
        elif choice == "5":
            print("\n--- Modifier le rôle ---")
            username = input("Username: ").strip()
            print("\nRôles disponibles:")
            print("  1. user (Utilisateur)")
            print("  2. admin (Administrateur)")
            role_choice = input("Nouveau rôle (1-2): ").strip()
            
            role_map = {
                "1": "user",
                "2": "admin"
            }
            
            new_role = role_map.get(role_choice)
            if new_role:
                update_role(username, new_role)
            else:
                print("❌ Choix invalide.")
        
        elif choice == "6":
            confirm = input("⚠️  Supprimer TOUS les utilisateurs et réinitialiser ? (oui/non): ").strip().lower()
            if confirm == "oui":
                reset_default_users()
        
        elif choice == "0":
            print("\nAu revoir!")
            break
        
        else:
            print("❌ Choix invalide.")

if __name__ == "__main__":
    # Mode CLI ou interactif
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "list":
            list_users()
        
        elif command == "create" and len(sys.argv) == 6:
            username, password, email, role = sys.argv[2:6]
            create_user(username, password, email, role)
        
        elif command == "delete" and len(sys.argv) == 3:
            delete_user(sys.argv[2])
        
        elif command == "reset":
            reset_default_users()
        
        else:
            print("Usage:")
            print("  python manage_users.py                     # Mode interactif")
            print("  python manage_users.py list                # Lister les utilisateurs")
            print("  python manage_users.py create <user> <pass> <email> <role>")
            print("  python manage_users.py delete <username>")
            print("  python manage_users.py reset               # Réinitialiser par défaut")
    else:
        interactive_menu()
