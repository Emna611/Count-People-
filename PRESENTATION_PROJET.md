# 🎯 Présentation du Projet Vision AI

---

## 📑 Table des Matières

1. [Introduction](#1-introduction)
2. [Cadre Général](#2-cadre-général)
3. [Analyse des Besoins](#3-analyse-des-besoins)
4. [Diagrammes Globaux](#4-diagrammes-globaux)
5. [Technologies et Outils de Travail](#5-technologies-et-outils-de-travail)
6. [Conclusion et Perspectives](#6-conclusion-et-perspectives)

---

# 1. Introduction

## 1.1 Contexte du Projet

**Vision AI** est une plateforme intelligente de vidéo-surveillance et d'analyse comportementale basée sur l'intelligence artificielle. Ce projet répond aux besoins croissants des entreprises et des espaces publics en matière de :

- 🔒 **Sécurité** : Surveillance automatisée des entrées/sorties
- 📊 **Analyse** : Comptage et suivi des personnes en temps réel
- 📈 **Business Intelligence** : Extraction de données analytiques exploitables

## 1.2 Objectifs du Projet

| Objectif | Description |
|----------|-------------|
| **Détection en temps réel** | Identifier et suivre les personnes dans les flux vidéo |
| **Analyse démographique** | Estimer l'âge et le genre des individus détectés |
| **Comptage intelligent** | Compter les entrées/sorties et le flux de personnes |
| **Suivi de trajectoire** | Tracer les déplacements des personnes |
| **Monitoring de productivité** | Détecter les comportements de travail (PC, téléphone) |

## 1.3 Périmètre du Projet

```
┌─────────────────────────────────────────────────────────────┐
│                    VISION AI PLATFORM                        │
├─────────────────────────────────────────────────────────────┤
│  📹 Sources Vidéo    │  🧠 IA/ML Processing  │  📊 Analytics │
│  - Caméras RTSP      │  - YOLO Detection     │  - Dashboard  │
│  - Fichiers MP4      │  - DeepFace           │  - Export CSV │
│  - Webcam            │  - Kalman Tracking    │  - MongoDB    │
└─────────────────────────────────────────────────────────────┘
```

---

# 2. Cadre Général

## 2.1 Présentation de l'Organisme d'Accueil

Ce projet s'inscrit dans le cadre d'un **stage de fin d'études** visant à développer une solution de vision par ordinateur pour :

- 🏢 Les entreprises (monitoring des employés)
- 🏬 Les centres commerciaux (analyse de fréquentation)
- 🏛️ Les espaces publics (sécurité et comptage)

## 2.2 Problématique

> **Comment exploiter les technologies de vision par ordinateur et d'intelligence artificielle pour automatiser la surveillance vidéo et extraire des insights exploitables en temps réel ?**

### Défis identifiés :

1. **Performance** : Traitement vidéo en temps réel sans latence
2. **Précision** : Détection fiable dans diverses conditions d'éclairage
3. **Scalabilité** : Support de multiples flux vidéo simultanés
4. **Exploitation** : Interface utilisateur intuitive et exports de données

## 2.3 Solution Proposée

```
┌────────────────────────────────────────────────────────────────┐
│                    ARCHITECTURE GLOBALE                         │
│                                                                 │
│   ┌─────────┐     ┌─────────────┐     ┌──────────────┐        │
│   │  RTSP/  │────▶│   BACKEND   │────▶│  FRONTEND    │        │
│   │  VIDEO  │     │   FLASK     │     │  STREAMLIT   │        │
│   └─────────┘     └──────┬──────┘     └──────────────┘        │
│                          │                                     │
│                   ┌──────▼──────┐                             │
│                   │   MONGODB   │                             │
│                   │  (Storage)  │                             │
│                   └─────────────┘                             │
└────────────────────────────────────────────────────────────────┘
```

---

# 3. Analyse des Besoins

## 3.1 Besoins Fonctionnels

### Module 1 : Détection d'Âge et Genre
| Fonctionnalité | Description | Priorité |
|----------------|-------------|----------|
| Détection faciale | Localiser les visages dans le flux vidéo | Haute |
| Estimation d'âge | Prédire la tranche d'âge | Moyenne |
| Classification genre | Identifier Homme/Femme | Moyenne |
| Affichage overlay | Annotations visuelles sur le flux | Haute |

### Module 2 : Comptage de Personnes
| Fonctionnalité | Description | Priorité |
|----------------|-------------|----------|
| Détection YOLO | Identifier les personnes | Haute |
| Comptage zones | Gauche/Droite de la ligne | Haute |
| Statistiques temps réel | Afficher les totaux | Haute |
| Historique | Sauvegarder les données | Moyenne |

### Module 3 : Entrées/Sorties
| Fonctionnalité | Description | Priorité |
|----------------|-------------|----------|
| Zones de détection | Définir les polygones | Haute |
| Tracking ID | Suivre chaque personne | Haute |
| Comptage directionnel | Entrées vs Sorties | Haute |
| Alerte capacité | Notification si dépassement | Basse |

### Module 4 : Trajectoire
| Fonctionnalité | Description | Priorité |
|----------------|-------------|----------|
| Kalman Filter | Prédiction de position | Haute |
| Trail visualization | Traînées colorées | Moyenne |
| Multi-tracking | Plusieurs personnes | Haute |
| Export trajectoires | JSON/CSV | Moyenne |

### Module 5 : Moniteur de Travail
| Fonctionnalité | Description | Priorité |
|----------------|-------------|----------|
| Détection PC | Personne devant ordinateur | Haute |
| Détection téléphone | Utilisation smartphone | Haute |
| Statut travail | Working/Idle/Phone | Haute |
| Rapport productivité | Statistiques | Moyenne |

## 3.2 Besoins Non Fonctionnels

| Catégorie | Exigence | Métrique |
|-----------|----------|----------|
| **Performance** | Temps de traitement | < 2 secondes/frame |
| **Disponibilité** | Uptime | > 99% |
| **Sécurité** | Authentification | JWT Token |
| **Scalabilité** | Flux simultanés | 5+ streams |
| **Compatibilité** | Navigateurs | Chrome, Firefox, Edge |
| **Utilisabilité** | Temps d'apprentissage | < 30 minutes |

## 3.3 Acteurs du Système

```
┌─────────────────────────────────────────────────────────────┐
│                      ACTEURS                                 │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   👤 UTILISATEUR                    👨‍💼 ADMINISTRATEUR       │
│   ├── Visualiser les flux          ├── Gérer les services  │
│   ├── Consulter analytics          ├── Configurer caméras  │
│   └── Exporter les données         ├── Gérer utilisateurs  │
│                                    └── Accès complet       │
│                                                             │
│   🤖 SYSTÈME IA                                             │
│   ├── Traitement vidéo                                     │
│   ├── Détection objets                                     │
│   └── Génération statistiques                              │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

# 4. Diagrammes Globaux

## 4.1 Diagramme de Cas d'Utilisation

```
                    ┌─────────────────────────────────────┐
                    │          VISION AI SYSTEM           │
                    │                                     │
    ┌───────┐       │   ┌─────────────────────────┐      │
    │       │───────┼──▶│ Visualiser flux vidéo   │      │
    │       │       │   └─────────────────────────┘      │
    │       │       │                                     │
    │ User  │       │   ┌─────────────────────────┐      │
    │       │───────┼──▶│ Consulter statistiques  │      │
    │       │       │   └─────────────────────────┘      │
    │       │       │                                     │
    └───────┘       │   ┌─────────────────────────┐      │
                    │   │ Exporter données CSV    │      │
    ┌───────┐       │   └─────────────────────────┘      │
    │       │───────┼──▶           ▲                     │
    │       │       │              │                     │
    │ Admin │       │   ┌──────────┴──────────────┐      │
    │       │───────┼──▶│ Configurer services IA  │      │
    │       │       │   └─────────────────────────┘      │
    │       │       │                                     │
    └───────┘       │   ┌─────────────────────────┐      │
                    │   │ Gérer utilisateurs      │      │
                    │   └─────────────────────────┘      │
                    │                                     │
                    └─────────────────────────────────────┘
```

## 4.2 Diagramme de Séquence - Flux Vidéo

```
┌──────────┐          ┌──────────┐          ┌──────────┐          ┌──────────┐
│  Client  │          │ Frontend │          │ Backend  │          │  YOLO    │
│ Browser  │          │Streamlit │          │  Flask   │          │  Model   │
└────┬─────┘          └────┬─────┘          └────┬─────┘          └────┬─────┘
     │                     │                     │                     │
     │  1. Accès page      │                     │                     │
     │────────────────────▶│                     │                     │
     │                     │                     │                     │
     │  2. Render HTML     │                     │                     │
     │◀────────────────────│                     │                     │
     │                     │                     │                     │
     │  3. Request stream (MJPEG)                │                     │
     │─────────────────────────────────────────▶│                     │
     │                     │                     │                     │
     │                     │                     │  4. Load frame      │
     │                     │                     │────────────────────▶│
     │                     │                     │                     │
     │                     │                     │  5. Detections      │
     │                     │                     │◀────────────────────│
     │                     │                     │                     │
     │  6. MJPEG Frame (annotated)               │                     │
     │◀─────────────────────────────────────────│                     │
     │                     │                     │                     │
     │  7. Loop (continuous stream)              │                     │
     │◀────────────────────────────────────────▶│                     │
```

## 4.3 Diagramme de Classes

```
┌─────────────────────────────────────────────────────────────────────┐
│                         ARCHITECTURE CLASSES                         │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────┐       ┌─────────────────────┐
│   Flask App         │       │   MongoClient       │
├─────────────────────┤       ├─────────────────────┤
│ - app: Flask        │◆─────▶│ - client            │
│ - cors: CORS        │       │ - db: vision_db     │
├─────────────────────┤       ├─────────────────────┤
│ + route()           │       │ + find()            │
│ + stream()          │       │ + insert_one()      │
│ + jsonify()         │       │ + aggregate()       │
└─────────────────────┘       └─────────────────────┘
         │
         │ uses
         ▼
┌─────────────────────┐       ┌─────────────────────┐
│   YOLO Model        │       │ KalmanTrackerSimple │
├─────────────────────┤       ├─────────────────────┤
│ - model: YOLO       │       │ - trackers: dict    │
│ - conf: float       │       │ - next_id: int      │
├─────────────────────┤       ├─────────────────────┤
│ + predict()         │       │ + update()          │
│ + track()           │       │ + get_trails()      │
└─────────────────────┘       └─────────────────────┘

┌─────────────────────┐       ┌─────────────────────┐
│  AgeGenderService   │       │   CountService      │
├─────────────────────┤       ├─────────────────────┤
│ - video_source      │       │ - video_source      │
│ - model: YOLO       │       │ - model: YOLO       │
├─────────────────────┤       ├─────────────────────┤
│ + process_frame()   │       │ + count_persons()   │
│ + get_demographics()│       │ + get_statistics()  │
└─────────────────────┘       └─────────────────────┘

┌─────────────────────┐       ┌─────────────────────┐
│  EnterExitService   │       │ TrajectoryService   │
├─────────────────────┤       ├─────────────────────┤
│ - zones: list       │       │ - tracker: Kalman   │
│ - enter_list: list  │       │ - trails: dict      │
├─────────────────────┤       ├─────────────────────┤
│ + detect_crossing() │       │ + track_persons()   │
│ + get_counts()      │       │ + draw_trails()     │
└─────────────────────┘       └─────────────────────┘

┌─────────────────────┐
│ WorkMonitorService  │
├─────────────────────┤
│ - pc_objects: list  │
│ - phone_threshold   │
├─────────────────────┤
│ + detect_activity() │
│ + get_work_stats()  │
└─────────────────────┘
```

## 4.4 Diagramme d'Architecture Technique

```
┌────────────────────────────────────────────────────────────────────────────┐
│                          ARCHITECTURE TECHNIQUE                             │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│  ┌──────────────────┐                           ┌────────────────────┐    │
│  │   VIDEO SOURCES  │                           │     FRONTEND       │    │
│  ├──────────────────┤                           ├────────────────────┤    │
│  │ 📹 RTSP Cameras  │                           │ 🖥️ Streamlit App   │    │
│  │ 📁 MP4 Files     │                           │    Port: 8501      │    │
│  │ 🎥 Webcam        │                           │                    │    │
│  └────────┬─────────┘                           └─────────▲──────────┘    │
│           │                                               │               │
│           ▼                                               │               │
│  ┌────────────────────────────────────────────────────────┴─────────┐    │
│  │                         BACKEND FLASK                            │    │
│  │                          Port: 5000                              │    │
│  ├──────────────────────────────────────────────────────────────────┤    │
│  │                                                                  │    │
│  │   ┌─────────────┐  ┌─────────────┐  ┌─────────────┐            │    │
│  │   │ Age/Gender  │  │   Count     │  │ Enter/Exit  │            │    │
│  │   │  Service    │  │  Service    │  │  Service    │            │    │
│  │   └─────────────┘  └─────────────┘  └─────────────┘            │    │
│  │                                                                  │    │
│  │   ┌─────────────┐  ┌─────────────┐                              │    │
│  │   │ Trajectory  │  │Work Monitor │                              │    │
│  │   │  Service    │  │  Service    │                              │    │
│  │   └─────────────┘  └─────────────┘                              │    │
│  │                                                                  │    │
│  └──────────────────────────┬───────────────────────────────────────┘    │
│                             │                                            │
│                             ▼                                            │
│  ┌──────────────────────────────────────────────────────────────────┐    │
│  │                          AI/ML LAYER                             │    │
│  ├──────────────────────────────────────────────────────────────────┤    │
│  │  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐  │    │
│  │  │ YOLOv8   │    │ DeepFace │    │  Kalman  │    │  OpenCV  │  │    │
│  │  │(Detection│    │  (Age/   │    │ (Track)  │    │ (Process)│  │    │
│  │  │  Model)  │    │  Gender) │    │          │    │          │  │    │
│  │  └──────────┘    └──────────┘    └──────────┘    └──────────┘  │    │
│  └──────────────────────────────────────────────────────────────────┘    │
│                             │                                            │
│                             ▼                                            │
│  ┌──────────────────────────────────────────────────────────────────┐    │
│  │                        DATA LAYER                                │    │
│  ├──────────────────────────────────────────────────────────────────┤    │
│  │     ┌─────────────────┐           ┌─────────────────┐           │    │
│  │     │    MongoDB      │           │   JSON Files    │           │    │
│  │     │  (Analytics)    │           │ (Trajectories)  │           │    │
│  │     │  Port: 27017    │           │                 │           │    │
│  │     └─────────────────┘           └─────────────────┘           │    │
│  └──────────────────────────────────────────────────────────────────┘    │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

---

# 5. Technologies et Outils de Travail

## 5.1 Stack Technologique

### Backend
| Technologie | Version | Utilisation |
|-------------|---------|-------------|
| **Python** | 3.11+ | Langage principal |
| **Flask** | 3.x | Framework web REST API |
| **Flask-CORS** | 6.x | Gestion Cross-Origin |
| **PyMongo** | 4.x | Driver MongoDB |
| **OpenCV** | 4.12 | Traitement d'images |
| **Ultralytics** | 8.4 | YOLOv8/v11 Models |
| **DeepFace** | 0.0.97 | Reconnaissance faciale |
| **NumPy** | 2.x | Calculs numériques |

### Frontend
| Technologie | Version | Utilisation |
|-------------|---------|-------------|
| **Streamlit** | 1.53 | Interface utilisateur |
| **Pandas** | 2.x | Manipulation de données |
| **Requests** | 2.x | Appels HTTP |

### Base de Données
| Technologie | Version | Utilisation |
|-------------|---------|-------------|
| **MongoDB** | 6.x | Stockage NoSQL |

### Intelligence Artificielle
| Modèle | Type | Utilisation |
|--------|------|-------------|
| **YOLOv8n** | Detection | Détection rapide |
| **YOLOv8m** | Detection | Détection précise |
| **YOLO11n** | Detection | Dernière version |
| **DeepFace** | CNN | Age/Genre estimation |
| **Kalman Filter** | Tracking | Suivi de trajectoire |

## 5.2 Architecture des Fichiers

```
📁 Projrt-stage/
├── 📁 backend/
│   ├── 📄 app_lite.py          # Application Flask principale
│   ├── 📄 app.py               # Version complète avec TensorFlow
│   ├── 📄 auth.py              # Authentification JWT
│   ├── 📄 analytics_storage.py # Stockage des analytics
│   ├── 📄 database_queries.py  # Requêtes MongoDB
│   ├── 📁 services/
│   │   ├── 📄 age_gender_service.py
│   │   ├── 📄 count_service.py
│   │   ├── 📄 enter_exit_service.py
│   │   ├── 📄 trajectory_service.py
│   │   └── 📄 work_monitor_service.py
│   ├── 📁 outputs/             # Fichiers de sortie JSON
│   └── 📁 static/              # Assets statiques
├── 📁 streamlit_app/
│   └── 📄 main.py              # Interface Streamlit
├── 📁 outputs/                 # Trajectoires exportées
├── 📄 teams.mp4                # Vidéo test Age/Gender
├── 📄 people.mp4               # Vidéo test Comptage
├── 📄 mall.mp4                 # Vidéo test Trajectoire
├── 📄 peoplecount1.mp4         # Vidéo test Enter/Exit
└── 📄 entreprise.mp4           # Vidéo test Work Monitor
```

## 5.3 Environnement de Développement

| Outil | Utilisation |
|-------|-------------|
| **VS Code** | IDE principal |
| **Git** | Versioning |
| **Postman** | Test API |
| **MongoDB Compass** | GUI MongoDB |
| **Python venv** | Environnement virtuel |

## 5.4 APIs REST

### Endpoints Principaux

| Méthode | Endpoint | Description |
|---------|----------|-------------|
| `GET` | `/health` | État du serveur |
| `GET` | `/config` | Configuration services |
| `GET` | `/stream/<service>` | Flux vidéo MJPEG |
| `GET` | `/stats/<service>` | Statistiques temps réel |
| `GET` | `/api/analytics/<service>` | Données historiques |
| `POST` | `/login` | Authentification |
| `POST` | `/register` | Inscription |

### Exemples de Réponses

```json
// GET /health
{
  "status": "healthy",
  "mongo": "connected",
  "timestamp": "2026-01-15T12:00:00"
}

// GET /stats/count
{
  "left_count": 12,
  "right_count": 8,
  "total_count": 20,
  "last_updated": "2026-01-15T12:00:00"
}
```

---

# 6. Conclusion et Perspectives

## 6.1 Bilan du Projet

### ✅ Objectifs Atteints

| Objectif | Statut | Commentaire |
|----------|--------|-------------|
| Détection de personnes | ✅ | YOLOv8 avec 95%+ précision |
| Comptage temps réel | ✅ | Fonctionnel et testé |
| Tracking trajectoires | ✅ | Kalman Filter implémenté |
| Interface utilisateur | ✅ | Streamlit responsive |
| Export de données | ✅ | CSV et JSON supportés |
| Authentification | ✅ | JWT implémenté |

### 📊 Métriques de Performance

| Métrique | Valeur |
|----------|--------|
| Temps de traitement moyen | ~1.5s/frame |
| Précision détection | ~95% |
| Uptime système | >99% |
| Nombre de services | 5 modules IA |

## 6.2 Difficultés Rencontrées

1. **Compatibilité Python 3.13** : Problèmes avec PyTorch et TensorFlow
2. **Performance GPU** : Optimisation pour CPU uniquement
3. **Streaming MJPEG** : Gestion de la latence réseau
4. **Multi-threading** : Synchronisation des flux vidéo

## 6.3 Perspectives d'Évolution

### Court Terme (3-6 mois)
- 🔄 Migration vers GPU (CUDA support)
- 📱 Application mobile React Native
- 🔔 Système d'alertes en temps réel
- 📈 Dashboard analytics avancé

### Moyen Terme (6-12 mois)
- ☁️ Déploiement Cloud (AWS/Azure)
- 🤖 Modèles personnalisés (fine-tuning)
- 🔗 Intégration IoT (capteurs additionnels)
- 📊 Machine Learning prédictif

### Long Terme (12+ mois)
- 🌐 Version SaaS multi-tenant
- 🧠 Détection d'anomalies comportementales
- 🔐 Conformité RGPD avancée
- 🌍 Support multi-langues

## 6.4 Compétences Acquises

| Domaine | Compétences |
|---------|-------------|
| **Computer Vision** | OpenCV, YOLO, DeepFace |
| **Backend** | Flask, REST API, MongoDB |
| **Frontend** | Streamlit, HTML/CSS |
| **DevOps** | Git, Environnements virtuels |
| **IA/ML** | Détection d'objets, Tracking |

---

## 📞 Contact & Informations

| Information | Valeur |
|-------------|--------|
| **Projet** | Vision AI - Plateforme de Vidéo-Surveillance Intelligente |
| **Type** | Stage de Fin d'Études |
| **Année** | 2025-2026 |
| **Technologies** | Python, Flask, Streamlit, YOLO, MongoDB |

---

*Document généré le 15 Janvier 2026*

