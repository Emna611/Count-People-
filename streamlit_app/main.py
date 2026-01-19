import streamlit as st
import time
import requests
import pandas as pd
from datetime import datetime

st.set_page_config(
    page_title="Vision AI - Scripts",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Configuration
BACKEND_URL = "http://127.0.0.1:5000"

# Sidebar - Navigation
st.sidebar.title("🎥 Vision AI")
page = st.sidebar.radio(
    "Navigation:",
    ["📺 Flux Vidéo", "📊 Analytics & Export CSV"]
)

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Configuration des Sources")

# Mapping for backend keys
service_backend_map = {
    "Comptage de Personnes": "count",
    "Entrées/Sorties": "enter_exit",
    "Âge et Genre": "age_gender",
    "Trajectoire": "trajectory",
    "Moniteur de Travail": "work_monitor"
}

source_service = st.sidebar.selectbox(
    "Service à configurer:",
    list(service_backend_map.keys())
)

new_source = st.sidebar.text_input(
    "Lien Vidéo / RTSP / Index Webcam:",
    placeholder="ex: 0, rtsp://..., ou chemin/vers/video.mp4"
)

if st.sidebar.button("💾 Mettre à jour la source"):
    if new_source:
        try:
            # Convert to int if it's a webcam index
            if new_source.isdigit():
                final_source = int(new_source)
            else:
                final_source = new_source
                
            payload = {
                "service": service_backend_map[source_service],
                "source": final_source
            }
            response = requests.post(f"{BACKEND_URL}/config/update_source", json=payload)
            if response.status_code == 200:
                st.sidebar.success(f"✅ Source mise à jour pour {source_service}")
                time.sleep(1)
                st.rerun()
            else:
                st.sidebar.error(f"❌ Erreur: {response.status_code}")
        except Exception as e:
            st.sidebar.error(f"❌ Erreur de connexion: {e}")
    else:
        st.sidebar.warning("Veuillez entrer une source")

st.sidebar.markdown("---")

if page == "📺 Flux Vidéo":
    st.title("🎥 Vision AI - Affichage des Scripts")
    
    # Sidebar - Sélection du script
    st.sidebar.subheader("Scripts Disponibles")
    script_choice = st.sidebar.radio(
        "Choisir un script:",
        ["Tous les Scripts", "Comptage de Personnes", "Entrées/Sorties", "Âge et Genre", "Trajectoire", "Moniteur de Travail"]
    )
    
    # URLs des streams
    streams = {
        "Comptage de Personnes": f"{BACKEND_URL}/stream/count",
        "Entrées/Sorties": f"{BACKEND_URL}/stream/enter_exit",
        "Âge et Genre": f"{BACKEND_URL}/stream/age_gender",
        "Trajectoire": f"{BACKEND_URL}/stream/trajectory",
        "Moniteur de Travail": f"{BACKEND_URL}/stream/work_monitor",
    }
    
    # CSS pour les images
    st.markdown("""
    <style>
    .stream-img {
        width: 100%;
        border-radius: 10px;
        border: 2px solid #333;
    }
    </style>
    """, unsafe_allow_html=True)
    
    if script_choice == "Tous les Scripts":
        st.subheader("📺 Tous les Scripts en Direct")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 👥 Comptage de Personnes")
            st.markdown(f'<img src="{streams["Comptage de Personnes"]}?t={int(time.time())}" class="stream-img" />', unsafe_allow_html=True)
            
            st.markdown("### 🚶 Entrées/Sorties")
            st.markdown(f'<img src="{streams["Entrées/Sorties"]}?t={int(time.time())}" class="stream-img" />', unsafe_allow_html=True)
            
            st.markdown("### 📍 Trajectoire")
            st.markdown(f'<img src="{streams["Trajectoire"]}?t={int(time.time())}" class="stream-img" />', unsafe_allow_html=True)

        with col2:
            st.markdown("### 👤 Âge et Genre")
            st.markdown(f'<img src="{streams["Âge et Genre"]}?t={int(time.time())}" class="stream-img" />', unsafe_allow_html=True)
            
            st.markdown("### 💼 Moniteur de Travail")
            st.markdown(f'<img src="{streams["Moniteur de Travail"]}?t={int(time.time())}" class="stream-img" />', unsafe_allow_html=True)

    else:
        st.subheader(f"📺 {script_choice}")
        
        # Display stream
        st.markdown(f'<img src="{streams[script_choice]}?t={int(time.time())}" class="stream-img" />', unsafe_allow_html=True)
        
        # --- NEW: Live Analysis & Download Section ---
        st.markdown("---")
        service_key = service_backend_map[script_choice]
        
        col_stats, col_actions = st.columns([2, 1])
        
        with col_stats:
            st.subheader("📊 Analyse en Direct")
            if st.button("🔄 Rafraîchir les stats"):
                try:
                    stats_resp = requests.get(f"{BACKEND_URL}/stats/{service_key}", timeout=5)
                    if stats_resp.status_code == 200:
                        stats = stats_resp.json()
                        st.subheader("📊 Derniers Chiffres")
                        if service_key == "count":
                            col_l, col_r = st.columns(2)
                            with col_l:
                                st.metric("Gauche", stats.get("left_count", 0))
                            with col_r:
                                st.metric("Droite", stats.get("right_count", 0))
                        elif service_key == "enter_exit":
                            col_in, col_out = st.columns(2)
                            with col_in:
                                st.metric("Entrées", stats.get("enter_count", 0))
                            with col_out:
                                st.metric("Sorties", stats.get("exit_count", 0))
                        else:
                            st.json(stats)
                    else:
                        st.warning("Stats non disponibles")
                except:
                    st.error("Erreur de connexion au backend")
            else:
                st.info("Cliquez sur rafraîchir pour voir les dernières données d'analyse.")

        with col_actions:
            st.subheader("📥 Téléchargement")
            if st.button(f"📄 Exporter CSV ({script_choice})"):
                with st.spinner("Génération du CSV..."):
                    try:
                        export_resp = requests.post(f"{BACKEND_URL}/api/analytics/{service_key}/export?hours=24", timeout=30)
                        if export_resp.status_code == 200:
                            res = export_resp.json()
                            if res.get("success"):
                                filename = res.get("filename")
                                st.success(f"✅ CSV Généré: {filename}")
                                
                                # Download button for the generated file
                                try:
                                    file_resp = requests.get(f"{BACKEND_URL}/api/csv-files/{filename}")
                                    if file_resp.status_code == 200:
                                        st.download_button(
                                            label="⬇️ Télécharger le fichier CSV",
                                            data=file_resp.content,
                                            file_name=filename,
                                            mime="text/csv"
                                        )
                                except:
                                    st.error("Impossible de récupérer le fichier pour le téléchargement.")
                            else:
                                st.info("Aucune donnée à exporter pour les dernières 24h.")
                        else:
                            st.error(f"Erreur export: {export_resp.status_code}")
                    except Exception as e:
                        st.error(f"Erreur: {e}")
        # -----------------------------------------------

elif page == "📊 Analytics & Export CSV":
    st.title("📊 Analytics & Export CSV")
    
    # Mapping des services
    service_map = {
        "Comptage de Personnes": "count",
        "Entrées/Sorties": "enter_exit",
        "Âge et Genre": "age_gender",
        "Trajectoire": "trajectory",
        "Moniteur de Travail": "work_monitor"
    }
    
    tab1, tab2, tab3 = st.tabs(["📈 Résumé", "📋 Données", "💾 Export CSV"])
    
    with tab1:
        st.subheader("📈 Résumé des Analyses")
        
        hours = st.slider("Période (heures)", 1, 168, 24)
        
        col1, col2 = st.columns(2)
        
        for i, (name, service_type) in enumerate(service_map.items()):
            try:
                response = requests.get(f"{BACKEND_URL}/api/analytics/{service_type}/summary?hours={hours}", timeout=5)
                if response.status_code == 200:
                    summary = response.json()
                    
                    with col1 if i % 2 == 0 else col2:
                        st.markdown(f"### {name}")
                        if "message" in summary:
                            st.info(summary["message"])
                        else:
                            for key, value in summary.items():
                                if isinstance(value, float):
                                    st.metric(key.replace("_", " ").title(), f"{value:.2f}")
                                else:
                                    st.metric(key.replace("_", " ").title(), value)
            except Exception as e:
                with col1 if i % 2 == 0 else col2:
                    st.warning(f"{name}: Backend non disponible")
    
    with tab2:
        st.subheader("📋 Données Détaillées")
        
        selected_service = st.selectbox("Sélectionner un service", list(service_map.keys()))
        service_type = service_map[selected_service]
        
        hours_data = st.slider("Période (heures)", 1, 168, 24, key="hours_data")
        limit = st.number_input("Nombre d'enregistrements", 10, 1000, 100)
        
        if st.button("🔍 Charger les données"):
            try:
                response = requests.get(
                    f"{BACKEND_URL}/api/analytics/{service_type}?hours={hours_data}&limit={limit}",
                    timeout=10
                )
                if response.status_code == 200:
                    result = response.json()
                    data = result.get("data", [])
                    
                    if data:
                        df = pd.DataFrame(data)
                        st.success(f"✅ {len(data)} enregistrements trouvés")
                        
                        # Direct download option for current view
                        csv_data = df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Télécharger cette vue en CSV",
                            data=csv_data,
                            file_name=f"{service_type}_view_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                        
                        st.dataframe(df, use_container_width=True)
                    else:
                        st.info("Aucune donnée trouvée pour cette période")
                else:
                    st.error(f"Erreur: {response.status_code}")
            except Exception as e:
                st.error(f"Erreur de connexion: {e}")
    
    with tab3:
        st.subheader("💾 Export CSV")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Export par Service")
            export_service = st.selectbox("Service à exporter", list(service_map.keys()), key="export_service")
            export_hours = st.slider("Période (heures)", 1, 720, 24, key="export_hours")
            
            if st.button("📥 Exporter en CSV", key="export_single"):
                try:
                    service_type = service_map[export_service]
                    response = requests.post(
                        f"{BACKEND_URL}/api/analytics/{service_type}/export?hours={export_hours}",
                        timeout=30
                    )
                    if response.status_code == 200:
                        result = response.json()
                        if result.get("success"):
                            st.success(f"✅ Fichier créé: {result.get('filename')}")
                        else:
                            st.warning(result.get("message", "Aucune donnée"))
                    else:
                        st.error(f"Erreur: {response.status_code}")
                except Exception as e:
                    st.error(f"Erreur: {e}")
        
        with col2:
            st.markdown("### Export Tous les Services")
            export_all_hours = st.slider("Période (heures)", 1, 720, 24, key="export_all_hours")
            
            if st.button("📥 Exporter TOUT en CSV", key="export_all"):
                try:
                    response = requests.post(
                        f"{BACKEND_URL}/api/analytics/export-all?hours={export_all_hours}",
                        timeout=60
                    )
                    if response.status_code == 200:
                        result = response.json()
                        if result.get("success"):
                            st.success("✅ Fichiers créés:")
                            for service, filename in result.get("exports", {}).items():
                                st.write(f"  • {service}: {filename}")
                    else:
                        st.error(f"Erreur: {response.status_code}")
                except Exception as e:
                    st.error(f"Erreur: {e}")
        
        st.markdown("---")
        st.markdown("### 📂 Fichiers CSV Disponibles")
        
        if st.button("🔄 Rafraîchir la liste"):
            st.rerun()
        
        try:
            response = requests.get(f"{BACKEND_URL}/api/csv-files", timeout=5)
            if response.status_code == 200:
                files = response.json()
                if files:
                    for f in files:
                        col_a, col_b, col_c = st.columns([3, 1, 1])
                        with col_a:
                            st.write(f"📄 {f['filename']}")
                        with col_b:
                            st.write(f"{f['size'] / 1024:.1f} KB")
                        with col_c:
                            try:
                                # We need to fetch the file content to use st.download_button
                                # For a list, it might be better to have a helper or fetch on demand
                                # But for simplicity in this small app, we fetch it
                                file_resp = requests.get(f"{BACKEND_URL}/api/csv-files/{f['filename']}")
                                if file_resp.status_code == 200:
                                    st.download_button(
                                        label="Télécharger",
                                        data=file_resp.content,
                                        file_name=f['filename'],
                                        mime="text/csv",
                                        key=f"dl_{f['filename']}"
                                    )
                                else:
                                    st.write("Indisponible")
                            except:
                                st.write("Erreur")
                else:
                    st.info("Aucun fichier CSV disponible. Exportez des données d'abord.")
            else:
                st.warning("Impossible de récupérer la liste des fichiers")
        except Exception as e:
            st.warning(f"Backend non disponible: {e}")

# Footer
st.markdown("---")
st.markdown("**💡 Astuce:** Assurez-vous que le backend est actif sur le port 5000.")
