import os
import sys
import sqlite3
from pathlib import Path
import requests
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from monitoring import generate_drift_report

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Phishing URL MLOps", page_icon="🛡️", layout="wide")
st.title("🛡️ Phishing URL Detection — MLOps Pipeline")

tab1, tab2 = st.tabs(["🔍 Détection Temps Réel", "📊 Monitoring & Data Drift"])

with tab1:
    st.subheader("Analyser une URL")
    url_input = st.text_input("Entrez une URL à vérifier :", "http://paypal-security-update.com/login/verify.php?session=98213")

    if st.button("Analyser l'URL", type="primary"):
        try:
            res = requests.post(f"{API_URL}/predict", json={"url": url_input}, timeout=5)
            data = res.json()

            col1, col2, col3 = st.columns(3)
            verdict = "🚨 PHISHING" if data["is_phishing"] else "✅ LÉGITIME"
            col1.metric("Verdict", verdict)
            col2.metric("Probabilité de Phishing", f"{data['phishing_probability'] * 100:.1f} %")
            col3.metric("Latence API", f"{data['latency_ms']} ms")
        except Exception as e:
            st.error(f"Erreur de connexion à l'API ({API_URL}) : {e}")

with tab2:
    st.subheader("Logs de production & Détection de dérive (Evidently AI)")
    db_path = "data/predictions.db"

    if os.path.exists(db_path):
        conn = sqlite3.connect(db_path)
        logs_df = pd.read_sql_query("SELECT timestamp, url, prediction, probability, latency_ms FROM prediction_logs ORDER BY id DESC LIMIT 20", conn)
        conn.close()

        if not logs_df.empty:
            c1, c2 = st.columns(2)
            c1.metric("Requêtes loguées (20 dernières)", len(logs_df))
            c2.metric("Latence moyenne", f"{logs_df['latency_ms'].mean():.2f} ms")
            st.dataframe(logs_df, use_container_width=True)

            if st.button("Générer le rapport Data Drift (Evidently AI)"):
                report_path = generate_drift_report()
                if report_path and os.path.exists(report_path):
                    with open(report_path, "r", encoding="utf-8") as f:
                        components.html(f.read(), height=800, scrolling=True)
                else:
                    st.warning("Il faut au moins 5 prédictions enregistrées pour calculer le Data Drift.")
        else:
            st.info("Aucune prédiction enregistrée pour l'instant. Teste quelques URLs dans le premier onglet.")
    else:
        st.info("Base de logs non initialisée. Lance une première prédiction.")
