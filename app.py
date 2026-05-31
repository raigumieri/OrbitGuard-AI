
import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.set_page_config(
    page_title="OrbitGuard AI",
    page_icon="🛰️",
    layout="centered"
)

@st.cache_resource
def load_model():
    model     = joblib.load("orbitguard_model.pkl")
    le_bioma  = joblib.load("le_bioma.pkl")
    le_estado = joblib.load("le_estado.pkl")
    le_estacao = joblib.load("le_estacao.pkl")
    le_target = joblib.load("le_target.pkl")
    return model, le_bioma, le_estado, le_estacao, le_target

model, le_bioma, le_estado, le_estacao, le_target = load_model()

st.title("🛰️ OrbitGuard AI")
st.markdown("""
Plataforma de previsão de **risco de queimada** baseada em dados satelitais do INPE.
Preencha os dados da região e clique em **Prever Risco**.
""")
st.caption("Dados: INPE BDQueimadas · Satélite AQUA_M-T · Janeiro–Maio 2026 · Apenas Brasil")
st.divider()

col1, col2 = st.columns(2)

with col1:
    dias_sem_chuva = st.slider("💧 Dias sem chuva", 0, 120, 10)
    precipitacao   = st.slider("🌧️ Precipitação (mm)", 0.0, 50.0, 0.0, step=0.5)
    frp            = st.slider("🔥 FRP — Potência Radiativa (MW)", 0.0, 2000.0, 15.0, step=5.0)
    mes            = st.selectbox("📅 Mês", list(range(1, 13)), index=4,
                                   format_func=lambda m: ["","Jan","Fev","Mar","Abr","Mai",
                                                           "Jun","Jul","Ago","Set","Out","Nov","Dez"][m])
    hora           = st.slider("🕐 Hora do dia", 0, 23, 14)

with col2:
    latitude  = st.number_input("📍 Latitude",  min_value=-34.0, max_value=5.0,  value=-12.0, step=0.1)
    longitude = st.number_input("📍 Longitude", min_value=-74.0, max_value=-32.0, value=-45.0, step=0.1)
    bioma   = st.selectbox("🌿 Bioma",          le_bioma.classes_.tolist())
    estado  = st.selectbox("📌 Estado",         le_estado.classes_.tolist())
    estacao = st.selectbox("🍂 Estação do Ano", le_estacao.classes_.tolist())

st.divider()

if st.button("🔍 Prever Risco de Queimada", use_container_width=True, type="primary"):
    seca_score = dias_sem_chuva * (1 - min(precipitacao, 1))
    frp_log    = np.log1p(frp)

    entrada = pd.DataFrame([{
        "DiaSemChuva":  dias_sem_chuva,
        "Precipitacao": precipitacao,
        "FRP":          frp,
        "FRP_log":      frp_log,
        "Latitude":     latitude,
        "Longitude":    longitude,
        "Mes":          mes,
        "Hora":         hora,
        "Seca_Score":   seca_score,
        "Bioma_enc":    le_bioma.transform([bioma])[0],
        "Estado_enc":   le_estado.transform([estado])[0],
        "Estacao_enc":  le_estacao.transform([estacao])[0],
    }])

    pred   = model.predict(entrada)[0]
    proba  = model.predict_proba(entrada)[0]
    classe = le_target.inverse_transform([pred])[0]

    icones = {"Alto": "🔴", "Médio": "🟡", "Baixo": "🟢"}
    st.subheader(f"Resultado: {icones.get(classe, "⚪")} Risco **{classe}** de Queimada")

    st.markdown("**Probabilidades por classe:**")
    for i, cls in enumerate(le_target.classes_):
        st.progress(float(proba[i]), text=f"{cls}: {proba[i]*100:.1f}%")

st.caption("OrbitGuard AI · FIAP Global Solution 2026 · Engenharia de Software · 4º Ano")
