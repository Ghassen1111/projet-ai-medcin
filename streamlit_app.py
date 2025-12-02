# streamlit_app.py
import streamlit as st
import requests

API_URL = "http://127.0.0.1:5000/predict"

st.set_page_config(page_title="Heart Disease Predictor", layout="centered")

st.title("Heart Disease Prediction (Streamlit)")

with st.form("input_form"):
    age = st.number_input("Age", min_value=1, max_value=120, value=55)
    sex = st.selectbox("Sex", options=["M", "F"], index=0)
    chest = st.selectbox("ChestPainType", options=["ATA","NAP","ASY","TA"], index=0)
    resting_bp = st.number_input("RestingBP", min_value=50, max_value=300, value=120)
    cholesterol = st.number_input("Cholesterol", min_value=0, max_value=1000, value=240)
    fasting_bs = st.selectbox("FastingBS", options=[0,1], index=0)
    resting_ecg = st.selectbox("RestingECG", options=["Normal","ST","LVH"], index=0)
    max_hr = st.number_input("MaxHR", min_value=50, max_value=250, value=150)
    exercise_angina = st.selectbox("ExerciseAngina", options=["Y","N"], index=1)
    oldpeak = st.number_input("Oldpeak", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    st_slope = st.selectbox("ST_Slope", options=["Up","Flat","Down"], index=0)

    submitted = st.form_submit_button("Prédire")

if submitted:
    payload = {
        "Age": int(age),
        "Sex": sex,
        "ChestPainType": chest,
        "RestingBP": int(resting_bp),
        "Cholesterol": int(cholesterol),
        "FastingBS": int(fasting_bs),
        "RestingECG": resting_ecg,
        "MaxHR": int(max_hr),
        "ExerciseAngina": exercise_angina,
        "Oldpeak": float(oldpeak),
        "ST_Slope": st_slope
    }

    try:
        with st.spinner("Envoi au modèle…"):
            resp = requests.post(API_URL, json=payload, timeout=15)
        if resp.status_code == 200:
            r = resp.json()
            st.success("Prédiction reçue")
            st.metric("Prediction (0 = pas, 1 = oui)", r.get("prediction", "N/A"))
            st.metric("Probabilité", r.get("risk_probability", "N/A"))
            st.write("Niveau de risque:", r.get("risk_level", "N/A"))
            st.json(r)
        else:
            st.error(f"Erreur API: {resp.status_code}")
            try:
                st.write(resp.json())
            except Exception:
                st.write(resp.text)
    except requests.exceptions.RequestException as e:
        st.error("Impossible de contacter l'API Flask.")
        st.write(str(e))

st.markdown("---")
st.markdown("**Usage** : démarre d'abord ton API Flask (`python -m src.api.app`), puis :") 
st.code("pip install streamlit requests\nstreamlit run streamlit_app.py")
