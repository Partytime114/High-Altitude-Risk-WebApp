import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="High-Altitude Hematological Risk Calculator", page_icon="🩺", layout="wide")

st.markdown("""
    <style>
    .main-header { font-size: 32px; font-weight: bold; color: #0E4D92; text-align: center; margin-bottom: 10px; }
    .sub-header { font-size: 16px; color: #555; text-align: center; margin-bottom: 30px; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🩺 High-Altitude Multi-dimensional Hematological Risk Evaluation System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">A Cross-System Early Screening Model Based on Routine Metabolic Biomarkers and EasyEnsemble Learning</div>', unsafe_allow_html=True)

@st.cache_resource
def load_models():
    # 🚨 云端版：直接在当前目录找
    model_dir = "."
    
    imputer = joblib.load(os.path.join(model_dir, "imputer.pkl"))
    iso = joblib.load(os.path.join(model_dir, "iso_model.pkl"))
    lof = joblib.load(os.path.join(model_dir, "lof_model.pkl"))
    model = joblib.load(os.path.join(model_dir, "easy_ensemble.pkl"))
    feature_names = joblib.load(os.path.join(model_dir, "feature_names.pkl"))
    return imputer, iso, lof, model, feature_names

try:
    imputer, iso_model, lof_model, final_model, feature_names = load_models()
except Exception as e:
    st.error(f"Failed to load models. Error: {e}")
    st.stop()

ui_labels = {
    'age2': 'Age (years)', 'sbp': 'Systolic BP (SBP, mmHg)', 'glu': 'Fasting Glucose (GLU, mmol/L)',
    'fer': 'Ferritin (FER, ng/mL)', 'fe': 'Serum Iron (Fe, umol/L)', 'hdl': 'High-Density Lipoprotein (HDL-C, mmol/L)',
    'tg': 'Triglycerides (TG, mmol/L)', 'ua': 'Uric Acid (UA, umol/L)', 'bmi': 'Body Mass Index (BMI)'
}

st.sidebar.header("👨‍⚕️ Patient Clinical Biomarkers")
st.sidebar.markdown("Please input the routine metabolic biomarkers. Missing values will be imputed.")

input_data = {}
input_data['age2'] = st.sidebar.slider(ui_labels['age2'], 18, 100, 50)
input_data['sbp'] = st.sidebar.slider(ui_labels['sbp'], 80, 220, 120)
input_data['glu'] = st.sidebar.number_input(ui_labels['glu'], 1.0, 30.0, 5.0, step=0.1)
input_data['fer'] = st.sidebar.number_input(ui_labels['fer'], 1.0, 1000.0, 150.0, step=10.0)
input_data['fe'] = st.sidebar.number_input(ui_labels['fe'], 1.0, 100.0, 15.0, step=0.5)
input_data['hdl'] = st.sidebar.number_input(ui_labels['hdl'], 0.1, 5.0, 1.2, step=0.1)
input_data['tg'] = st.sidebar.number_input(ui_labels['tg'], 0.1, 20.0, 1.5, step=0.1)
input_data['ua'] = st.sidebar.number_input(ui_labels['ua'], 100.0, 1000.0, 350.0, step=10.0)
input_data['bmi'] = st.sidebar.number_input(ui_labels['bmi'], 10.0, 50.0, 22.0, step=0.5)

st.markdown("### 📋 Prediction Panel")

if st.button("🚀 Evaluate High-Risk Probability", use_container_width=True):
    with st.spinner("Calculating systemic metabolic deviation and predicting risk..."):
        
        df_input = pd.DataFrame(np.zeros((1, len(feature_names))), columns=feature_names)
        for k, v in input_data.items():
            if k in df_input.columns:
                df_input[k] = v
                
        X_clean = imputer.transform(df_input)
        X_clean_df = pd.DataFrame(X_clean, columns=feature_names)
        
        X_base = X_clean_df.copy()
        X_clean_df['IF_Score'] = iso_model.decision_function(X_base)
        X_clean_df['LOF_Score'] = lof_model.decision_function(X_base)
        
        prob = final_model.predict_proba(X_clean_df)[0, 1]
        
        st.markdown("---")
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.metric(label="Predicted Probability of High-Risk Phenotype", value=f"{prob * 100:.1f}%")
            if prob >= 0.85:
                st.error("⚠️ **HIGH RISK WARNING**: This patient has a high probability of multi-dimensional hematological dysregulation. Immediate Complete Blood Count (CBC) confirmation is strongly recommended.")
            else:
                st.success("✅ **Low Risk**: The current metabolic profile does not suggest a high risk of hematological decompensation.")
                
        with col2:
            st.markdown("#### Key Biomarker Deviations (vs. Normal)")
            try:
                features_to_plot = ['fer', 'glu', 'fe', 'hdl', 'tg', 'ua', 'sbp']
                input_vals = [input_data[f] for f in features_to_plot]
                normal_medians = {'fer': 150, 'glu': 5.0, 'fe': 15, 'hdl': 1.2, 'tg': 1.5, 'ua': 350, 'sbp': 120}
                median_vals = [normal_medians[f] for f in features_to_plot]
                
                fig, ax = plt.subplots(figsize=(10, 4))
                x = np.arange(len(features_to_plot))
                width = 0.35
                
                ax.bar(x - width/2, input_vals, width, label='Patient', color='#E53935')
                ax.bar(x + width/2, median_vals, width, label='Reference Median', color='#90CAF9')
                
                ax.set_ylabel('Value')
                ax.set_xticks(x)
                ax.set_xticklabels([c.upper() for c in features_to_plot])
                ax.legend()
                plt.tight_layout()
                st.pyplot(fig)
            except Exception as e:
                st.write("Top Driving Factors: Ferritin (FER), Systemic Metabolic Deviation (IF_Score), Serum Iron (Fe).")