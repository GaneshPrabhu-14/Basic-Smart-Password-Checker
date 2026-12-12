
import streamlit as st
import pandas as pd
import joblib
import re

st.set_page_config(
    page_title="SecurePass AI",
    page_icon="🔐",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("password_model.pkl")

model = load_model()

st.title("🔐 SecurePass AI")
st.caption("Machine Learning Based Password Strength Analyzer")

st.markdown("---")

password = st.text_input(
    "Enter a sample password",
    type="password",
    placeholder="Enter password to analyze..."
)

if st.button("Analyze Password", use_container_width=True):

    if not password:
        st.warning("Please enter a password.")

    else:
        features = pd.DataFrame([{
            "length": len(password),
            "uppercase": sum(c.isupper() for c in password),
            "lowercase": sum(c.islower() for c in password),
            "digits": sum(c.isdigit() for c in password),
            "special": sum(not c.isalnum() for c in password)
        }])

        prediction = model.predict(features)[0]

        st.subheader("Analysis Result")

        colors = {
            "Weak": "🔴",
            "Medium": "🟠",
            "Strong": "🟢"
        }

        st.success(
            f"{colors.get(prediction, 'ℹ️')} Predicted Strength: {prediction}"
        )

        st.subheader("Password Features")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Length", len(password))
            st.metric(
                "Uppercase",
                features["uppercase"].iloc[0]
            )
            st.metric(
                "Digits",
                features["digits"].iloc[0]
            )

        with col2:
            st.metric(
                "Lowercase",
                features["lowercase"].iloc[0]
            )
            st.metric(
                "Special Characters",
                features["special"].iloc[0]
            )

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)[0]
            confidence = max(probabilities) * 100
            st.write(f"Model prediction confidence: {confidence:.1f}%")

        st.info(
            "Educational prediction only. "
            "Character patterns do not guarantee password security."
        )
