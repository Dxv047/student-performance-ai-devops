
import os
import streamlit as st
import requests

# Page configuration
st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="centered"
)

# API configuration
API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)

# Dashboard heading
st.title("🎓 Student Performance Prediction")
st.subheader("AI-Based Academic Analysis")

st.write(
    "Enter student details to predict academic performance."
)

st.info(
    "This model uses first and second period grades "
    "to estimate final academic performance."
)

# Academic information
st.header("📚 Academic Information")

g1 = st.slider(
    "First Period Grade (G1)",
    0, 20, 10
)

g2 = st.slider(
    "Second Period Grade (G2)",
    0, 20, 10
)

studytime = st.slider(
    "Weekly Study Time",
    1, 4, 3
)

failures = st.number_input(
    "Previous Failures",
    min_value=0,
    max_value=10,
    value=0
)

absences = st.number_input(
    "Number of Absences",
    min_value=0,
    max_value=100,
    value=2
)

# Student information
st.header("👨‍🎓 Student Information")

health = st.slider(
    "Health Status",
    1, 5, 4
)

internet = st.selectbox(
    "Internet Access",
    ["yes", "no"]
)

schoolsup = st.selectbox(
    "School Support",
    ["yes", "no"]
)

famsup = st.selectbox(
    "Family Support",
    ["yes", "no"]
)

# Prediction
if st.button(
    "Predict Performance",
    type="primary",
    use_container_width=True
):

    data = {
        "G1": g1,
        "G2": g2,
        "studytime": studytime,
        "failures": failures,
        "absences": absences,
        "health": health,
        "internet": internet,
        "schoolsup": schoolsup,
        "famsup": famsup
    }

    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=data,
            timeout=10
        )

        response.raise_for_status()

        result = response.json()

        score = result["predicted_score"]

        st.success("Prediction completed!")

        st.metric(
            "Predicted Final Grade",
            f"{score} / 20"
        )

        st.progress(
            min(max(score / 20, 0.0), 1.0)
        )

        st.subheader("Performance Result")

        if score < 10:
            st.warning(result["performance"])

        elif score < 15:
            st.info(result["performance"])

        else:
            st.success(result["performance"])

        st.caption(
            "This is an estimated score, not a guaranteed result."
        )

    except requests.RequestException as error:
        st.error(
            f"API Connection Error: {error}"
        )

    except (KeyError, ValueError) as error:
        st.error(
            f"Unexpected API response: {error}"
        )
