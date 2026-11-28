
import streamlit as st
import pandas as pd

from model.prediction import predict_conditions
from utils.validation import validate_symptoms


# Page configuration
st.set_page_config(
    page_title="HealthTrack AI",
    page_icon="🏥",
    layout="wide"
)


# Custom styling
st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }

    .block-container {
        padding-top: 2rem;
        max-width: 1100px;
    }

    .main-title {
        font-size: 38px;
        font-weight: 700;
        color: #173b57;
    }

    .subtitle {
        color: #64748b;
        font-size: 16px;
    }

    .result-card {
        background-color: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        margin-bottom: 12px;
    }

    .condition-name {
        color: #173b57;
        font-size: 20px;
        font-weight: 600;
    }

    .confidence {
        color: #0f766e;
        font-size: 17px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# Header
st.markdown(
    '<div class="main-title">🏥 HealthTrack AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered Symptom Analysis Assistant</div>',
    unsafe_allow_html=True
)

st.write("")


# Medical disclaimer
st.info(
    "Educational demonstration only. This application does not "
    "provide medical diagnoses or replace professional medical advice."
)


# Symptom input section
st.markdown("## 🔍 Symptom Analysis")

st.write(
    "Enter your symptoms below. You can enter multiple symptoms "
    "separated by commas."
)


with st.form("symptom_form"):

    symptoms = st.text_area(
        "Describe your symptoms",
        placeholder="Example: fever, cough, headache, sore throat",
        height=120
    )

    submitted = st.form_submit_button(
        "Analyze Symptoms",
        use_container_width=True
    )


# Prediction section
if submitted:

    # Clear previous results before processing new input
    st.session_state.pop("predictions", None)
    st.session_state.pop("symptoms", None)

    is_valid, error_message = validate_symptoms(symptoms)

    if not is_valid:

        st.error(error_message)

    else:

        try:
            with st.spinner("Analyzing symptoms..."):

                predictions = predict_conditions(
                    symptoms,
                    top_n=3
                )

            if not predictions or len(predictions) < 3:

                st.error(
                    "Unable to predict conditions at this time"
                )

            else:

                st.session_state["predictions"] = predictions
                st.session_state["symptoms"] = symptoms

        except Exception as error:

            print("Prediction error:", error)

            st.error(
                "Unable to predict conditions at this time"
            )


# Results display section
if "predictions" in st.session_state:

    predictions = st.session_state["predictions"]

    st.divider()

    st.markdown("## 📊 Prediction Results")

    st.write(
        "Here are the top three potential conditions "
        "identified by the machine learning model."
    )

    for index, item in enumerate(predictions, start=1):

        condition = item["condition"]
        confidence = item["confidence"]

        with st.container(border=True):

            col1, col2 = st.columns([3, 1])

            with col1:

                st.markdown(
                    f"### {index}. {condition}"
                )

            with col2:

                st.metric(
                    "Model confidence",
                    f"{confidence:.2f}%"
                )

            st.progress(
                min(max(confidence / 100, 0.0), 1.0)
            )


    # Save results section
    st.markdown("### 💾 Save Your Results")

    results_df = pd.DataFrame(predictions)

    results_df.insert(
        0,
        "Input Symptoms",
        st.session_state["symptoms"]
    )

    # Generate CSV without Generated At column
    csv_data = results_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Results as CSV",
        data=csv_data,
        file_name="healthtrack_ai_results.csv",
        mime="text/csv",
        use_container_width=True
    )


# Footer
st.divider()

st.caption(
    "HealthTrack AI | Machine Learning Demonstration | "
    "Not intended for medical diagnosis."
)
