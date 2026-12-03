import os
import requests
import streamlit as st

st.set_page_config(
    page_title="Customer Churn",
    page_icon="📊",
    layout="wide"
)

st.title("Telecom Customer Churn Prediction")

# Backend API configuration
try:
    api = st.secrets.get(
        "API_URL",
        os.getenv("API_URL", "http://127.0.0.1:8000")
    )
except FileNotFoundError:
    api = os.getenv("API_URL", "http://127.0.0.1:8000")

api = api.rstrip("/")


# Retrieve data from backend
def get(path):
    r = requests.get(api + path, timeout=60)
    r.raise_for_status()
    return r.json()


try:
    schema, report = get("/schema"), get("/metrics")
except requests.RequestException as exc:
    st.error(f"Backend unavailable: {exc}")
    st.stop()


# Model performance dashboard
st.caption(report["model"] + " | Historical dataset evaluation")

st.subheader("Model Performance")

cols = st.columns(3)

for col, key in zip(cols, ["Recall", "ROC-AUC", "F1"]):
    col.metric(key, f"{report['metrics'][key]:.2%}")

st.divider()


# Customer input form
st.subheader("Customer Details")

customer = {}

with st.form("customer"):
    cols = st.columns(3)

    for i, (key, spec) in enumerate(schema.items()):
        with cols[i % 3]:

            if spec["type"] == "category":
                customer[key] = st.selectbox(
                    key,
                    spec["options"],
                    index=spec["options"].index(spec["default"])
                )

            else:
                cast = int if spec["integer"] else float

                customer[key] = st.number_input(
                    key,
                    min_value=cast(spec["min"]),
                    max_value=cast(spec["max"]),
                    value=cast(spec["default"]),
                    step=1 if spec["integer"] else 0.01
                )

    submitted = st.form_submit_button(
        "Predict Churn",
        type="primary"
    )


# Prediction results
if submitted:
    try:
        with st.spinner("Analyzing customer details..."):
            r = requests.post(
                api + "/predict",
                json={"customer": customer},
                timeout=60
            )

            r.raise_for_status()
            result = r.json()

        prediction = int(result["prediction"])
        probability = float(result["score"])
        threshold = float(result["threshold"])

        st.divider()
        st.subheader("Prediction Results")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Predicted Class",
                "1 - Churn" if prediction == 1
                else "0 - No Churn"
            )

        with col2:
            st.metric(
                "Estimated Churn Probability",
                f"{probability:.2%}"
            )

        with col3:
            st.metric(
                "Decision Threshold",
                f"{threshold:.2%}"
            )

        st.progress(probability)

        # Binary classification and recommendation
        if prediction == 1:
            st.error("Prediction: CHURN (Class 1)")

            st.write(
                f"The estimated churn probability "
                f"({probability:.2%}) is greater than or equal "
                f"to the decision threshold ({threshold:.2%})."
            )

            st.subheader("Business Recommendation")

            st.warning(
                "Flag this customer for retention review. "
                "Consider personalized offers, customer support "
                "or subscription plan recommendations."
            )

        else:
            st.success("Prediction: NO CHURN (Class 0)")

            st.write(
                f"The estimated churn probability "
                f"({probability:.2%}) is below the "
                f"decision threshold ({threshold:.2%})."
            )

            st.subheader("Business Recommendation")

            st.info(
                "No immediate retention intervention is "
                "recommended based on the selected threshold. "
                "Continue regular customer engagement."
            )

    except requests.RequestException as exc:
        st.error(f"Prediction failed: {exc}")


# Project limitations
st.divider()

st.caption(
    "Portfolio demonstration. Historical calibration does not "
    "guarantee future reliability. Inputs are limited to observed "
    "training ranges; service combinations are not cross-validated."
)