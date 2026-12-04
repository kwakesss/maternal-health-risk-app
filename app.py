"""Maternal Health Risk — Streamlit app (CS4232 Track B, Task 5).

Enter a patient's six antenatal vital signs; the app returns the predicted risk level and its probability.
Model: cleaning -> median imputation -> StandardScaler -> RBF-kernel SVM (C=0.1, gamma=0.3, balanced classes),
trained on the de-duplicated UCI Maternal Health Risk data (see the notebook).
"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from mh_utils import CLASSES, FEATURES, flag_impossible_values

st.set_page_config(page_title="Maternal Health Risk Screener", page_icon="🩺", layout="centered")


@st.cache_resource
def load_model():
    """Load the pipeline saved by the notebook. If the file cannot be read (e.g. a library-version
    mismatch on the server), rebuild the identical pipeline from the CSV with the same split and settings."""
    try:
        return joblib.load("maternal_risk_model.joblib")["model"], "saved notebook model"
    except Exception:
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import FunctionTransformer, StandardScaler
        from sklearn.svm import SVC

        df = pd.read_csv("maternal_health_risk.csv").drop_duplicates().reset_index(drop=True)
        y = df["RiskLevel"].map({c: i for i, c in enumerate(CLASSES)}).values
        X_train, _, y_train, _ = train_test_split(df[FEATURES], y, test_size=0.2, stratify=y, random_state=42)
        model = Pipeline([
            ("clean", FunctionTransformer(flag_impossible_values)),
            ("prep", ColumnTransformer([("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                                          ("scale", StandardScaler())]), FEATURES)])),
            ("model", SVC(kernel="rbf", C=0.1, gamma=0.3, class_weight="balanced",
                          probability=True, random_state=42)),
        ]).fit(X_train, y_train)
        return model, "rebuilt from data (same settings)"


model, model_source = load_model()

# ------------------------------------------------------------------ header
st.title("🩺 Maternal Health Risk Screener")
st.caption("DataHarbor Analytics · CS4232 Track B · Kwaku Asiedu-Mensah (10022300181)")
st.write(
    "Enter the vital signs recorded at an antenatal visit. The model estimates whether the woman is "
    "**low, mid or high risk**, so that specialist care can reach high-risk women first."
)

# ------------------------------------------------------------------ inputs
with st.form("patient"):
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Age (years)", min_value=10, max_value=70, value=28, step=1)
        sbp = st.number_input("Systolic blood pressure (mmHg)", min_value=60, max_value=200, value=120, step=1)
        dbp = st.number_input("Diastolic blood pressure (mmHg)", min_value=40, max_value=140, value=80, step=1)
    with c2:
        bs = st.number_input("Blood sugar (mmol/L)", min_value=3.0, max_value=25.0, value=7.0, step=0.1, format="%.1f")
        temp = st.number_input("Body temperature (°F)", min_value=95.0, max_value=106.0, value=98.0, step=0.1, format="%.1f")
        hr = st.number_input("Heart rate (bpm)", min_value=40, max_value=150, value=76, step=1)
    submitted = st.form_submit_button("Assess risk", type="primary", use_container_width=True)

# Training-data ranges (de-duplicated data) — warn when a value is outside what the model has seen
TRAIN_RANGE = {"Age": (10, 70), "SystolicBP": (70, 160), "DiastolicBP": (49, 100),
               "BS": (6.0, 19.0), "BodyTemp": (98.0, 103.0), "HeartRate": (60, 90)}

if submitted:
    if dbp >= sbp:
        st.error("Diastolic pressure must be lower than systolic pressure — please check the readings.")
        st.stop()

    patient = pd.DataFrame([{"Age": age, "SystolicBP": sbp, "DiastolicBP": dbp,
                             "BS": bs, "BodyTemp": temp, "HeartRate": hr}])[FEATURES]
    proba = model.predict_proba(patient)[0]
    k = int(np.argmax(proba))                      # deployed rule: most probable class
    label = CLASSES[k]

    style = {"low risk": ("🟢", st.success), "mid risk": ("🟠", st.warning), "high risk": ("🔴", st.error)}
    icon, box = style[label]
    box(f"{icon} **Predicted: {label.upper()}** — probability **{proba[k]:.0%}**")

    st.subheader("Probability of each risk level")
    st.bar_chart(pd.DataFrame({"probability": proba}, index=["low risk", "mid risk", "high risk"]),
                 horizontal=True, height=180)
    st.table(pd.DataFrame({"Risk level": CLASSES, "Probability": [f"{p:.1%}" for p in proba]}).set_index("Risk level"))

    advice = {
        "high risk": "Refer for specialist review as a priority.",
        "mid risk": "Closer monitoring advised; re-check vital signs at the next visit.",
        "low risk": "Continue routine antenatal care.",
    }
    st.info(f"**Suggested action:** {advice[label]}")

    outside = [f for f, (lo, hi) in TRAIN_RANGE.items() if not lo <= patient.iloc[0][f] <= hi]
    if outside:
        st.warning("These readings are outside the range the model was trained on, so treat the result "
                   f"with extra caution: {', '.join(outside)}.")

# ------------------------------------------------------------------ about
with st.expander("About this model"):
    st.markdown(f"""
- **Model:** RBF-kernel Support Vector Machine (C = 0.1, γ = 0.3, balanced class weights) inside a scikit-learn
  pipeline (cleaning → median imputation → standard scaling). Loaded from: *{model_source}*.
- **Data:** UCI Maternal Health Risk, 1,014 rows → **452 unique records** after removing duplicates.
- **Primary metric:** recall on the **high-risk** class (share of truly high-risk women the model catches),
  with a guard-rail that at least half of flagged women are truly high risk.
- **Held-out test results (91 women):** high-risk recall **0.87** (20 of 23 caught), high-risk precision **0.67**,
  accuracy **0.68**.
- **Known limitations:** mid risk is hard to separate from low risk; out-of-fold analysis shows the model misses
  more high-risk women aged 20–34 (recall 0.67) than older or younger mothers.
""")
st.caption("⚠️ Decision-support prototype for a university project — not a medical device and not a diagnosis. "
           "Clinical judgement always takes priority.")
