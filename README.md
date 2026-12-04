# Maternal Health Risk Screener (CS4232 – Track B)

Kwaku Asiedu-Mensah · 10022300181 · Academic City University

A Streamlit web app that takes a pregnant woman's six antenatal vital signs (age, systolic and
diastolic blood pressure, blood sugar, body temperature, heart rate) and returns her predicted
maternal-health risk level (low / mid / high) with its probability.

- **Model:** scikit-learn pipeline (cleaning → median imputation → StandardScaler → RBF-kernel SVM, C=0.1, γ=0.3, balanced class weights)
- **Data:** UCI Maternal Health Risk dataset (1,014 rows → 452 unique records after de-duplication)
- **Primary metric:** recall on the high-risk class — 0.87 on the held-out test set (20 of 23 high-risk women caught)

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `mh_utils.py` | Shared cleaning function and constants (needed to load the model) |
| `maternal_risk_model.joblib` | Trained pipeline saved by the notebook |
| `maternal_health_risk.csv` | Dataset (used only if the saved model cannot be loaded) |
| `MaternalHealthRisk_TrackB.ipynb` | Full analysis notebook (Tasks 1–5) |
| `requirements.txt` | Library versions |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

*Decision-support prototype for a university project — not a medical device.*
