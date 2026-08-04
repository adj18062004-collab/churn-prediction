# Customer Churn Prediction — Notebook + Streamlit Dashboard

## 📦 What's in this bundle
| File | Purpose |
|---|---|
| `Customer_Churn_Prediction_Dashboard.ipynb` | Full pipeline: data generation → EDA → model training/tuning → evaluation → export. Runs standalone on **Google Colab** or **Jupyter**. |
| `streamlit_app.py` | Interactive retention dashboard (Overview, Segment Insights, High-Risk Customer list, live single-customer predictor). |
| `churn_model.pkl` | Pre-trained model pipeline (already trained, ready to use). |
| `model_metadata.json` | Model name, features, and test metrics. |
| `telco_customer_churn.csv` | The dataset used to train the model. |
| `requirements.txt` | Dependencies for the dashboard. |

The dashboard already has a trained model + dataset next to it, so **you can run it immediately** without touching the notebook. Re-run the notebook only if you want to regenerate the data or retrain the model (e.g., on the real IBM Telco CSV).

---

## ▶️ Option A — Run the notebook (Jupyter or Colab)

**Jupyter (local):**
```bash
pip install jupyter scikit-learn pandas matplotlib seaborn joblib
jupyter notebook Customer_Churn_Prediction_Dashboard.ipynb
```

**Google Colab:**
1. Go to https://colab.research.google.com → File → Upload notebook → select `Customer_Churn_Prediction_Dashboard.ipynb`.
2. Run all cells (`Runtime → Run all`). The notebook installs its own dependencies, generates the dataset, trains/tunes 3 models, and exports `churn_model.pkl`.
3. The last "download" cell in Section 6 pulls `churn_model.pkl`, `model_metadata.json`, and `telco_customer_churn.csv` to your computer — put them next to `streamlit_app.py` if you retrained and want the dashboard to reflect the new model.

> To use the **real IBM Telco Customer Churn dataset** instead of the synthetic one, replace the data-generation cell with `df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")` — all downstream cells use the same column names and work unchanged.

---

## ▶️ Option B — Run the dashboard locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
Opens at `http://localhost:8501`.

---

## ▶️ Option C — Run the dashboard from Google Colab
Colab can't expose local ports directly, so use a tunnel. The notebook's final section
("8. Interactive Dashboard (Streamlit)") includes a ready-to-run cell using `pyngrok`:

```python
!pip install -q streamlit plotly pyngrok
# upload streamlit_app.py, churn_model.pkl, model_metadata.json, telco_customer_churn.csv
# into the Colab file browser first, then run:

from pyngrok import ngrok
import threading, time, os

def run_streamlit():
    os.system("streamlit run streamlit_app.py --server.port 8501 --server.headless true")

threading.Thread(target=run_streamlit).start()
time.sleep(6)
print(ngrok.connect(8501))
```
Click the printed URL to open the live dashboard.

---

## 🖥️ Dashboard tabs
- **Overview** — KPI cards (churn rate, high-risk count, revenue at risk) + churn/risk distribution charts.
- **Segment Insights** — churn rate by contract, payment method, internet service, add-on subscriptions.
- **High-Risk Customers** — sortable/filterable table of customers above a chosen churn-probability threshold, with CSV export for the retention team.
- **Predict a Customer** — live form to score a single customer profile and get a risk tier + recommended action.

## 🔁 Retraining cadence
Re-run the notebook whenever you have a fresh export of customer data, replace the 3 files next to `streamlit_app.py`, and the dashboard picks up the new model automatically (Streamlit's cache keys off file content).

## 👨‍💻 Author

**Aditya Jedhe**

GitHub: https://github.com/adj18062004

---
