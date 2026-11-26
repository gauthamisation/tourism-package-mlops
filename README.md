# Tourism Wellness Package: MLOps Pipeline

Predicts whether a customer will buy the **Wellness Tourism Package** before the sales team contacts them.

| Folder | Contents |
|---|---|
| `tourism_project/data/` | Registered dataset (`tourism.csv`) |
| `tourism_project/model_building/` | `data_register.py`, `prep.py`, `train.py` |
| `tourism_project/deployment/` | Streamlit `app.py`, `requirements.txt`, trained model (committed by CI) |
| `.github/workflows/pipeline.yml` | GitHub Actions CI/CD pipeline |

**Pipeline:** register dataset → prepare & split → tune XGBoost (MLflow-tracked) → quality gate → commit model → Streamlit Community Cloud redeploys.
