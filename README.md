# ProcessIQ: Smart Manufacturing Quality Analytics

Manufacturing quality monitoring and anomaly detection with Python and Streamlit.

ProcessIQ analyzes injection moulding sensor data, detects unusual production cycles, predicts defect risk, and highlights sensor deviations for investigation.

## Features

- Six-page dashboard with machine/date filters and interactive charts
- Z-score, PCA, and Isolation Forest anomaly detection
- Random Forest defect prediction
- Sensor contribution analysis and normal operating profiles
- Manual predictions and CSV batch upload/download
- Reproducible synthetic data, exploratory notebook, and automated tests

## Run locally

Use Python 3.10 or later. Create and activate a virtual environment before installing dependencies:

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux. Then run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The first launch generates the data and trains the models. Later interactions reuse saved models and cached data.

To run the steps separately:

```bash
python generate_data.py
python train.py
python -m pytest -q
```

Open `notebooks/EDA.ipynb` for the exploratory analysis. Use `data/sample_prediction.csv` to try batch predictions.

## Approach

Eight sensors describe temperature, pressure, cooling, vibration, power, cycle duration, rotational speed, and moisture. Three derived features capture energy per cycle, cooling fraction, and the pressure-to-power relationship.

Raw observations are split chronologically into 70% training, 15% validation, and 15% testing. Imputation and scaling are fitted on training data only. The statistical profile and PCA use verified normal training cycles; operating thresholds use validation data. Identifiers and target labels are excluded from model features.

Anomaly detection and defect prediction have separate targets. Isolation Forest supplies the dashboard's overall anomaly status; Z-score and PCA results are shown alongside it.

## Results

Calculated on 1,500 held-out cycles from the seeded simulation:

| Task | Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Anomaly | Z-score | 0.821 | 0.798 | 0.809 | 0.931 |
| Anomaly | PCA | 0.942 | 0.910 | 0.926 | 0.976 |
| Anomaly | Isolation Forest | 0.755 | 0.607 | 0.673 | 0.936 |
| Defect | Random Forest | 0.377 | 0.247 | 0.299 | 0.625 |

All data is simulated. The defect classifier has limited recall, and its 92.8% accuracy is below the 93.8% all-non-defective baseline. Statistical contributions indicate investigation priorities, not proven causes. These results do not establish performance on real equipment.

## Project structure

```text
app.py                  Streamlit entry point
generate_data.py         Synthetic data generator
train.py                Training and evaluation
config.py               Paths and sensor definitions
src/                    Preprocessing, models, analysis, and inference
pages/                  Dashboard pages
assets/                 Application branding
data/                   Sample prediction CSV
notebooks/EDA.ipynb      Exploratory analysis
tests/                  Automated checks
```

Generated datasets, model files, and evaluation reports are recreated locally and excluded from version control.

**Stack:** Python, Pandas, NumPy, Scikit-learn, SciPy, Plotly, Streamlit, Joblib, Jupyter, and Pytest.
