# 🔬 Breast Cancer Diagnostic API

A machine learning web application that predicts whether a breast tumor is **malignant** or **benign** based on 30 tumor measurements — powered by a tuned **Random Forest classifier** and served via a **FastAPI** backend with an interactive **HTML/CSS/JS** frontend.

---

## 📁 Project Structure

```
Week4-Tasks/
│
├── 📓 train_model.ipynb        # Data loading, EDA, model training & comparison
├── 🤖 app.py                   # FastAPI backend (REST API + serves UI)
├── 📊 model_comparison.csv     # Model performance results (auto-generated)
├── 💾 breast_cancer_model.joblib      # Serialized best model bundle (auto-generated)
├── 📋 requirements.txt         # Python dependencies
├── 📂 templates/
│   └── 🌐 index.html           # Frontend UI (HTML + CSS + JS)
└── 📂 venv/                    # Python virtual environment
```

---

## 🧠 How It Works

### 1. 📓 Model Training (`train_model.ipynb`)

- Loads the **Wisconsin Breast Cancer Dataset** (569 samples, 30 features)
- Trains and compares **8 models**: Logistic Regression, Decision Tree, Random Forest, Tuned Random Forest (GridSearchCV), Linear Regression, K-Nearest Neighbors, KMeans Clustering & Agglomerative Clustering
- Uses **GridSearchCV** to tune the best Random Forest
- Saves the **highest-accuracy model** + scaler into `breast_cancer_model.joblib`
- Outputs `model_comparison.csv` with Accuracy, Precision, Recall, F1, ROC AUC & Silhouette scores

### 2. ⚡ API (`app.py`)

- Built with **FastAPI**
- Loads `breast_cancer_model.joblib` on startup
- Exposes REST endpoints for predictions, health checks, and random samples
- Serves the HTML frontend at `/`

### 3. 🌐 Frontend (`templates/index.html`)

- 30 input fields (one per tumor feature)
- **📥 Fill Sample Data** — fetches a random real patient row from the dataset via the `/sample` endpoint
- **Predict Diagnosis** — sends a `POST /predict` request via `fetch` and renders a color-coded result card

---

## 📊 Model Comparison Results

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|:---|:---:|:---:|:---:|:---:|:---:|
| 🥇 Random Forest | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9927 |
| 🥈 Decision Tree | 0.7281 | 0.5821 | 0.9286 | 0.7156 | 0.7698 |
| 🥉 Logistic Regression | 0.7193 | 0.5694 | 0.9762 | 0.7193 | 0.7728 |
| Linear Regression | 0.6930 | 0.5467 | 0.9762 | 0.7009 | 0.7520 |
| K-Nearest Neighbors | 0.6930 | 0.5479 | 0.9524 | 0.6957 | 0.7470 |
| KMeans Clustering | — | — | — | — | Silhouette: 0.3152 |
| Agglomerative Clustering | — | — | — | — | Silhouette: 0.3301 |

> The best model by accuracy is automatically selected and saved to `breast_cancer_model.joblib`.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- `pip`

### Step 1 — Clone & Set Up Environment

```bash
cd Week4-Tasks
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2 — Train the Model

Open and run all cells in `train_model.ipynb`.  
This will generate:
- ✅ `breast_cancer_model.joblib` — the saved model bundle
- ✅ `model_comparison.csv` — performance comparison table

### Step 3 — Start the API Server

```bash
source venv/bin/activate
uvicorn app:app --reload
```

You should see:
```
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### Step 4 — Open the App

Open your browser and go to 👉 **http://127.0.0.1:8000**

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|:---:|:---|:---|
| `GET` | `/` | 🖥️ Serves the interactive UI |
| `GET` | `/health` | 💚 Health check |
| `GET` | `/features` | 📋 List of all 30 feature names |
| `GET` | `/sample` | 🎲 Returns a random sample from the dataset |
| `POST` | `/predict` | 🔮 Predicts diagnosis from 30 feature values |
| `GET` | `/docs` | 📖 Swagger interactive API docs |

### 🔮 `POST /predict` — Request Body

```json
{
  "features": {
    "mean radius": 17.99,
    "mean texture": 10.38,
    "mean perimeter": 122.8,
    "mean area": 1001.0,
    "mean smoothness": 0.1184,
    "mean compactness": 0.2776,
    "mean concavity": 0.3001,
    "mean concave points": 0.1471,
    "mean symmetry": 0.2419,
    "mean fractal dimension": 0.07871,
    "radius error": 1.095,
    "texture error": 0.9053,
    "perimeter error": 8.589,
    "area error": 153.4,
    "smoothness error": 0.006399,
    "compactness error": 0.04904,
    "concavity error": 0.05373,
    "concave points error": 0.01587,
    "symmetry error": 0.03003,
    "fractal dimension error": 0.006193,
    "worst radius": 25.38,
    "worst texture": 17.33,
    "worst perimeter": 184.6,
    "worst area": 2019.0,
    "worst smoothness": 0.1622,
    "worst compactness": 0.6656,
    "worst concavity": 0.7119,
    "worst concave points": 0.2654,
    "worst symmetry": 0.4601,
    "worst fractal dimension": 0.1189
  }
}
```

### ✅ Response

```json
{
  "prediction": 0,
  "diagnosis": "malignant",
  "confidence": 0.99,
  "probabilities": {
    "malignant_0": 0.99,
    "benign_1": 0.01
  }
}
```

---

## 🖥️ Using the UI

1. Go to `http://127.0.0.1:8000`
2. Click **📥 Fill Sample Data** to auto-fill a random real patient sample
3. Click **Predict Diagnosis** to get the result
4. The result card will show:
   - 🔴 **Malignant** or 🟢 **Benign** diagnosis
   - Confidence percentage badge
   - Probability breakdown bar chart

---

## 🛠️ Tech Stack

| Layer | Technology |
|:---|:---|
| 🧠 ML | scikit-learn (Random Forest, GridSearchCV) |
| ⚡ Backend | FastAPI + Uvicorn |
| 💾 Serialization | joblib |
| 🌐 Frontend | HTML5, CSS3, Vanilla JS (fetch API) |
| 📊 Data | pandas, numpy |
| 🗃️ Dataset | Wisconsin Breast Cancer Dataset (sklearn) |

---

## 📌 Notes

- `breast_cancer_model.joblib` is **auto-selected** as the highest-accuracy classifier from `results_df` — no manual model picking needed.
- Re-running `train_model.ipynb` regenerates both `breast_cancer_model.joblib` and `model_comparison.csv` automatically.
- The `/sample` endpoint picks a **different random row** every time, so you can test multiple patient profiles without manually typing values.

---

> ⚠️ **Disclaimer:** This project is for educational purposes only. It is not intended for real medical diagnosis.
