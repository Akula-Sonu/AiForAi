# AI For AI - Your ML Model Doctor

An intelligent end-to-end ML platform that auto-detects datasets, recommends models, trains with early stopping, diagnoses performance issues, and provides actionable suggestions.

![AI For AI](https://img.shields.io/badge/AI-For%20AI-6366f1?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-4479A1?style=for-the-badge&logo=mysql&logoColor=white)
![Bootstrap](https://img.shields.io/badge/Bootstrap-7952B3?style=for-the-badge&logo=bootstrap&logoColor=white)

## 🎯 Features

- **📁 Data Upload** - Drag-and-drop CSV, JSON, or Parquet files
- **🔍 Auto-Analysis** - Automatic column type detection and data quality profiling
- **💬 AI Chat** - Conversational assistant to guide you through the ML pipeline
- **🎯 Smart Recommendations** - AI-powered model and preprocessing suggestions
- **📊 Diagnostics** - SHAP explanations, confusion matrices, and performance insights

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- MySQL Server (with user `root` and password configured)
- Node.js (optional, for development)

### Option 1: Local Development

1. **Clone and setup backend:**
```bash
cd backend
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

2. **Configure database:**
```bash
# Create MySQL database
mysql -u root -p
CREATE DATABASE aiforai;
CREATE DATABASE mlflow;
```

3. **Start backend:**
```bash
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

4. **Open frontend:**

Simply open `frontend/index.html` in your browser, or use a local server:
```bash
cd frontend
python -m http.server 3000
```

5. **Access the application:**
- Frontend: http://localhost:3000
- API Docs: http://localhost:8000/docs
- API: http://localhost:8000

### Option 2: Docker Compose

```bash
docker-compose up --build
```

Access:
- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- MLflow UI: http://localhost:5000

## 📦 Project Structure

```
AiForAi/
├── backend/
│   ├── app/
│   │   ├── api/routes/      # API endpoints
│   │   ├── core/            # Core services (analyzer, etc.)
│   │   ├── database/        # Database models
│   │   ├── services/        # Storage, MLflow services
│   │   └── main.py          # FastAPI application
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── index.html           # Landing page
│   ├── upload.html          # Dataset upload page
│   ├── datasets.html        # Datasets listing
│   ├── training.html        # Training (Phase 2)
│   ├── diagnostics.html     # Diagnostics (Phase 3)
│   ├── css/styles.css       # Custom styles
│   ├── js/app.js            # JavaScript application
│   └── Dockerfile
├── docker-compose.yml
└── README.md
```

## 🔧 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/upload/` | POST | Upload a dataset file |
| `/api/datasets/` | GET | List all datasets |
| `/api/datasets/{id}` | GET | Get dataset details |
| `/api/datasets/{id}/analysis` | GET | Get full analysis |
| `/api/datasets/{id}` | DELETE | Delete a dataset |
| `/ws/chat` | WebSocket | Real-time chat |

## 🤖 Supported Algorithms (Phase 2-3)

### Classification
- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier
- LightGBM Classifier
- CatBoost Classifier

### Regression
- Linear Regression
- Ridge / Lasso Regression
- Random Forest Regressor
- XGBoost Regressor

### Clustering
- KMeans
- DBSCAN
- Agglomerative Clustering

### NLP
- TF-IDF + Logistic Regression
- DistilBERT / BERT

### Time Series
- Prophet

### Anomaly Detection
- Isolation Forest

## 📋 Development Roadmap

- [x] **Phase 1**: Data Ingestion & Chat Entry
  - File upload (CSV, JSON, Parquet)
  - Auto dataset analysis
  - Basic chat widget
  
- [ ] **Phase 2**: Model Training & Recommendations
  - Problem type detection
  - Model registry (18 algorithms)
  - Preprocessing pipelines
  - Training with early stopping
  - MLflow integration

- [ ] **Phase 3**: Diagnostics & Iteration
  - SHAP explanations
  - Confusion matrix / ROC curves
  - Actionable suggestions
  - Experiment comparison

## 🛠️ Configuration

Edit `backend/.env` to configure:

```env
DATABASE_URL=mysql+pymysql://root:sonu%402006@localhost:3306/aiforai
MLFLOW_TRACKING_URI=http://localhost:5000
STORAGE_PATH=./storage
```

## 📄 License

MIT License - See LICENSE file for details.

---

**AI For AI** - Your ML Model Doctor 🩺
