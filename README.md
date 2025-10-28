# 🚗 Road Accident Risk Predictor - Interactive Quiz

An educational Streamlit dashboard that tests your ability to identify high-risk road scenarios using machine learning predictions and SHAP explanations.

## 🎯 Features

- **Comparative Quiz Format**: Compare two scenarios and predict which is riskier
- **SHAP Explanations**: Visual waterfall plots showing feature contributions
- **AI-Powered Feedback**: Natural language explanations from NVIDIA Nemotron Nano 12B
- **Real-Time Scoring**: Track your accuracy and learn from mistakes

## 🛠️ Technology Stack

- **Model**: LightGBM Gradient Boosting (CV RMSE: 0.056)
- **Explainability**: SHAP TreeExplainer
- **LLM**: NVIDIA Nemotron Nano 12B via OpenRouter (free tier)
- **Frontend**: Streamlit
- **Data**: Kaggle Playground Series S5E10 (Road Accident Risk)

## 📁 Project Structure

accident-risk-dashboard/
├── app.py # Main Streamlit application
├── utils/
│ ├── model_loader.py # Pipeline & SHAP loading (cached)
│ ├── prediction.py # Prediction + SHAP extraction
│ ├── llm_explanation.py # OpenRouter API integration
│ ├── quiz_data.py # Quiz scenario generation
│ └── visualization.py # SHAP plots & feature cards
├── data/
│ ├── sample_data.csv # Sample training data
│ └── quiz_scenarios.json # Pre-curated quiz questions (optional)
├── models/
│ ├── accident_risk_pipeline.joblib # Trained LightGBM pipeline
│ └── model_metadata.json # Model performance metrics
├── .streamlit/
│ └── secrets.toml # API keys (not committed)
├── requirements.txt # Python dependencies
└── README.md # This file


## 🚀 Local Setup

### 1. Clone the repository

git clone <your-repo-url>
cd accident-risk-dashboard


### 2. Create virtual environment

python -m venv .venv
source .venv/bin/activate # On Windows: .venv\Scripts\activate

### 3. Install dependencies

pip install -r requirements.txt 


### 4. Configure API Key

Create `.streamlit/secrets.toml`:

OPENROUTER_API_KEY = "sk-or-v1-your-key-here"

Get a free API key at: [https://openrouter.ai/keys](https://openrouter.ai/keys)

### 5. Ensure model files exist

Make sure these files are present:
- `models/accident_risk_pipeline.joblib` (trained pipeline)
- `models/model_metadata.json` (model specs)
- `data/sample_data.csv` (sample training data)

### 6. Run the app

streamlit run app.py

The app will open at `http://localhost:8501`

## ☁️ Deploy to Streamlit Community Cloud

### 1. Push to GitHub

git add .
git commit -m "Initial commit"
git push origin main

**Important**: Make sure `.streamlit/secrets.toml` is in `.gitignore` (don't commit API keys!)

### 2. Deploy on Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Click "New app"
3. Select your GitHub repository
4. Set main file path: `app.py`
5. Click "Advanced settings" → "Secrets"
6. Paste your secrets:

OPENROUTER_API_KEY = "sk-or-v1-your-key-here"
7. Click "Deploy"

### 3. Monitor deployment

The app will build and deploy automatically. Check logs for any errors.

## 📊 Model Training

The LightGBM model was trained on the Kaggle Playground Series S5E10 dataset.

**Training notebook**: `rar-competition-GP-copy.ipynb`

**Key training steps**:
1. Feature engineering (interactions, encoding)
2. 5-Fold Cross-Validation (RMSE: 0.0562)
3. Pipeline export with joblib

To retrain the model, run the training notebook and replace `models/accident_risk_pipeline.joblib`.

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📝 License

MIT License - see LICENSE file for details

## 🙏 Acknowledgments

- **Dataset**: Kaggle Playground Series S5E10
- **SHAP**: Lundberg & Lee (2017) - "A Unified Approach to Interpreting Model Predictions"
- **LLM**: NVIDIA Nemotron Nano 12B via OpenRouter
- **Methodology**: Chris Deotte's Kaggle competition strategies

## 📧 Contact

For questions or feedback, open an issue on GitHub.

---

**Built with ❤️ for educational purposes**
