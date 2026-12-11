# 🏙️ Hyderabad Rental Yield & Overpricing Detector

An end-to-end Machine Learning web application that predicts fair monthly apartment rent across Hyderabad localities and flags statistically overpriced or undervalued listings.

## 📊 Model Performance
* **Dataset:** 18,200+ cleaned Hyderabad rental listings (14,585 training samples)
* **Algorithm:** Random Forest Regressor (`n_estimators=100`)
* **Test RMSE:** ₹3,550.73
* **R² Score:** 0.773

## 🛠️ Tech Stack & Architecture
* **Data & ML:** Python, Pandas, NumPy, Scikit-Learn (`ColumnTransformer`, `Pipeline`)
* **Frontend:** Streamlit
* **Architecture:** Modular OOP design separating data ingestion/training (`src/pipeline.py`) from inference and Z-score anomaly detection (`src/predictor.py`).

## 🚀 How to Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Train the model pipeline:
   ```bash
   python src/pipeline.py
   ```
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
