# 📊 Telecom Customer Churn Predictor

🚀 A **Machine Learning-powered Streamlit app** that predicts whether a telecom customer is likely to churn (leave the service) based on customer details like tenure, monthly charges, and contract information.

🔗 **Live Demo**: [Telecom Customer Churn Predictor](https://telecomcustomerchurnpredictor-byauro.streamlit.app/)

## 📌 Features
- ✅ Interactive **Streamlit web app** with user-friendly input forms
- ✅ Predicts **Churn (Yes/No)** using a trained **XGBoost model**
- ✅ Shows **prediction probability** (confidence of model)
- ✅ Clean UI for professional use
- ✅ Deployed on **Streamlit Cloud**

## 📂 Project Structure
Telecom_Customer_Churn_Predictor/
│
├── app.py # Streamlit app entry point
├── xgb_churn_model.pkl # Saved trained ML model
├── telecom_churn.csv # Dataset (if included for demo/training)
├── requirements.txt # Project dependencies
└── README.md # Project documentation

## ⚙️ Tech Stack
- **Python 3.9+**
- **Streamlit** – Web app framework
- **Pandas / NumPy** – Data preprocessing
- **Scikit-learn** – ML utilities
- **XGBoost** – Main predictive model
- **Matplotlib / Seaborn** – Data visualization

## 🚀 Deployment
The app is deployed on **Streamlit Cloud**. You can access it here: [https://telecomcustomerchurnpredictor-byauro.streamlit.app/](https://telecomcustomerchurnpredictor-byauro.streamlit.app/)

## 🖥️ Run Locally
If you want to run this project on your machine:

1. Clone the repo
```bash
git clone https://github.com/Aurodeepa2005/Telecom_Customer_Churn_Predictor.git
cd Telecom_Customer_Churn_Predictor
```
2. Install dependencies
```bash
pip install -r requirements.txt
```
3. Run Streamlit app
```bash
streamlit run app.py
```
## 📊 Model Details
- Model: **XGBoost Classifier**
- Optimized for **high recall** (reducing false negatives is crucial in churn prediction)
- Evaluated with metrics: **Precision, Recall, F1-score, Confusion Matrix**

## 🙌 Acknowledgments
- Dataset: **Kaggle - Telecom Churn Dataset**
- Built with ❤️ using **Streamlit** and **XGBoost**
