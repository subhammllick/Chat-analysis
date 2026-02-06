# 🧠 Causal Chat Analysis Dashboard  
**Explainable AI for Escalation Detection in Conversations**

An interactive Streamlit dashboard that analyzes chat conversations, predicts escalation risk, and provides causal, explainable insights into why a conversation is likely to escalate. Designed for academic projects, AI demonstrations, and conversational intelligence use cases.

---

## 📌 Project Overview

Customer support chats often escalate due to unresolved intents, negative sentiment, and repeated user issues. This project applies **Explainable AI (XAI)** principles to conversational data to:

- Monitor escalation risk at each turn of a conversation  
- Identify high-risk moments  
- Explain the causal drivers behind escalation  
- Compare multiple machine learning models  
- Present insights in a client-friendly dashboard  

---

## ✨ Key Features

- 🧠 **Turn-level Escalation Risk Scoring**
- 📉 **Escalation Risk Trend Visualization**
- 💬 **Conversation Timeline with High-Risk Highlighting**
- 🧩 **Causal Explanation Generator**
- 📊 **Model Evaluation & Comparison Dashboard**
- 🏆 **Automatic Best Model Selection**
- 🔲 **Confusion Matrix Visualization (Demo)**
- 📈 **ROC Curve Plot (Demo)**
- 🎛️ **Interactive Sidebar Filters**
- 🧠 **Executive Summary for Business Users**

---

## 🗂️ Project Structure

```bash
causal-chat-analysis/
│
├── app.py                      # Main Streamlit application
├── data/
│   └── processed/
│       └── turn_level.parquet  # Preprocessed conversation data
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
└── .gitignore


⚙️ Installation & Setup
1️⃣ Clone the Repository
git clone https://github.com/your-username/causal-chat-analysis.git
cd causal-chat-analysis

2️⃣ (Optional) Create Virtual Environment
python -m venv venv
source venv/bin/activate    # macOS/Linux  
venv\Scripts\activate       # Windows

3️⃣ Install Dependencies
pip install -r requirements.txt

4️⃣ Run the Dashboard
streamlit run app.py

📦 Requirements

Create a requirements.txt file with:

streamlit
pandas
numpy
matplotlib
pyarrow

🧪 Model Evaluation Notes

⚠️ The current model evaluation metrics, confusion matrix, and ROC curve are demo visualizations.
These can be replaced with real trained ML model outputs when integrated with a training pipeline and real escalation labels.