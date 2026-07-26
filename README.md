# ⚖️ LexiClass AI – Legal Case Classification using Deep Learning (RNN, LSTM, GRU, BiLSTM & BiGRU)

A Deep Learning-based Legal Document Classification web application that predicts whether a legal case belongs to the **Civil ⚖️** or **Criminal 🚔** category using a trained **Gated Recurrent Unit (GRU)** neural network. The project compares multiple recurrent neural network architectures (**Simple RNN, LSTM, GRU, BiLSTM, and BiGRU**) to identify the best-performing model for legal text classification. The final application is built using **TensorFlow/Keras** and deployed with **Streamlit**.

---

# 📌 Project Overview

Legal professionals deal with thousands of legal documents every day. Manually categorizing legal cases is time-consuming and prone to human error.

**LexiClass AI** is an NLP-powered legal document classification system that automatically analyzes the textual description of a legal case and predicts whether it belongs to the **Civil** or **Criminal** category.

The project preprocesses legal text, converts it into numerical sequences using a trained tokenizer, applies sequence padding, and classifies the document using a Deep Learning model. Multiple architectures were implemented and compared, with the **GRU model achieving the best performance**.

---

# 🚀 Features

- Predicts whether a legal case is **Civil** or **Criminal**
- User-friendly Streamlit web application
- Comparison of multiple Deep Learning models
- Automatic legal text preprocessing
- Tokenization and sequence padding
- Real-time predictions
- Displays prediction confidence score
- Best model (GRU) selected based on performance

---

# 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- Streamlit
- NumPy
- Pandas
- Scikit-learn
- NLTK
- Pickle
- Matplotlib
- Seaborn

---

## 🧠 Deep Learning Architecture

```text
Legal Case Description
        │
        ▼
Text Cleaning
        ▼
Tokenization
        ▼
Padding
        ▼
Embedding Layer
        ▼
GRU Layer
        ▼
Dense Layer
        ▼
Sigmoid
        ▼
Civil / Criminal
```

---

# 📂 Project Structure

```text
LexiClass_AI/
│
├── app.py
├── best_gru_model.keras
├── tokenizer.pkl
├── requirements.txt
├── README.md
├── LexiClass_AI.ipynb
├── Simple_RNN.ipynb
├── LSTM.ipynb
├── GRU.ipynb
├── BiLSTM.ipynb
├── BiGRU.ipynb
├── Model_Comparison.ipynb
│
├── data/
│   ├── case_files_total.csv
│   └── legal_preprocessed.csv
│
└── models/
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/LexiClass_AI.git
```

Move into the project folder

```bash
cd LexiClass_AI
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the Streamlit application

```bash
streamlit run app.py
```

---

# 💻 How It Works

1. User enters a legal case description.
2. The text is cleaned and preprocessed.
3. The trained tokenizer converts the text into numerical tokens.
4. The sequence is padded to the required length.
5. The GRU model predicts the legal case category.
6. The application displays:
   - **Civil ⚖️**
   - **Criminal 🚔**
   - Prediction confidence score

---

# 📊 Dataset

- **Dataset:** Indian Legal Documents Classification Dataset
- **Domain:** Legal NLP
- **Classes:** Civil, Criminal
- **Task:** Binary Text Classification
- **Total Records:** 33,648 legal cases (after preprocessing)

---

# 📈 Models Implemented

- Simple RNN
- LSTM
- GRU ⭐ (Best Performing Model)
- Bidirectional LSTM
- Bidirectional GRU

---

# 🏆 Best Model

After comparing all recurrent neural network architectures, the **GRU model** achieved the best overall performance for legal case classification and was selected for deployment.

---

# 🎯 Applications

- Legal document classification
- Court case management systems
- Digital judiciary solutions
- Legal research assistance
- Law firm document organization
- AI-powered legal support systems
- E-Governance platforms

---

# 📷 Streamlit Interface

The application provides a clean and interactive web interface where users can:

- Enter a legal case description
- Click **Predict**
- Instantly receive:
  - Civil ⚖️ or Criminal 🚔 prediction
  - Prediction confidence score

---

# 🔮 Future Enhancements

- Multi-class legal case classification
- Legal judgment outcome prediction
- Explainable AI using LIME/SHAP
- Attention-based BiGRU/BiLSTM models
- BERT/Legal-BERT integration
- Automatic legal document summarization
- Legal chatbot integration
- Multilingual legal document classification

---

# 👩‍💻 Author

**Manisharaj K**

MCA | Data Science & AI Enthusiast

### Skills

- Python
- Machine Learning
- Deep Learning
- Natural Language Processing (NLP)
- Computer Vision
- SQL
- Power BI
- Streamlit

---

# ⭐ If you found this project helpful, consider giving it a Star!