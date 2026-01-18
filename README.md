# TEXT CLASSIFICATION MODEL - Spam Detection System - Week 2

## 📄 Description
This project is a Machine Learning-based Text Classification System designed to classify messages as either **Spam** or **Not Spam (Ham)**. It uses Natural Language Processing (NLP) techniques and a Naive Bayes classifier trained on a labeled dataset.

The system allows real-time user input and predicts whether the entered message is spam or legitimate.

## 🚀 Features
- Text preprocessing using NLTK
- TF-IDF vectorization for feature extraction
- Machine Learning model using Multinomial Naive Bayes
- Performance evaluation using:
  - Precision
  - Recall
  - F1-score
  - Confusion Matrix Visualization
- Real-time message classification through terminal input

## 🛠 Tech Stack
- Python
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- VS Code

## 📂 Project Structure
TEXT-CLASSIFICATION-MODEL
│
├── spam_classifier.py
├── dataset.txt
└── README.md

## 📊 Dataset Format
Each line in the dataset follows this format:
spam|Win a free iPhone now
ham|Meeting scheduled at 10 AM

## ▶ How to Run the Project

### Step 1: Install Dependencies
pip install nltk scikit-learn matplotlib seaborn

### Step 2: Run the Code
python spam_classifier.py

### Step 3: Enter Messages
Type any message and the model will classify it as:
- SPAM
- NOT SPAM

Type `exit` to stop the program.

