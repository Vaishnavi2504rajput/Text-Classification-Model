import nltk
import re
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix

from nltk.corpus import stopwords

# Download stopwords (first time only)
nltk.download('stopwords')

# -----------------------------
# 1. Load Dataset from File
# -----------------------------
texts = []
labels = []

with open("dataset.txt", "r", encoding="utf-8") as file:
    for line in file:
        if "|" in line:
            label, message = line.strip().split("|", 1)
            texts.append(message)
            labels.append(1 if label.lower() == "spam" else 0)

print("Dataset loaded:", len(texts), "samples")

# -----------------------------
# 2. Text Preprocessing
# -----------------------------
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

cleaned_texts = [clean_text(text) for text in texts]

# -----------------------------
# 3. Feature Extraction (TF-IDF)
# -----------------------------
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(cleaned_texts)
y = np.array(labels)

# -----------------------------
# 4. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -----------------------------
# 5. Model Training
# -----------------------------
model = MultinomialNB()
model.fit(X_train, y_train)

# -----------------------------
# 6. Model Evaluation
# -----------------------------
y_pred = model.predict(X_test)

print("\n----- Classification Report -----\n")
print(classification_report(y_test, y_pred))

# -----------------------------
# 7. Confusion Matrix (Non-Blocking)
# -----------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Ham', 'Spam'],
    yticklabels=['Ham', 'Spam']
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.show(block=False)   # 🔥 DOES NOT STOP PROGRAM

# -----------------------------
# 8. User Input Prediction (LOOP MODE)
# -----------------------------
print("\n--- Real-Time Spam Detection ---")

while True:
    user_input = input("Enter a message (or type 'exit' to quit): ")

    if user_input.lower() == "exit":
        print("Exiting program.")
        break

    cleaned_input = clean_text(user_input)
    input_vector = vectorizer.transform([cleaned_input])
    prediction = model.predict(input_vector)

    if prediction[0] == 1:
        print("Prediction: SPAM message\n")
    else:
        print("Prediction: NOT SPAM message\n")
