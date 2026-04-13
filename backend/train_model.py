import pandas as pd
import pdfplumber
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# =========================
# 1. LOAD DATASET
# =========================
df = pd.read_csv('Resume.csv')

X = df['Resume_str']
y = df['Category']

print(f"Loaded {len(df)} resumes from dataset")
print(f"Job roles: {y.unique()}")


# =========================
# 2. SPLIT DATA
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# =========================
# 3. BUILD MODEL PIPELINE
# =========================
model = make_pipeline(
    TfidfVectorizer(
        max_features=3000,
        stop_words='english',
        ngram_range=(1, 2)
    ),
    MultinomialNB()
)


# =========================
# 4. TRAIN MODEL
# =========================
model.fit(X_train, y_train)

print("Model training completed!")


# =========================
# 5. EVALUATION
# =========================
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred) * 100

print(f"Training accuracy: {accuracy:.2f}%")


# =========================
# 6. SAVE MODEL
# =========================
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model saved to model.pkl")


# =========================
# 7. TEST WITH YOUR PDF
# =========================
print("\n" + "=" * 60)
print("TESTING WITH YOUR RESUME PDF")
print("=" * 60)

try:
    with pdfplumber.open('IrfanKhanCV.pdf') as pdf:
        resume_text = ""

        for page in pdf.pages:
            text = page.extract_text()
            if text:
                resume_text += text + " "

    if len(resume_text.strip()) == 0:
        raise Exception("No text extracted from PDF")

    # Clean text
    resume_text = resume_text.lower()
    resume_text = " ".join(resume_text.split())

    print(f"✓ PDF loaded successfully! ({len(resume_text)} characters)")

    print("\n--- Resume Preview ---")
    print(resume_text[:300])

    # Prediction
    predicted_role = model.predict([resume_text])[0]

    print("\n" + "=" * 60)
    print("YOUR JOB ROLE PREDICTION")
    print("=" * 60)
    print(f"Predicted Role: {predicted_role}")
    print("=" * 60)

except Exception as e:
    print(f"Error reading PDF or predicting: {e}")