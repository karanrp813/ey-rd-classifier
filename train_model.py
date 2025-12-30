import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Import our custom cleaning function
from model_utils import preprocess_text

def train():
    # 1. Load Data
    print("⏳ Loading data...")
    df = pd.read_csv("data/project_data.csv")
    
    # 2. Preprocess Data
    # We apply the cleaning function to the whole 'description' column
    print("🧹 Cleaning text...")
    df['clean_text'] = df['description'].apply(preprocess_text)
    
    # 3. Split Data (Standard Industry Practice)
    # We hide 20% of data to test the model later. This prevents "overfitting" 
    # (memorizing the answers).
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_text'], 
        df['label'], 
        test_size=0.2, 
        random_state=42
    )
    
    # 4. Build the Pipeline
    # A Pipeline bundles the math (Vectorization) and the logic (Classifier)
    # into a single object. This is crucial for deployment.
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('classifier', LogisticRegression())
    ])
    
    # 5. Train the Model
    print("🧠 Training model...")
    pipeline.fit(X_train, y_train)
    
    # 6. Evaluate
    predictions = pipeline.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    print(f"✅ Model Accuracy: {acc * 100:.2f}%")
    print("\nDetailed Report:\n", classification_report(y_test, predictions))
    
    # 7. Save the Model
    # We 'pickle' the model to a file so the website can load it later 
    # without retraining.
    joblib.dump(pipeline, "rd_classifier_model.pkl")
    print("💾 Model saved to 'rd_classifier_model.pkl'")

if __name__ == "__main__":
    train()