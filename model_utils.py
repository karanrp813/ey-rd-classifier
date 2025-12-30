import spacy
import pandas as pd

# Load the small English model we downloaded earlier
# efficient for simple cleaning tasks
nlp = spacy.load("en_core_web_sm")

def load_data(filepath):
    """
    Loads data from CSV and returns a pandas DataFrame.
    """
    try:
        df = pd.read_csv(filepath)
        print(f"Data loaded successfully. Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def preprocess_text(text):
    """
    Cleans text by:
    1. Lowercasing
    2. Removing stopwords (and, the, is) and punctuation
    3. Lemmatization (converting 'running' -> 'run')
    
    Why: This reduces noise. The model shouldn't focus on words like "the" 
    or "an", but rather on "algorithm", "testing", "uncertainty".
    """
    doc = nlp(text)
    
    # List comprehension to keep only alpha characters (no numbers/symbols) 
    # that are not stopwords.
    clean_tokens = [token.lemma_.lower() for token in doc if not token.is_stop and not token.is_punct]
    
    return " ".join(clean_tokens)

if __name__ == "__main__":
    # Test the logic immediately when running this script
    df = load_data("data/project_data.csv")
    if df is not None:
        # Apply cleaning to the first example to see the difference
        original = df.iloc[0]['description']
        cleaned = preprocess_text(original)
        
        print(f"\nOriginal: {original}")
        print(f"Cleaned:  {cleaned}")