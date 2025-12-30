import streamlit as st
import joblib
import pandas as pd
from model_utils import preprocess_text  # Import our cleaning logic

# 1. Page Configuration (Browser Tab Title)
st.set_page_config(
    page_title="EY R&D Classifier",
    page_icon="📊",
    layout="centered"
)

# 2. Load the Trained Model
# We use @st.cache_resource so the model loads only once, making the app faster.
@st.cache_resource
def load_model():
    try:
        model = joblib.load("rd_classifier_model.pkl")
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

pipeline = load_model()

# 3. Sidebar (For Context)
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/3/34/EY_logo_2019.svg/1200px-EY_logo_2019.svg.png", width=100)
    st.title("R&D Tax Assistant")
    st.info(
        """
        **How it works:**
        1. Paste a project description.
        2. The AI cleans the text (removes noise).
        3. The model scans for technical keywords.
        4. It assigns a "Qualifying" confidence score.
        """
    )

# 4. Main App Interface
st.title("🚀 R&D Credit Eligibility Classifier")
st.markdown("Use this tool to screen project descriptions for **Section 41 R&D Tax Credit** eligibility.")

# Input Box
user_input = st.text_area("Project Description:", height=150, placeholder="E.g., We developed a new algorithm to optimize database queries...")

if st.button("Analyze Project"):
    if user_input.strip() == "":
        st.warning("Please enter a description first.")
    else:
        # A. Preprocess the input (Critical Step!)
        clean_input = preprocess_text(user_input)
        
        # B. Get Prediction
        # The model expects a list/series, so we wrap the string in a list [ ]
        prediction = pipeline.predict([clean_input])[0]
        probability = pipeline.predict_proba([clean_input])[0]

        # C. Display Results
        st.divider()
        
        # Logic: label 1 is Qualifying, 0 is Non-Qualifying
        # probability[1] is the confidence that it IS qualifying
        confidence_score = probability[1]

        if prediction == 1:
            st.success("### ✅ Status: Qualifying Project")
            st.write(f"**Confidence Score:** {confidence_score:.2%}")
            st.write("This project likely meets the criteria for technical uncertainty and experimentation.")
        else:
            st.error("### ❌ Status: Non-Qualifying Project")
            st.write(f"**Confidence Score:** {confidence_score:.2%}")
            st.write("This project appears to be routine maintenance or aesthetic in nature.")

        # D. Show "Under the Hood" (Explainability)
        with st.expander("See How the AI Read This"):
            st.write(f"**Raw Input:** {user_input}")
            st.write(f"**Cleaned Input (What the model saw):** {clean_input}")