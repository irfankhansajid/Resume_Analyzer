# ============================================
# TEST SCRIPT: Test ML Model with Your Resume
# ============================================

# Import necessary libraries
import pdfplumber  # For extracting text from PDF files
import pickle      # For loading the trained model
import sys

# ============================================
# STEP 1: LOAD YOUR RESUME PDF
# ============================================

# Try to extract text from your PDF resume
try:
    # Open the PDF file and extract all text
    with pdfplumber.open('IrfanKhanCV.pdf') as pdf:
        resume_text = ""
        # Loop through all pages in the PDF
        for page in pdf.pages:
            # Extract text from each page
            resume_text += page.extract_text() + " "
    
    print("✓ Resume PDF loaded successfully!")
    print(f"  Resume text length: {len(resume_text)} characters")
    
except FileNotFoundError:
    print("✗ Error: IrfanKhanCV.pdf not found in backend folder!")
    sys.exit(1)
except Exception as e:
    print(f"✗ Error reading PDF: {e}")
    sys.exit(1)

# ============================================
# STEP 2: LOAD THE TRAINED MODEL
# ============================================

try:
    # Open the model file and load the trained model
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    print("✓ Model loaded successfully!")
    
except FileNotFoundError:
    print("✗ Error: model.pkl not found! Please run train_model.py first.")
    sys.exit(1)
except Exception as e:
    print(f"✗ Error loading model: {e}")
    sys.exit(1)

# ============================================
# STEP 3: MAKE PREDICTION
# ============================================

try:
    # Use the model to predict the job role
    # The model expects a list/array of text, so we put resume_text in a list
    predicted_role = model.predict([resume_text])[0]
    
    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)
    print(f"Predicted Job Role: {predicted_role}")
    print("=" * 60)
    
except Exception as e:
    print(f"✗ Error making prediction: {e}")
    sys.exit(1)
