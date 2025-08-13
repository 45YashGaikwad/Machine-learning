import streamlit as st
import numpy as np
import joblib

# Load both trained models
try:
    rf_model = joblib.load('placement_model.pkl')
    lr_model = joblib.load('placement_regression_model.pkl')
    models_loaded = True
except FileNotFoundError:
    st.error("Model files not found. Please ensure both model files are present in this directory.")
    models_loaded = False
except Exception as e:
    st.error(f"Failed to load models: {e}")
    models_loaded = False

# Streamlit app title
st.title("Engineering Placement Prediction App")

# Add model selection dropdown
model_choice = st.selectbox(
    "Choose Prediction Model",
    ["Random Forest", "Logistic Regression"]
)

# Define options as per your notebook encoding
stream_options = ['Civil', 'Computer Science', 'Electrical', 'Electronics And Communication', 'Information Technology', 'Mechanical']
gender_options = ['Female', 'Male']

# Collect user input for all features
age = st.number_input("Age", min_value=17, max_value=30, value=21)
gender = st.selectbox("Gender", gender_options)
stream = st.selectbox("Stream", stream_options)
internships = st.number_input("Number of Internships", min_value=0, max_value=10, value=0)
cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=7.0, step=0.1)
hostel = st.selectbox("Hostel Resident?", ["No", "Yes"])
history_of_backlogs = st.selectbox("History Of Backlogs?", ["No", "Yes"])

# Encode categorical variables as in the notebook
stream_up = stream_options.index(stream)
gender_up = gender_options.index(gender)
hostel_val = 1 if hostel == "Yes" else 0
backlogs_val = 1 if history_of_backlogs == "Yes" else 0

# Prepare input data in the same order as model training
input_data = [
    age,
    internships,
    cgpa,
    hostel_val,
    backlogs_val,
    stream_up,
    gender_up
]

if st.button("Predict Placement"):
    if models_loaded:
        if model_choice == "Random Forest":
            model = rf_model
        else:
            model = lr_model

        prediction = model.predict([input_data])[0]
        if prediction == 1:
            st.success("🎉 Congratulations! The model predicts that you are likely to be placed!")
            
            # Determine salary range based on stream and CGPA (in LPA - Lakhs Per Annum)
            base_salary = {
                'Computer Science': (20, 25),
                'Information Technology': (18, 24),
                'Electronics And Communication': (16, 22),
                'Electrical': (15, 21),
                'Mechanical': (14, 20),
                'Civil': (12, 18)
            }
            
            salary_range = base_salary[stream]
            # Adjust salary based on CGPA and internships
            if cgpa >= 8.5:
                salary_range = (salary_range[0] + 2, salary_range[1] + 3)
            if internships >= 2:
                salary_range = (salary_range[0] + 1.5, salary_range[1] + 2)
                
            st.success(f"💰 Expected Package Range: {salary_range[0]:.1f} LPA - {salary_range[1]:.1f} LPA")
        else:
            st.warning("📚 The model predicts that you might need to work on improving your profile for placement.")
        
        # Add confidence score if your model supports probability predictions
        try:
            probability = model.predict_proba([input_data])[0][1]
            st.info(f"Confidence Score: {probability:.2%}")
        except:
            pass

# Add some helpful information at the bottom
st.markdown("---")
st.markdown("""
### Tips for Better Placement Chances:
- Maintain a good CGPA
- Try to complete internships
- Clear any backlogs
- Develop additional skills relevant to your stream
""")