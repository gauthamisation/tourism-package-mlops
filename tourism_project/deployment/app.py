"""
Wellness Tourism Package - Purchase Prediction App
Streamlit Community Cloud runs this file straight from the GitHub repo.
It loads the model that the GitHub Actions pipeline committed to
tourism_project/deployment/, collects customer details, puts them in a
one-row DataFrame and shows the predicted purchase probability.
"""
import os

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Wellness Package Predictor", page_icon="🧘", layout="wide")

# The model sits next to this file in the repo (committed by the pipeline)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_tourism_model_v1.joblib")


@st.cache_resource
def load_model():
    """Load the trained pipeline once and cache it across reruns."""
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("🧘 Wellness Tourism Package: Purchase Prediction")
st.markdown(
    "Enter a customer's profile and sales-interaction details to estimate "
    "whether they are likely to buy the **Wellness Tourism Package** "
    "*before* the sales team contacts them."
)

# ---- Collect user inputs -------------------------------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Customer profile")
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital status", ["Married", "Single", "Unmarried", "Divorced"])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    monthly_income = st.number_input("Monthly income", min_value=0.0, value=23000.0, step=500.0)

with col2:
    st.subheader("Travel profile")
    city_tier = st.selectbox("City tier", [1, 2, 3])
    num_person = st.number_input("Number of persons visiting", min_value=1, max_value=10, value=3)
    num_children = st.number_input("Children (under 5) visiting", min_value=0, max_value=5, value=1)
    property_star = st.selectbox("Preferred property star", [3, 4, 5])
    num_trips = st.number_input("Trips per year", min_value=0, max_value=30, value=3)
    passport = st.selectbox("Holds a valid passport?", ["Yes", "No"])
    own_car = st.selectbox("Owns a car?", ["Yes", "No"])

with col3:
    st.subheader("Sales interaction")
    type_of_contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
    product_pitched = st.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    duration_pitch = st.number_input("Duration of pitch (minutes)", min_value=0, max_value=180, value=15)
    num_followups = st.number_input("Number of follow-ups", min_value=0, max_value=10, value=4)
    pitch_score = st.slider("Pitch satisfaction score", 1, 5, 3)

# ---- Save the inputs into a DataFrame (same columns as training) -------
input_df = pd.DataFrame([{
    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration_pitch,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": num_person,
    "NumberOfFollowups": num_followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": property_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": num_trips,
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": pitch_score,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": num_children,
    "Designation": designation,
    "MonthlyIncome": monthly_income,
}])

with st.expander("Input data sent to the model"):
    st.dataframe(input_df, use_container_width=True)

# ---- Predict -------------------------------------------------------------
if st.button("Predict purchase likelihood", type="primary"):
    prob = float(model.predict_proba(input_df)[0, 1])
    if prob >= 0.5:
        st.success(f"✅ Likely to BUY the Wellness package (probability {prob:.1%}). Prioritise this customer.")
    else:
        st.warning(f"❌ Unlikely to buy (probability {prob:.1%}). Lower priority for outreach.")
    st.progress(prob)
