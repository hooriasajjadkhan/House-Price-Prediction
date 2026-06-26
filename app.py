import streamlit as st
import pandas as pd
import joblib

# ==========================
# PAGE CONFIG
# ==========================

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# ==========================
# CUSTOM CSS
# ==========================

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.big-title{
    font-size:45px;
    font-weight:bold;
    color:#0E76A8;
}

.sub-title{
    font-size:18px;
    color:gray;
}

.prediction-box{
    background:#0E76A8;
    padding:25px;
    border-radius:15px;
    text-align:center;
    color:white;
    font-size:32px;
    font-weight:bold;
}

.small-text{
    font-size:18px;
    color:white;
}

</style>
""", unsafe_allow_html=True)

# ==========================
# LOAD MODEL
# ==========================

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# ==========================
# HEADER
# ==========================

st.markdown('<p class="big-title">🏠 House Price Prediction</p>', unsafe_allow_html=True)

st.markdown(
'<p class="sub-title">Predict California house prices using Machine Learning and Linear Regression.</p>',
unsafe_allow_html=True)

st.divider()

# ==========================
# SIDEBAR
# ==========================

st.sidebar.header("Enter House Details")

longitude = st.sidebar.number_input("Longitude", value=-122.23)
latitude = st.sidebar.number_input("Latitude", value=37.88)
housing_median_age = st.sidebar.number_input("Housing Median Age", value=25)
total_rooms = st.sidebar.number_input("Total Rooms", value=2000)
total_bedrooms = st.sidebar.number_input("Total Bedrooms", value=400)
population = st.sidebar.number_input("Population", value=1000)
households = st.sidebar.number_input("Households", value=350)
median_income = st.sidebar.number_input("Median Income", value=4.5)

ocean = st.sidebar.selectbox(
    "Ocean Proximity",
    (
        "<1H OCEAN",
        "INLAND",
        "ISLAND",
        "NEAR BAY",
        "NEAR OCEAN"
    )
)

# ==========================
# ENCODE CATEGORY
# ==========================

inland = 0
island = 0
near_bay = 0
near_ocean = 0

if ocean == "INLAND":
    inland = 1

elif ocean == "ISLAND":
    island = 1

elif ocean == "NEAR BAY":
    near_bay = 1

elif ocean == "NEAR OCEAN":
    near_ocean = 1

# ==========================
# DATAFRAME
# ==========================

input_data = pd.DataFrame({

    "longitude":[longitude],
    "latitude":[latitude],
    "housing_median_age":[housing_median_age],
    "total_rooms":[total_rooms],
    "total_bedrooms":[total_bedrooms],
    "population":[population],
    "households":[households],
    "median_income":[median_income],
    "ocean_proximity_INLAND":[inland],
    "ocean_proximity_ISLAND":[island],
    "ocean_proximity_NEAR BAY":[near_bay],
    "ocean_proximity_NEAR OCEAN":[near_ocean]

})

scaled_data = scaler.transform(input_data)

# ==========================
# BUTTON
# ==========================

st.write("")

if st.button("🔍 Predict House Price", use_container_width=True):

    prediction = model.predict(scaled_data)

    st.markdown(
        f"""
        <div class="prediction-box">

        Estimated House Price

        <br><br>

        💰 ${prediction[0]:,.2f}

        </div>
        """,
        unsafe_allow_html=True
    )

# ==========================
# INFO
# ==========================

st.write("")
st.write("")

col1,col2,col3 = st.columns(3)

with col1:
    st.info("📊 Model: Linear Regression")

with col2:
    st.success("🤖 Machine Learning Powered")

with col3:
    st.warning("📍 California Housing Dataset")

st.divider()

st.subheader("About This Project")

st.write("""
This application predicts California house prices based on different housing features.

### Features Used

- Longitude
- Latitude
- Housing Median Age
- Total Rooms
- Total Bedrooms
- Population
- Households
- Median Income
- Ocean Proximity

Built using:

- Python
- Streamlit
- Scikit-Learn
- Pandas
- Joblib
""")