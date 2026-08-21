import streamlit as st
import pandas as pd
import pickle


st.set_page_config(
    page_title="Food Delivery Time Predictor",
    page_icon="🍔",
    layout="wide"
)


# LOAD MODEL AND LABEL ENCODERS
@st.cache_resource
def load_model():
    with open("best_rf_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("label_encoders.pkl", "rb") as file:
        label_encoders = pickle.load(file)

    return model, label_encoders


try:
    model, label_encoders = load_model()
except Exception as e:
    st.error("Error loading model files.")
    st.write(e)
    st.stop()


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------

st.title("🍔 Food Delivery Time Predictor")

st.markdown(
    """
    ### Predict your food delivery time
    Enter the order details below to estimate the expected delivery time in minutes.
    """
)

st.divider()


# ---------------------------------------------------------
# INPUT SECTION
# ---------------------------------------------------------

st.subheader("📦 Order Details")

col1, col2 = st.columns(2)


# ---------------------------------------------------------
# COLUMN 1
# ---------------------------------------------------------

with col1:

    distance = st.number_input(
        "📍 Distance (km)",
        min_value=0.1,
        max_value=50.0,
        value=5.0,
        step=0.1
    )

    weather = st.selectbox(
        "🌦️ Weather",
        options=label_encoders["Weather"].classes_
    )

    traffic = st.selectbox(
        "🚦 Traffic Level",
        options=label_encoders["Traffic_Level"].classes_
    )

    time_of_day = st.selectbox(
        "🕐 Time of Day",
        options=label_encoders["Time_of_Day"].classes_
    )


# ---------------------------------------------------------
# COLUMN 2
# ---------------------------------------------------------

with col2:

    vehicle = st.selectbox(
        "🛵 Vehicle Type",
        options=label_encoders["Vehicle_Type"].classes_
    )

    preparation_time = st.number_input(
        "👨‍🍳 Preparation Time (minutes)",
        min_value=1,
        max_value=120,
        value=20,
        step=1
    )

    courier_experience = st.number_input(
        "🧑‍💼 Courier Experience (years)",
        min_value=0.0,
        max_value=30.0,
        value=2.0,
        step=0.5
    )


st.divider()


# ---------------------------------------------------------
# PREDICTION BUTTON
# ---------------------------------------------------------

predict_button = st.button(
    "🚀 Predict Delivery Time",
    use_container_width=True
)


# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------

if predict_button:

    try:

        # Encode categorical variables using saved encoders
        weather_encoded = label_encoders["Weather"].transform([weather])[0]

        traffic_encoded = label_encoders["Traffic_Level"].transform([traffic])[0]

        time_encoded = label_encoders["Time_of_Day"].transform([time_of_day])[0]

        vehicle_encoded = label_encoders["Vehicle_Type"].transform([vehicle])[0]


        # Create input DataFrame
        input_data = pd.DataFrame({
            "Distance_km": [distance],
            "Weather": [weather_encoded],
            "Traffic_Level": [traffic_encoded],
            "Time_of_Day": [time_encoded],
            "Vehicle_Type": [vehicle_encoded],
            "Preparation_Time_min": [preparation_time],
            "Courier_Experience_yrs": [courier_experience]
        })


        # Make prediction
        prediction = model.predict(input_data)[0]

        # Round prediction
        prediction = round(prediction, 2)


        # -------------------------------------------------
        # RESULT
        # -------------------------------------------------

        st.success("Prediction completed successfully!")

        st.subheader("⏱️ Estimated Delivery Time")

        result_col1, result_col2, result_col3 = st.columns(3)

        with result_col1:
            st.metric(
                "Estimated Time",
                f"{prediction} min"
            )

        with result_col2:
            st.metric(
                "Distance",
                f"{distance} km"
            )

        with result_col3:
            st.metric(
                "Preparation Time",
                f"{preparation_time} min"
            )


        # -------------------------------------------------
        # DELIVERY MESSAGE
        # -------------------------------------------------

        if prediction <= 30:

            st.info(
                "🟢 Your food is expected to arrive relatively quickly."
            )

        elif prediction <= 60:

            st.warning(
                "🟡 Your food is expected to arrive within a moderate time."
            )

        else:

            st.error(
                "🔴 The estimated delivery time is relatively high."
            )


        # -------------------------------------------------
        # INPUT SUMMARY
        # -------------------------------------------------

        with st.expander("🔍 View Order Details"):

            st.write(f"**Distance:** {distance} km")
            st.write(f"**Weather:** {weather}")
            st.write(f"**Traffic Level:** {traffic}")
            st.write(f"**Time of Day:** {time_of_day}")
            st.write(f"**Vehicle Type:** {vehicle}")
            st.write(
                f"**Preparation Time:** {preparation_time} minutes"
            )
            st.write(
                f"**Courier Experience:** {courier_experience} years"
            )


    except Exception as e:

        st.error("Something went wrong while making the prediction.")

        st.exception(e)


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "Food Delivery Time Prediction | Random Forest Regression"
)


