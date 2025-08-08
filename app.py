import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import xgboost as xgb
import joblib
import json
import plotly.graph_objects as go
from datetime import timedelta

# --- Page Configuration ---
st.set_page_config(
    page_title="Lassa Fever Forecast 🇳🇬",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Load Artifacts (Cached for Performance) ---
@st.cache_resource
def load_artifacts():
    """Loads all necessary artifacts for prediction."""
    try:
        lstm_model = tf.keras.models.load_model('artifacts/lstm_model.h5')
        xgboost_model = xgb.XGBRegressor()
        xgboost_model.load_model('artifacts/xgboost_model.json')
        scaler_x = joblib.load('artifacts/scaler_x.pkl')
        scaler_y = joblib.load('artifacts/scaler_y.pkl')
        with open('artifacts/features.json', 'r') as f:
            features = json.load(f)
        return lstm_model, xgboost_model, scaler_x, scaler_y, features
    except FileNotFoundError:
        st.error("Artifacts not found. Please run the training scripts first to generate them.")
        st.stop()

lstm_model, xgboost_model, scaler_x, scaler_y, features = load_artifacts()

@st.cache_data
def load_data():
    """Loads and prepares the historical data."""
    df = pd.read_csv('/Users/abdulmateen/tensorflow-test/mlproject/segmentation/Lassa_Fever_Model_Ready_By_LGA.csv', parse_dates=['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    return df

df_hist = load_data()
last_data_point = pd.read_csv('artifacts/last_data_point.csv', parse_dates=['Date'])

# --- Helper Function for Future Prediction ---
def generate_future_features(last_known_data, days_to_predict, last_prediction):
    """
    Generates a feature set for the next day.
    This is a simplified approach; a more complex model might be needed for other features.
    """
    next_day_data = last_known_data.copy()
    
    # Update lagged features with the last known prediction
    # This is the core of the iterative forecasting
    lag_cols = [col for col in features if 'lag' in col]
    for col in lag_cols:
        # For simplicity, we'll use the last prediction for all lags.
        # A more advanced version could shift values properly.
        next_day_data[col] = last_prediction
        
    # For other features (e.g., weather), we'll forward-fill the last known value
    # In a real-world scenario, you would use actual weather forecasts here.
    
    return next_day_data[features]


# --- UI Elements ---
st.title("Lassa Fever Outbreak Forecast 🦟")
st.markdown("An interactive tool to predict future confirmed cases of Lassa fever using machine learning models.")

st.sidebar.header("Prediction Controls")
model_choice = st.sidebar.radio(
    "🤖 Select a Model",
    ("LSTM (Deep Learning)", "XGBoost (Gradient Boosting)"),
    captions=["Neural network for time-series.", "Fast and powerful tree-based model."]
)

days_to_predict = st.sidebar.slider(
    "🗓️ Days to Forecast",
    min_value=7,
    max_value=90,
    value=30,
    step=7,
    help="Select how many days into the future you want to predict."
)

predict_button = st.sidebar.button("🔮 Generate Forecast", type="primary")

# --- Main Page Display ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Historical Confirmed Cases")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_hist['Date'], y=df_hist['Confirmed_Cases'], mode='lines', name='Historical Cases', line=dict(color='#1f77b4')))
    fig.update_layout(
        title="Historical Lassa Fever Cases",
        xaxis_title="Date",
        yaxis_title="Confirmed Cases",
        template="plotly_white"
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Model Information")
    st.info(f"**Selected Model:** `{model_choice.split(' ')[0]}`")
    st.metric(label="Total Historical Data Points", value=f"{len(df_hist)}")
    st.metric(label="Number of Features Used", value=f"{len(features)}")
    st.markdown("---")
    st.markdown("The model uses historical case data, lagged values, and other relevant features to make predictions. The future forecast is generated iteratively.")

# --- Prediction Logic ---
if predict_button:
    with st.spinner(f"Forecasting {days_to_predict} days with {model_choice.split(' ')[0]}... Please wait."):
        
        future_predictions = []
        current_data_point = last_data_point.copy()
        last_pred_value = current_data_point['Confirmed_Cases'].iloc[0]

        for _ in range(days_to_predict):
            # 1. Generate features for the next step
            next_features = generate_future_features(current_data_point, days_to_predict, last_pred_value)
            
            # 2. Scale the features
            scaled_features = scaler_x.transform(next_features)
            
            # 3. Predict based on the chosen model
            if model_choice.startswith("LSTM"):
                reshaped_features = np.reshape(scaled_features, (1, 1, scaled_features.shape[1]))
                prediction_scaled = lstm_model.predict(reshaped_features, verbose=0)
            else: # XGBoost
                prediction_scaled = xgboost_model.predict(scaled_features).reshape(1, 1)

            # 4. Inverse transform the prediction to get the actual value
            prediction_actual = scaler_y.inverse_transform(prediction_scaled)[0][0]
            
            # Ensure prediction is non-negative
            prediction_actual = max(0, prediction_actual)
            future_predictions.append(prediction_actual)
            
            # 5. Update the last prediction and data point for the next iteration
            last_pred_value = prediction_actual
            current_data_point['Date'] += timedelta(days=1)
            # We update the 'Confirmed_Cases' to reflect the new prediction for the next lag calculation
            current_data_point['Confirmed_Cases'] = prediction_actual

        # Create a DataFrame for the forecast
        last_date = last_data_point['Date'].iloc[0]
        future_dates = [last_date + timedelta(days=i) for i in range(1, days_to_predict + 1)]
        df_forecast = pd.DataFrame({'Date': future_dates, 'Predicted_Cases': future_predictions})

        # --- Display Forecast Results ---
        st.subheader(f"🔮 Forecast for the Next {days_to_predict} Days")
        
        # Update the plot with the forecast
        fig.add_trace(go.Scatter(
            x=df_forecast['Date'], 
            y=df_forecast['Predicted_Cases'], 
            mode='lines', 
            name='Forecasted Cases', 
            line=dict(color='#ff7f0e', dash='dash')
        ))
        fig.update_layout(title=f"Lassa Fever Forecast vs. Historical Data")
        
        # Re-display the updated chart in the main area
        st.plotly_chart(fig, use_container_width=True)
        
        st.write("#### Forecasted Data Table")
        st.dataframe(df_forecast.style.format({"Predicted_Cases": "{:.2f}"}), use_container_width=True)

