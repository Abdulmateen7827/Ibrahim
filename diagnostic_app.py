#!/usr/bin/env python3
"""
Diagnostic version of the app to investigate prediction issues
"""

import streamlit as st
import pandas as pd
import numpy as np
import lightgbm as lgb
import os
import datetime

# ==============================================================================
# --- App Configuration ---
# ==============================================================================
st.set_page_config(
    page_title="Lassa Fever Case Forecaster - DIAGNOSTIC",
    page_icon="🦟",
    layout="wide"
)

st.title('🦟 Lassa Fever Weekly Case Forecaster - DIAGNOSTIC MODE')
st.markdown("This diagnostic version will help identify why predictions are always the same.")

# ==============================================================================
# --- 1. CONFIGURATION: File Paths and LGA List ---
# ==============================================================================
main_cases_filepath = 'Lassa_cases(2017-2020).csv'
features_base_dir = 'Clean Dataset/'
lgas_list = ['Akoko South West', 'Akure North', 'Akure South', 'Owo']

# ==============================================================================
# --- 2. Data Loading and Caching ---
# ==============================================================================
@st.cache_data
def load_all_data(cases_path, features_dir, lgas):
    """
    Loads, processes, and merges all historical data.
    """
    # --- Helper function to load individual features ---
    def load_and_standardize_feature(feature_name, original_col_name, base_dir, lgas_to_load):
        all_lga_dfs = []
        for lga in lgas_to_load:
            file_path = os.path.join(base_dir, feature_name, f'{lga}.csv')
            try:
                df = pd.read_csv(file_path)
                # Handle the case where 'Data' column might not exist
                if 'Data' in df.columns:
                    df.rename(columns={'Data': 'Date'}, inplace=True)
                df.rename(columns={original_col_name: feature_name}, inplace=True)
                df['LGA'] = lga
                all_lga_dfs.append(df)
            except (FileNotFoundError, KeyError) as e:
                st.warning(f"Warning: Could not find or process {file_path}. Error: {str(e)}. Skipping.")
                continue
        if not all_lga_dfs:
            return None
        combined_df = pd.concat(all_lga_dfs, ignore_index=True)
        # Handle date parsing more robustly for different date formats
        combined_df['Date'] = pd.to_datetime(
            combined_df['Date'], 
            errors='coerce', 
            dayfirst=True,
            format='mixed'
        )
        return combined_df

    # --- Load main cases and features ---
    try:
        lassa_cases_df = pd.read_csv(cases_path)
        # Handle date parsing more robustly for the main cases file
        lassa_cases_df['Date'] = pd.to_datetime(
            lassa_cases_df['Date'], 
            errors='coerce', 
            dayfirst=True,
            format='mixed'
        )
        
        # Filter for target LGAs only
        lassa_cases_df = lassa_cases_df[lassa_cases_df['LGA'].isin(lgas)]
        
        # Filter for the period where we have environmental data (2017-2020)
        lassa_cases_df = lassa_cases_df[
            (lassa_cases_df['Date'] >= '2017-01-01') & 
            (lassa_cases_df['Date'] <= '2020-12-31')
        ]
        
    except FileNotFoundError:
        st.error(f"Fatal Error: Main cases file not found at '{cases_path}'. Please check the file path.")
        return None

    air_temp_df = load_and_standardize_feature('air_temp', 'temp(F)', features_dir, lgas)
    precipitation_df = load_and_standardize_feature('precipitation', 'Precipitation', features_dir, lgas)
    humidity_df = load_and_standardize_feature('relative_humidity', 'Relative_Humidity', features_dir, lgas)

    if air_temp_df is None or precipitation_df is None or humidity_df is None:
        st.error("Fatal Error: Could not load one or more feature datasets. The application cannot proceed.")
        return None

    # --- Merge and preprocess data ---
    features_df = pd.merge(air_temp_df, precipitation_df, on=['Date', 'LGA'], how='outer')
    features_df = pd.merge(features_df, humidity_df, on=['Date', 'LGA'], how='outer')

    # Resample to weekly data, but be more flexible with the end day
    features_weekly = features_df.set_index('Date').groupby('LGA').resample('W').agg({
        'air_temp': 'mean',
        'precipitation': 'sum',
        'relative_humidity': 'mean'
    }).reset_index()

    # Smart merging by finding closest dates within a week tolerance
    def find_closest_weekly_match(cases_date, features_dates, tolerance_days=3):
        """Find the closest feature date within tolerance days of the cases date"""
        for feature_date in features_dates:
            if abs((cases_date - feature_date).days) <= tolerance_days:
                return feature_date
        return None
    
    # Create a mapping of cases dates to closest feature dates
    cases_dates = lassa_cases_df['Date'].unique()
    features_dates = features_weekly['Date'].unique()
    
    date_mapping = {}
    for cases_date in cases_dates:
        closest_feature_date = find_closest_weekly_match(cases_date, features_dates)
        if closest_feature_date:
            date_mapping[cases_date] = closest_feature_date
    
    if len(date_mapping) == 0:
        st.error("No date matches found between cases and environmental data. Check your data files.")
        return None
    
    # Create aligned cases data
    lassa_cases_aligned = lassa_cases_df.copy()
    lassa_cases_aligned['Date_aligned'] = lassa_cases_aligned['Date'].map(date_mapping)
    lassa_cases_aligned = lassa_cases_aligned.dropna(subset=['Date_aligned'])
    
    # Merge using aligned dates
    merged_df = pd.merge(
        lassa_cases_aligned,
        features_weekly,
        left_on=['Date_aligned', 'LGA'],
        right_on=['Date', 'LGA'],
        how='inner'
    )
    
    # Clean up the merged data
    merged_df = merged_df.drop(columns=['Date_aligned'])
    merged_df.rename(columns={'Date_x': 'Date'}, inplace=True)

    merged_df.rename(columns={'value': 'cases'}, inplace=True)
    merged_df = merged_df[['Date', 'LGA', 'Year', 'Week', 'cases', 'air_temp', 'precipitation', 'relative_humidity']]
    merged_df.dropna(subset=['cases', 'air_temp', 'precipitation', 'relative_humidity'], inplace=True)
    
    return merged_df.sort_values(by=['LGA', 'Date']).reset_index(drop=True)

# --- Load data and handle potential errors ---
historical_data = load_all_data(main_cases_filepath, features_base_dir, lgas_list)

if historical_data is None:
    st.stop()

# Display data info
st.subheader("Data Loading Results")
st.write(f"Historical data shape: {historical_data.shape}")
st.write(f"Date range: {historical_data['Date'].min()} to {historical_data['Date'].max()}")
st.write(f"LGAs: {historical_data['LGA'].unique()}")

# Show data distribution
st.subheader("Data Distribution")
col1, col2, col3 = st.columns(3)

with col1:
    st.write("**Cases Distribution:**")
    st.write(f"Min: {historical_data['cases'].min():.2f}")
    st.write(f"Max: {historical_data['cases'].max():.2f}")
    st.write(f"Mean: {historical_data['cases'].mean():.2f}")
    st.write(f"Std: {historical_data['cases'].std():.2f}")

with col2:
    st.write("**Temperature Distribution:**")
    st.write(f"Min: {historical_data['air_temp'].min():.2f}")
    st.write(f"Max: {historical_data['air_temp'].max():.2f}")
    st.write(f"Mean: {historical_data['air_temp'].mean():.2f}")
    st.write(f"Std: {historical_data['air_temp'].std():.2f}")

with col3:
    st.write("**Precipitation Distribution:**")
    st.write(f"Min: {historical_data['precipitation'].min():.2f}")
    st.write(f"Max: {historical_data['precipitation'].max():.2f}")
    st.write(f"Mean: {historical_data['precipitation'].mean():.2f}")
    st.write(f"Std: {historical_data['precipitation'].std():.2f}")

# ==============================================================================
# --- 3. Feature Engineering Function ---
# ==============================================================================
def create_features(df):
    """
    Engineers advanced features from the dataframe.
    """
    df = df.copy()
    
    st.write(f"Starting feature engineering with {len(df)} rows")
    
    # --- Create lags ---
    # Use smaller lags to avoid too many NaN values
    for lag in [1, 2, 3, 4]:
        for col in ['air_temp', 'precipitation', 'relative_humidity', 'cases']:
            if col in df.columns:
                df[f'{col}_lag_{lag}'] = df.groupby('LGA')[col].shift(lag)

    # --- Create rolling window features ---
    # Use smaller windows to avoid too many NaN values
    for window in [2, 4]:
        for col in ['air_temp', 'relative_humidity']:
            if col in df.columns:
                df[f'{col}_rolling_mean_{window}w'] = df.groupby('LGA')[col].transform(
                    lambda x: x.shift(1).rolling(window=window, min_periods=1).mean()
                )
        if 'precipitation' in df.columns:
            df[f'precipitation_rolling_sum_{window}w'] = df.groupby('LGA')['precipitation'].transform(
                lambda x: x.shift(1).rolling(window=window, min_periods=1).sum()
            )

    # --- Create cyclical time features ---
    df['month'] = df['Date'].dt.month
    df['week_of_year'] = df['Date'].dt.isocalendar().week.astype(int)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['week_sin'] = np.sin(2 * np.pi * df['week_of_year'] / 52)
    df['week_cos'] = np.cos(2 * np.pi * df['week_of_year'] / 52)

    st.write(f"After feature engineering: {len(df)} rows")
    
    return df

# ==============================================================================
# --- 4. Model Training with Diagnostics ---
# ==============================================================================
@st.cache_resource
def train_model_with_diagnostics(df):
    """
    Applies feature engineering and trains the LightGBM model with detailed diagnostics.
    """
    df_featured = create_features(df)
    
    # Debug: Check data before dropping NaN
    st.write(f"Data shape after feature engineering: {df_featured.shape}")
    st.write(f"NaN counts: {df_featured.isnull().sum().sum()}")
    
    df_featured.dropna(inplace=True)
    
    # Debug: Check data after dropping NaN
    st.write(f"Data shape after dropping NaN: {df_featured.shape}")
    
    if len(df_featured) == 0:
        st.error("No data left after feature engineering! Check your data and feature creation.")
        return None, None, None

    df_model = pd.get_dummies(df_featured, columns=['LGA'], drop_first=True)

    features = [col for col in df_model.columns if col not in ['Date', 'cases', 'Year', 'Week', 'month', 'week_of_year']]
    X = df_model[features]
    y = df_model['cases']
    
    # Debug: Check feature matrix
    st.write(f"Feature matrix X shape: {X.shape}")
    st.write(f"Target vector y shape: {y.shape}")
    
    # Show feature statistics
    st.subheader("Feature Statistics")
    feature_stats = pd.DataFrame({
        'Feature': features,
        'Mean': X.mean(),
        'Std': X.std(),
        'Min': X.min(),
        'Max': X.max()
    })
    st.dataframe(feature_stats)

    # Show target statistics
    st.subheader("Target (Cases) Statistics")
    target_stats = pd.DataFrame({
        'Statistic': ['Count', 'Mean', 'Std', 'Min', 'Max', '25%', '50%', '75%'],
        'Value': [
            len(y),
            y.mean(),
            y.std(),
            y.min(),
            y.max(),
            y.quantile(0.25),
            y.quantile(0.50),
            y.quantile(0.75)
        ]
    })
    st.dataframe(target_stats)

    # Train model with better parameters
    params = {
        'objective': 'poisson', 
        'metric': 'poisson', 
        'n_estimators': 500,  # Reduced from 2000
        'learning_rate': 0.05,  # Increased from 0.01
        'feature_fraction': 0.8, 
        'bagging_fraction': 0.8,
        'bagging_freq': 1, 
        'lambda_l1': 0.1, 
        'lambda_l2': 0.1,
        'num_leaves': 31,  # Increased from 16
        'verbose': -1, 
        'n_jobs': -1, 
        'seed': 42,
        'early_stopping_rounds': 50,  # Add early stopping
    }
    
    model = lgb.LGBMRegressor(**params)
    
    # Train on the full dataset
    model.fit(X, y)
    
    # Show feature importance
    st.subheader("Feature Importance")
    feature_importance = pd.DataFrame({
        'Feature': features,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    st.dataframe(feature_importance.head(20))
    
    return model, features, X

# --- Train model and get the list of features it was trained on ---
model, trained_features, X_train = train_model_with_diagnostics(historical_data)

if model is None or trained_features is None:
    st.error("Model training failed! Please check the data and try again.")
    st.stop()

# ==============================================================================
# --- 5. User Input Sidebar ---
# ==============================================================================
st.sidebar.header('Forecasting Inputs')

# Get the last date from the historical data to suggest a start for the user
last_date = historical_data['Date'].max()
next_week_date = last_date + datetime.timedelta(days=7)

selected_date = st.sidebar.date_input(
    'Select the Sunday of the Week to Forecast',
    value=next_week_date,
    min_value=last_date + datetime.timedelta(days=1),
    help="The model forecasts on a weekly basis (ending on Sunday)."
)

selected_lga = st.sidebar.selectbox(
    'Select Local Government Area (LGA)',
    options=lgas_list
)

avg_temp = st.sidebar.number_input(
    'Average Weekly Air Temperature (°F)',
    min_value=50.0, max_value=110.0, value=85.0, step=0.1,
    help="Enter the expected average air temperature for the selected week."
)

total_precip = st.sidebar.number_input(
    'Total Weekly Precipitation (mm)',
    min_value=0.0, max_value=200.0, value=10.0, step=0.1,
    help="Enter the expected total rainfall for the selected week."
)

avg_humidity = st.sidebar.number_input(
    'Average Weekly Relative Humidity (%)',
    min_value=0.0, max_value=100.0, value=70.0, step=1.0,
    help="Enter the expected average relative humidity for the selected week."
)

# ==============================================================================
# --- 6. Prediction Logic with Diagnostics ---
# ==============================================================================
if st.sidebar.button('Forecast Cases', type="primary"):
    st.subheader('Forecast Result')
    
    # --- Create a dataframe for the new prediction ---
    new_data_point = pd.DataFrame({
        'Date': [pd.to_datetime(selected_date)],
        'LGA': [selected_lga],
        'Year': [selected_date.year],
        'Week': [selected_date.isocalendar().week],
        'air_temp': [avg_temp],
        'precipitation': [total_precip],
        'relative_humidity': [avg_humidity],
        'cases': [np.nan] # Cases are unknown, this is what we want to predict
    })

    # --- Combine with historical data to calculate features ---
    combined_for_features = pd.concat([historical_data, new_data_point], ignore_index=True)
    combined_for_features.sort_values(by=['LGA', 'Date'], inplace=True)
    
    # --- Apply feature engineering to the combined data ---
    featured_data = create_features(combined_for_features)

    # --- Prepare the final row for prediction ---
    prediction_row = featured_data.tail(1).copy()
    
    # Show the raw prediction row
    st.subheader("Raw Prediction Row (Before Encoding)")
    st.write(f"Shape: {prediction_row.shape}")
    st.write("Columns:", prediction_row.columns.tolist())
    st.dataframe(prediction_row)
    
    prediction_row_encoded = pd.get_dummies(prediction_row, columns=['LGA'])
    
    # Show the encoded prediction row
    st.subheader("Encoded Prediction Row")
    st.write(f"Shape: {prediction_row_encoded.shape}")
    st.write("Columns:", prediction_row_encoded.columns.tolist())
    st.dataframe(prediction_row_encoded)
    
    # Align columns with the training data
    final_prediction_input = prediction_row_encoded.reindex(columns=trained_features, fill_value=0)
    
    # Show the final prediction input
    st.subheader("Final Prediction Input (Aligned with Training Features)")
    st.write(f"Shape: {final_prediction_input.shape}")
    st.write("Columns:", final_prediction_input.columns.tolist())
    st.dataframe(final_prediction_input)
    
    # Check for any NaN values
    if final_prediction_input.isnull().any().any():
        st.error("Warning: NaN values found in prediction input!")
        st.write("NaN locations:", final_prediction_input.isnull().sum())
    
    # --- Make prediction ---
    try:
        prediction = model.predict(final_prediction_input)
        predicted_cases = max(0, round(prediction[0], 2)) # Ensure non-negative and round
        
        # Show prediction details
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                label=f"Predicted Cases in {selected_lga}",
                value=f"{predicted_cases:.2f}",
                help="This is a model-based prediction. The actual number may vary."
            )
        
        with col2:
            st.info(f"**Forecast for Week Ending:** {selected_date.strftime('%Y-%m-%d')}", icon="🗓️")
        
        # Show what the model actually predicted
        st.subheader("Model Prediction Details")
        st.write(f"Raw model output: {prediction}")
        st.write(f"Predicted cases: {predicted_cases}")
        
        # Test with different inputs to see if predictions vary
        st.subheader("Testing Prediction Variation")
        test_inputs = [
            {'temp': 70, 'precip': 5, 'humidity': 60},
            {'temp': 90, 'precip': 50, 'humidity': 80},
            {'temp': 75, 'precip': 0, 'humidity': 40}
        ]
        
        test_predictions = []
        for test_input in test_inputs:
            test_data = pd.DataFrame({
                'Date': [pd.to_datetime(selected_date)],
                'LGA': [selected_lga],
                'Year': [selected_date.year],
                'Week': [selected_date.isocalendar().week],
                'air_temp': [test_input['temp']],
                'precipitation': [test_input['precip']],
                'relative_humidity': [test_input['humidity']],
                'cases': [np.nan]
            })
            
            combined_test = pd.concat([historical_data, test_data], ignore_index=True)
            combined_test.sort_values(by=['LGA', 'Date'], inplace=True)
            featured_test = create_features(combined_test)
            test_row = featured_test.tail(1).copy()
            test_row_encoded = pd.get_dummies(test_row, columns=['LGA'])
            test_final = test_row_encoded.reindex(columns=trained_features, fill_value=0)
            
            try:
                test_pred = model.predict(test_final)[0]
                test_predictions.append({
                    'Input': test_input,
                    'Prediction': test_pred
                })
            except Exception as e:
                test_predictions.append({
                    'Input': test_input,
                    'Prediction': f"Error: {str(e)}"
                })
        
        test_df = pd.DataFrame(test_predictions)
        st.dataframe(test_df)
        
        if len(test_predictions) > 1:
            predictions_only = [p['Prediction'] for p in test_predictions if isinstance(p['Prediction'], (int, float))]
            if len(predictions_only) > 1:
                variation = max(predictions_only) - min(predictions_only)
                st.write(f"Prediction variation across test inputs: {variation:.2f}")
                if variation < 0.01:
                    st.warning("⚠️ Predictions are not varying! This suggests the model is not properly using the input features.")
                else:
                    st.success(f"✅ Predictions are varying by {variation:.2f} cases across different inputs.")
        
    except Exception as e:
        st.error(f"Prediction failed: {str(e)}")
        st.write("This suggests an issue with the model or input data.")

else:
    st.info("Please enter your desired forecast parameters in the sidebar and click 'Forecast Cases'.")
