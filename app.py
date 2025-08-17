import streamlit as st
import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os
import datetime

# ==============================================================================
# --- App Configuration ---
# ==============================================================================
st.set_page_config(
    page_title="Lassa Fever Case Forecaster",
    page_icon="🦟",
    layout="wide"
)

st.title('🦟 Lassa Fever Weekly Case Forecaster')
st.markdown("""
This tool uses a LightGBM machine learning model to forecast the potential number of Lassa fever cases for a given week. 
Please provide the environmental and location data in the sidebar to generate a forecast. The model is trained on historical data from 2017-2020.
""")

# ==============================================================================
# --- 1. CONFIGURATION: File Paths and LGA List ---
# ==============================================================================
# NOTE: These paths assume the script is run from the root directory containing the data.
main_cases_filepath = 'Lassa_cases(2017-2020).csv'
features_base_dir = 'Clean Dataset/'
lgas_list = ['Akoko South West', 'Akure North', 'Akure South', 'Owo']

# ==============================================================================
# --- 2. Data Loading and Caching ---
# ==============================================================================
# Use Streamlit's cache to avoid reloading data on every interaction.
@st.cache_data
def load_all_data(cases_path, features_dir, lgas):
    """
    Loads, processes, and merges all historical data.
    This function combines the logic from steps 2 and 3 of your original script.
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
                # This will show a warning in the Streamlit app if a file is missing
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
    st.stop() # Stop the app if data loading failed

# ==============================================================================
# --- 3. Feature Engineering Function ---
# ==============================================================================
def create_features(df):
    """
    Engineers advanced features from the dataframe.
    This function contains the logic from step 4 of your original script.
    """
    df = df.copy()
    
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
            df[f'{col}_rolling_mean_{window}w'] = df.groupby('LGA')[col].transform(
                lambda x: x.shift(1).rolling(window=window, min_periods=1).mean()
            )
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

    return df

# ==============================================================================
# --- 4. Multi-Model Training and Comparison ---
# ==============================================================================
def train_multiple_models(df):
    """
    Applies feature engineering and trains multiple models with comprehensive evaluation.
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
        return None, None, None, None

    df_model = pd.get_dummies(df_featured, columns=['LGA'], drop_first=True)

    features = [col for col in df_model.columns if col not in ['Date', 'cases', 'Year', 'Week', 'month', 'week_of_year']]
    X = df_model[features]
    y = df_model['cases']
    
    # Debug: Check feature matrix
    st.write(f"Feature matrix X shape: {X.shape}")
    st.write(f"Target vector y shape: {y.shape}")
    
    # Split data for evaluation (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=False
    )
    
    st.write(f"Training set: {X_train.shape[0]} samples")
    st.write(f"Test set: {X_test.shape[0]} samples")
    
    # Train multiple models
    models = {}
    predictions = {}
    metrics = {}
    
    # 1. LightGBM Model
    st.write("🔄 Training LightGBM model...")
    lgb_params = {
        'objective': 'poisson', 'metric': 'poisson', 'n_estimators': 500,
        'learning_rate': 0.05, 'feature_fraction': 0.8, 'bagging_fraction': 0.8,
        'bagging_freq': 1, 'lambda_l1': 0.1, 'lambda_l2': 0.1,
        'num_leaves': 31, 'verbose': -1, 'n_jobs': -1, 'seed': 42,
    }
    lgb_model = lgb.LGBMRegressor(**lgb_params)
    lgb_model.fit(X_train, y_train)
    models['LightGBM'] = lgb_model
    predictions['LightGBM'] = lgb_model.predict(X_test)
    
    # 2. XGBoost Model
    st.write("🔄 Training XGBoost model...")
    xgb_params = {
        'objective': 'count:poisson', 'n_estimators': 500,
        'learning_rate': 0.05, 'max_depth': 6, 'subsample': 0.8,
        'colsample_bytree': 0.8, 'random_state': 42, 'n_jobs': -1
    }
    xgb_model = xgb.XGBRegressor(**xgb_params)
    xgb_model.fit(X_train, y_train)
    models['XGBoost'] = xgb_model
    predictions['XGBoost'] = xgb_model.predict(X_test)
    
    # 3. Random Forest Model
    st.write("🔄 Training Random Forest model...")
    rf_params = {
        'n_estimators': 200, 'max_depth': 10, 'min_samples_split': 5,
        'min_samples_leaf': 2, 'random_state': 42, 'n_jobs': -1
    }
    rf_model = RandomForestRegressor(**rf_params)
    rf_model.fit(X_train, y_train)
    models['Random Forest'] = rf_model
    predictions['Random Forest'] = rf_model.predict(X_test)
    
    # Calculate metrics for each model
    for model_name, y_pred in predictions.items():
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        metrics[model_name] = {
            'RMSE': rmse,
            'MAE': mae,
            'R²': r2,
            'Predictions': y_pred,
            'Actual': y_test
        }
    
    st.success("✅ All models trained successfully!")
    
    return models, features, metrics, X_test

# --- Train multiple models and get comprehensive results ---
models, trained_features, metrics, X_test = train_multiple_models(historical_data)

if models is None or trained_features is None:
    st.error("Model training failed! Please check the data and try again.")
    st.stop()

# Store the best model for predictions (we'll use LightGBM as default)
best_model = models['LightGBM']

# ==============================================================================
# --- 5. Model Comparison and Analysis ---
# ==============================================================================
st.subheader("🤖 Model Performance Comparison")

# Display metrics comparison
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Best RMSE", f"{min([metrics[m]['RMSE'] for m in metrics]):.3f}")
with col2:
    st.metric("Best MAE", f"{min([metrics[m]['MAE'] for m in metrics]):.3f}")
with col3:
    st.metric("Best R²", f"{max([metrics[m]['R²'] for m in metrics]):.3f}")

# Create comprehensive comparison plots
st.subheader("📊 Model Performance Visualization")

# 1. Metrics Comparison Bar Chart
fig_metrics = go.Figure()

metrics_names = ['RMSE', 'MAE', 'R²']
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']

for i, metric in enumerate(metrics_names):
    values = [metrics[model][metric] for model in metrics.keys()]
    fig_metrics.add_trace(go.Bar(
        name=metric,
        x=list(metrics.keys()),
        y=values,
        marker_color=colors[i],
        text=[f'{v:.3f}' for v in values],
        textposition='auto'
    ))

fig_metrics.update_layout(
    title="Model Performance Metrics Comparison",
    xaxis_title="Models",
    yaxis_title="Metric Values",
    barmode='group',
    height=500
)

st.plotly_chart(fig_metrics, use_container_width=True)

# 2. Actual vs Predicted Scatter Plot
fig_scatter = make_subplots(
    rows=1, cols=3,
    subplot_titles=list(metrics.keys()),
    specs=[[{"type": "scatter"}, {"type": "scatter"}, {"type": "scatter"}]]
)

colors_scatter = ['#FF6B6B', '#4ECDC4', '#45B7D1']
for i, (model_name, model_metrics) in enumerate(metrics.items()):
    fig_scatter.add_trace(
        go.Scatter(
            x=model_metrics['Actual'],
            y=model_metrics['Predictions'],
            mode='markers',
            name=model_name,
            marker=dict(color=colors_scatter[i], size=8, opacity=0.7),
            hovertemplate=f'<b>{model_name}</b><br>Actual: %{{x}}<br>Predicted: %{{y}}<extra></extra>'
        ),
        row=1, col=i+1
    )
    
    # Add perfect prediction line
    min_val = min(min(model_metrics['Actual']), min(model_metrics['Predictions']))
    max_val = max(max(model_metrics['Actual']), max(model_metrics['Predictions']))
    fig_scatter.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            line=dict(dash='dash', color='gray'),
            showlegend=False
        ),
        row=1, col=i+1
    )

fig_scatter.update_layout(
    title="Actual vs Predicted Values for Each Model",
    height=400,
    showlegend=False
)

st.plotly_chart(fig_scatter, use_container_width=True)

# 3. Feature Importance Comparison (for tree-based models)
st.subheader("🌳 Feature Importance Analysis")

# Create feature importance comparison
fig_importance = go.Figure()

# Get feature importance from tree-based models
importance_data = {}
for model_name, model in models.items():
    if hasattr(model, 'feature_importances_'):
        importance_data[model_name] = model.feature_importances_

if importance_data:
    # Get top 15 features
    top_features = sorted(
        [(feat, np.mean([importance_data[model][i] for model in importance_data.keys()])) 
         for i, feat in enumerate(trained_features)],
        key=lambda x: x[1], reverse=True
    )[:15]
    
    feature_names = [feat[0] for feat in top_features]
    
    for model_name in importance_data.keys():
        values = [importance_data[model_name][trained_features.index(feat)] for feat in feature_names]
        fig_importance.add_trace(go.Bar(
            name=model_name,
            x=feature_names,
            y=values,
            text=[f'{v:.3f}' for v in values],
            textposition='auto'
        ))
    
    fig_importance.update_layout(
        title="Top 15 Feature Importance Comparison",
        xaxis_title="Features",
        yaxis_title="Importance Score",
        barmode='group',
        height=600,
        xaxis_tickangle=-45
    )
    
    st.plotly_chart(fig_importance, use_container_width=True)
else:
    st.info("Feature importance not available for all models.")

# 4. Detailed Metrics Table
st.subheader("📋 Detailed Performance Metrics")

metrics_df = pd.DataFrame({
    'Model': list(metrics.keys()),
    'RMSE': [metrics[m]['RMSE'] for m in metrics.keys()],
    'MAE': [metrics[m]['MAE'] for m in metrics.keys()],
    'R²': [metrics[m]['R²'] for m in metrics.keys()]
})

# Highlight best performance for each metric
def highlight_best(s):
    if s.name == 'RMSE' or s.name == 'MAE':
        best_idx = s.idxmin()
        return ['background-color: #90EE90' if i == best_idx else '' for i in range(len(s))]
    else:  # R²
        best_idx = s.idxmax()
        return ['background-color: #90EE90' if i == best_idx else '' for i in range(len(s))]

styled_metrics = metrics_df.style.apply(highlight_best)
st.dataframe(styled_metrics, use_container_width=True)

# Model selection for predictions
st.subheader("🎯 Model Selection for Predictions")
selected_model_name = st.selectbox(
    "Choose which model to use for forecasting:",
    options=list(models.keys()),
    index=0,
    help="Select the model you want to use for making predictions. Consider the performance metrics above."
)

best_model = models[selected_model_name]
st.success(f"✅ Using {selected_model_name} for predictions")

# ==============================================================================
# --- 6. User Input Sidebar ---
# ==============================================================================
st.sidebar.header('Forecasting Inputs')

# Use session state to prevent re-running on input changes
if 'prediction_made' not in st.session_state:
    st.session_state.prediction_made = False
    st.session_state.prediction_result = None

# Get the last date from the historical data to suggest a start for the user
last_date = historical_data['Date'].max()
next_week_date = last_date + datetime.timedelta(days=7)

# Store inputs in session state to prevent re-runs
if 'selected_date' not in st.session_state:
    st.session_state.selected_date = next_week_date
if 'selected_lga' not in st.session_state:
    st.session_state.selected_lga = lgas_list[0]
if 'avg_temp' not in st.session_state:
    st.session_state.avg_temp = 85.0
if 'total_precip' not in st.session_state:
    st.session_state.total_precip = 10.0
if 'avg_humidity' not in st.session_state:
    st.session_state.avg_humidity = 70.0

# Update session state when inputs change
selected_date = st.sidebar.date_input(
    'Select the Sunday of the Week to Forecast',
    value=st.session_state.selected_date,
    min_value=last_date + datetime.timedelta(days=1),
    help="The model forecasts on a weekly basis (ending on Sunday).",
    key="date_input"
)

selected_lga = st.sidebar.selectbox(
    'Select Local Government Area (LGA)',
    options=lgas_list,
    index=lgas_list.index(st.session_state.selected_lga),
    key="lga_select"
)

avg_temp = st.sidebar.number_input(
    'Average Weekly Air Temperature (°F)',
    min_value=50.0, max_value=110.0, value=st.session_state.avg_temp, step=0.1,
    help="Enter the expected average air temperature for the selected week.",
    key="temp_input"
)

total_precip = st.sidebar.number_input(
    'Total Weekly Precipitation (mm)',
    min_value=0.0, max_value=200.0, value=st.session_state.total_precip, step=0.1,
    help="Enter the expected total rainfall for the selected week.",
    key="precip_input"
)

avg_humidity = st.sidebar.number_input(
    'Average Weekly Relative Humidity (%)',
    min_value=0.0, max_value=100.0, value=st.session_state.avg_humidity, step=1.0,
    help="Enter the expected average relative humidity for the selected week.",
    key="humidity_input"
)

# Update session state with current values
st.session_state.selected_date = selected_date
st.session_state.selected_lga = selected_lga
st.session_state.avg_temp = avg_temp
st.session_state.total_precip = total_precip
st.session_state.avg_humidity = avg_humidity

# ==============================================================================
# --- 6. Prediction Logic ---
# ==============================================================================

# Add buttons for better control
col1, col2 = st.sidebar.columns(2)

with col1:
    if st.button('🔮 Forecast Cases', type="primary", use_container_width=True):
        st.session_state.prediction_made = True
        st.rerun()

with col2:
    if st.button('🗑️ Clear Prediction', use_container_width=True):
        st.session_state.prediction_made = False
        st.session_state.prediction_result = None
        st.rerun()

# Only show prediction results if forecast button was clicked
if st.session_state.prediction_made:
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
    prediction_row_encoded = pd.get_dummies(prediction_row, columns=['LGA'])
    
    # Align columns with the training data
    final_prediction_input = prediction_row_encoded.reindex(columns=trained_features, fill_value=0)

    # --- Make prediction ---
    # Debug: Show prediction input
    st.write(f"**Debug Info:**")
    st.write(f"Prediction input shape: {final_prediction_input.shape}")
    st.write(f"Input features: {list(final_prediction_input.columns)}")
    
    # Check for NaN values
    if final_prediction_input.isnull().any().any():
        st.error("⚠️ Warning: NaN values found in prediction input!")
        st.write("NaN locations:", final_prediction_input.isnull().sum())
    
    prediction = best_model.predict(final_prediction_input)
    predicted_cases = max(0, round(prediction[0], 2)) # Ensure non-negative and round
    
    # Debug: Show raw prediction
    st.write(f"Raw model output: {prediction}")
    st.write(f"Final prediction: {predicted_cases}")
    
    # --- Display Results ---
    st.subheader('Forecast Result')
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label=f"Predicted Cases in {selected_lga}",
            value=f"{predicted_cases:.2f}",
            help="This is a model-based prediction. The actual number may vary."
        )
    
    with col2:
        st.info(f"**Forecast for Week Ending:** {selected_date}", icon="🗓️")
    
    with col3:
        st.success(f"**Model Used:** {selected_model_name}")
    
    # --- Prediction Interpretation and Conclusions ---
    st.markdown("---")
    st.subheader("📊 Prediction Interpretation & Conclusions")
    
    # Risk level assessment
    if predicted_cases == 0:
        risk_level = "🟢 LOW RISK"
        risk_description = "No cases predicted. Environmental conditions appear favorable."
    elif predicted_cases < 1:
        risk_level = "🟡 LOW-MEDIUM RISK"
        risk_description = "Minimal cases predicted. Monitor situation closely."
    elif predicted_cases < 3:
        risk_level = "🟠 MEDIUM RISK"
        risk_description = "Moderate case prediction. Enhanced surveillance recommended."
    elif predicted_cases < 5:
        risk_level = "🔴 HIGH RISK"
        risk_description = "High case prediction. Immediate intervention needed."
    else:
        risk_level = "🔴 CRITICAL RISK"
        risk_description = "Very high case prediction. Emergency response required."
    
    # Display risk assessment
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Risk Level", risk_level)
    with col2:
        st.info(risk_description)
    
    # Environmental factor analysis
    st.subheader("🌡️ Environmental Factor Analysis")
    
    # Temperature analysis
    temp_analysis = ""
    if avg_temp < 70:
        temp_analysis = "Low temperature conditions may reduce vector activity."
    elif avg_temp > 90:
        temp_analysis = "High temperature may increase vector breeding and activity."
    else:
        temp_analysis = "Temperature conditions are within optimal range for vector activity."
    
    # Precipitation analysis
    precip_analysis = ""
    if total_precip < 10:
        precip_analysis = "Low precipitation may reduce vector breeding sites."
    elif total_precip > 50:
        precip_analysis = "High precipitation creates favorable breeding conditions for vectors."
    else:
        precip_analysis = "Moderate precipitation provides adequate breeding conditions."
    
    # Humidity analysis
    humidity_analysis = ""
    if avg_humidity < 60:
        humidity_analysis = "Low humidity may reduce vector survival rates."
    elif avg_humidity > 80:
        humidity_analysis = "High humidity creates optimal conditions for vector survival."
    else:
        humidity_analysis = "Humidity levels are moderate for vector activity."
    
    # Display environmental analysis
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info(f"**Temperature ({avg_temp:.1f}°F)**\n{temp_analysis}")
    with col2:
        st.info(f"**Precipitation ({total_precip:.1f}mm)**\n{precip_analysis}")
    with col3:
        st.info(f"**Humidity ({avg_humidity:.0f}%)**\n{humidity_analysis}")
    
    # Historical context
    st.subheader("📈 Historical Context")
    
    # Get historical data for the selected LGA
    lga_historical = historical_data[historical_data['LGA'] == selected_lga]
    if len(lga_historical) > 0:
        avg_historical_cases = lga_historical['cases'].mean()
        max_historical_cases = lga_historical['cases'].max()
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Historical Average", f"{avg_historical_cases:.2f} cases/week")
        with col2:
            st.metric("Historical Maximum", f"{avg_historical_cases:.2f} cases/week")
        with col3:
            if predicted_cases > avg_historical_cases * 1.5:
                trend = "📈 Above Average"
            elif predicted_cases < avg_historical_cases * 0.5:
                trend = "📉 Below Average"
            else:
                trend = "➡️ Near Average"
            st.metric("Prediction Trend", trend)
    
    # Recommendations
    st.subheader("💡 Recommendations & Actions")
    
    recommendations = []
    
    if predicted_cases > 0:
        recommendations.append("🔍 **Enhanced Surveillance**: Increase monitoring of suspected cases")
        recommendations.append("🏥 **Healthcare Preparedness**: Ensure adequate medical supplies and staff")
        recommendations.append("📢 **Public Awareness**: Communicate prevention measures to communities")
    
    if avg_temp > 85 and avg_humidity > 70:
        recommendations.append("🦟 **Vector Control**: Implement mosquito control measures")
        recommendations.append("🏠 **Environmental Management**: Remove standing water sources")
    
    if total_precip > 30:
        recommendations.append("🌧️ **Drainage Management**: Ensure proper drainage to prevent breeding sites")
    
    if predicted_cases > 3:
        recommendations.append("🚨 **Emergency Response**: Activate emergency response protocols")
        recommendations.append("📋 **Contact Tracing**: Prepare for extensive contact tracing")
    
    # Display recommendations
    for rec in recommendations:
        st.write(rec)
    
    # Model confidence and limitations
    st.subheader("⚠️ Model Limitations & Confidence")
    
    st.warning("""
    **Important Considerations:**
    
    • **Historical Data**: Model trained on 2017-2020 data only
    • **Environmental Factors**: Only considers temperature, precipitation, and humidity
    • **Other Factors**: Does not account for population density, healthcare access, or control measures
    • **Uncertainty**: Predictions are estimates and actual cases may vary significantly
    • **Seasonality**: Model may not capture long-term climate changes or new patterns
    
    **Use this tool for planning and awareness, not as the sole decision-making factor.**
    """)
    
    # Confidence interval (simplified)
    st.subheader("📊 Prediction Confidence")
    
    # Calculate a simple confidence interval based on historical variance
    if len(lga_historical) > 0:
        historical_std = lga_historical['cases'].std()
        confidence_lower = max(0, predicted_cases - historical_std)
        confidence_upper = predicted_cases + historical_std
        
        st.info(f"""
        **Confidence Interval (68%):**
        • Lower bound: {confidence_lower:.2f} cases
        • Prediction: {predicted_cases:.2f} cases  
        • Upper bound: {confidence_upper:.2f} cases
        
        *Based on historical variability in {selected_lga}*
        """)

    st.markdown("---")
    st.subheader("Inputs Used for This Forecast")
    input_df = pd.DataFrame({
        "Parameter": ["LGA", "Avg. Temp (°F)", "Total Precip. (mm)", "Avg. Humidity (%)"],
        "Value": [selected_lga, f"{avg_temp:.1f}", f"{total_precip:.1f}", f"{avg_humidity:.0f}%"]
    })
    st.table(input_df)

else:
    # Show a nice message when no prediction has been made
    st.markdown("---")
    st.subheader("🎯 Ready to Make a Forecast?")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.info("""
        **How to use this tool:**
        
        1. **Set your parameters** in the sidebar (LGA, date, temperature, precipitation, humidity)
        2. **Click '🔮 Forecast Cases'** when you're ready to generate a prediction
        3. **Review the results** including risk assessment, environmental analysis, and recommendations
        4. **Use '🗑️ Clear Prediction'** to start over with new parameters
        
        **Your inputs are saved** - you can adjust them without losing your selections!
        """)
    
    with col2:
        st.success("""
        **Current Settings:**
        
        • **LGA**: {selected_lga}
        • **Date**: {selected_date}
        • **Temperature**: {avg_temp:.1f}°F
        • **Precipitation**: {total_precip:.1f}mm
        • **Humidity**: {avg_humidity:.0f}%
        """.format(
            selected_lga=selected_lga,
            selected_date=selected_date,
            avg_temp=avg_temp,
            total_precip=total_precip,
            avg_humidity=avg_humidity
        ))

