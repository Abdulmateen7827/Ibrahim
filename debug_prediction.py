#!/usr/bin/env python3
"""
Debug script to investigate why predictions are always the same
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import os

def debug_prediction_process():
    """Debug the prediction process step by step"""
    
    print("=== DEBUGGING PREDICTION PROCESS ===\n")
    
    # Configuration
    main_cases_filepath = 'Lassa_cases(2017-2020).csv'
    features_base_dir = 'Clean Dataset/'
    lgas_list = ['Akoko South West', 'Akure North', 'Akure South', 'Owo']
    
    print("1. Loading and preparing data...")
    
    # Load cases data
    lassa_cases_df = pd.read_csv(main_cases_filepath)
    lassa_cases_df['Date'] = pd.to_datetime(
        lassa_cases_df['Date'], 
        errors='coerce', 
        dayfirst=True,
        format='mixed'
    )
    lassa_cases_df = lassa_cases_df[lassa_cases_df['LGA'].isin(lgas_list)]
    lassa_cases_df = lassa_cases_df[
        (lassa_cases_df['Date'] >= '2017-01-01') & 
        (lassa_cases_df['Date'] <= '2020-12-31')
    ]
    
    # Load environmental features
    def load_feature(feature_name, original_col_name):
        all_lga_dfs = []
        for lga in lgas_list:
            file_path = os.path.join(features_base_dir, feature_name, f'{lga}.csv')
            df = pd.read_csv(file_path)
            if 'Data' in df.columns:
                df.rename(columns={'Data': 'Date'}, inplace=True)
            df.rename(columns={original_col_name: feature_name}, inplace=True)
            df['LGA'] = lga
            all_lga_dfs.append(df)
        
        combined_df = pd.concat(all_lga_dfs, ignore_index=True)
        combined_df['Date'] = pd.to_datetime(
            combined_df['Date'], 
            errors='coerce', 
            dayfirst=True,
            format='mixed'
        )
        return combined_df
    
    air_temp_df = load_feature('air_temp', 'temp(F)')
    precipitation_df = load_feature('precipitation', 'Precipitation')
    humidity_df = load_feature('relative_humidity', 'Relative_Humidity')
    
    # Merge features
    features_df = pd.merge(air_temp_df, precipitation_df, on=['Date', 'LGA'], how='outer')
    features_df = pd.merge(features_df, humidity_df, on=['Date', 'LGA'], how='outer')
    
    # Weekly resampling
    features_weekly = features_df.set_index('Date').groupby('LGA').resample('W').agg({
        'air_temp': 'mean',
        'precipitation': 'sum',
        'relative_humidity': 'mean'
    }).reset_index()
    
    # Smart merging
    def find_closest_weekly_match(cases_date, features_dates, tolerance_days=3):
        for feature_date in features_dates:
            if abs((cases_date - feature_date).days) <= tolerance_days:
                return feature_date
        return None
    
    cases_dates = lassa_cases_df['Date'].unique()
    features_dates = features_weekly['Date'].unique()
    
    date_mapping = {}
    for cases_date in cases_dates:
        closest_feature_date = find_closest_weekly_match(cases_date, features_dates)
        if closest_feature_date:
            date_mapping[cases_date] = closest_feature_date
    
    lassa_cases_aligned = lassa_cases_df.copy()
    lassa_cases_aligned['Date_aligned'] = lassa_cases_aligned['Date'].map(date_mapping)
    lassa_cases_aligned = lassa_cases_aligned.dropna(subset=['Date_aligned'])
    
    merged_df = pd.merge(
        lassa_cases_aligned,
        features_weekly,
        left_on=['Date_aligned', 'LGA'],
        right_on=['Date', 'LGA'],
        how='inner'
    )
    
    merged_df = merged_df.drop(columns=['Date_aligned'])
    merged_df.rename(columns={'Date_x': 'Date'}, inplace=True)
    merged_df.rename(columns={'value': 'cases'}, inplace=True)
    merged_df = merged_df[['Date', 'LGA', 'Year', 'Week', 'cases', 'air_temp', 'precipitation', 'relative_humidity']]
    merged_df.dropna(subset=['cases', 'air_temp', 'precipitation', 'relative_humidity'], inplace=True)
    
    print(f"   Historical data: {len(merged_df)} rows")
    
    # Feature engineering function
    def create_features(df):
        df = df.copy()
        
        # Create lags
        for lag in [1, 2, 3, 4]:
            for col in ['air_temp', 'precipitation', 'relative_humidity', 'cases']:
                if col in df.columns:
                    df[f'{col}_lag_{lag}'] = df.groupby('LGA')[col].shift(lag)

        # Rolling windows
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

        # Time features
        df['month'] = df['Date'].dt.month
        df['week_of_year'] = df['Date'].dt.isocalendar().week.astype(int)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['week_sin'] = np.sin(2 * np.pi * df['week_of_year'] / 52)
        df['week_cos'] = np.cos(2 * np.pi * df['week_of_year'] / 52)

        return df
    
    # Train model on historical data
    print("\n2. Training model on historical data...")
    
    featured_data = create_features(merged_df)
    featured_data.dropna(inplace=True)
    
    df_model = pd.get_dummies(featured_data, columns=['LGA'], drop_first=True)
    features = [col for col in df_model.columns if col not in ['Date', 'cases', 'Year', 'Week', 'month', 'week_of_year']]
    X = df_model[features]
    y = df_model['cases']
    
    print(f"   Training features: {len(features)}")
    print(f"   Training data shape: {X.shape}")
    
    # Train model
    params = {
        'objective': 'poisson', 
        'metric': 'poisson', 
        'n_estimators': 500,
        'learning_rate': 0.05,
        'feature_fraction': 0.8, 
        'bagging_fraction': 0.8,
        'bagging_freq': 1, 
        'lambda_l1': 0.1, 
        'lambda_l2': 0.1,
        'num_leaves': 31,
        'verbose': -1, 
        'seed': 42,
    }
    
    model = lgb.LGBMRegressor(**params)
    model.fit(X, y)
    
    print("   Model trained successfully!")
    
    # Now test prediction process
    print("\n3. Testing prediction process...")
    
    # Create test input
    test_input = pd.DataFrame({
        'Date': [pd.to_datetime('2020-12-28')],
        'LGA': ['Akoko South West'],
        'Year': [2020],
        'Week': [52],
        'air_temp': [85.0],
        'precipitation': [25.0],
        'relative_humidity': [70.0],
        'cases': [np.nan]
    })
    
    print("   Test input:")
    print(test_input)
    
    # Combine with historical data
    print("\n4. Combining with historical data...")
    combined = pd.concat([merged_df, test_input], ignore_index=True)
    combined.sort_values(by=['LGA', 'Date'], inplace=True)
    
    print(f"   Combined data shape: {combined.shape}")
    print(f"   Last few rows:")
    print(combined.tail(5))
    
    # Apply feature engineering
    print("\n5. Applying feature engineering...")
    featured_test = create_features(combined)
    
    print(f"   Featured data shape: {featured_test.shape}")
    print(f"   Last row (prediction row):")
    prediction_row = featured_test.tail(1)
    print(prediction_row)
    
    # Check for NaN values in prediction row
    print(f"\n   NaN values in prediction row:")
    nan_counts = prediction_row.isnull().sum()
    print(nan_counts)
    
    # Show specific columns that might have NaN
    print(f"\n   Key columns in prediction row:")
    key_cols = ['air_temp', 'precipitation', 'relative_humidity', 'cases']
    for col in key_cols:
        if col in prediction_row.columns:
            print(f"   {col}: {prediction_row[col].iloc[0]}")
        else:
            print(f"   {col}: Column not found!")
    
    # Check lag features
    print(f"\n   Lag features in prediction row:")
    lag_cols = [col for col in prediction_row.columns if 'lag_' in col]
    for col in lag_cols[:5]:  # Show first 5
        print(f"   {col}: {prediction_row[col].iloc[0]}")
    
    # Check rolling features
    print(f"\n   Rolling features in prediction row:")
    rolling_cols = [col for col in prediction_row.columns if 'rolling_' in col]
    for col in rolling_cols[:5]:  # Show first 5
        print(f"   {col}: {prediction_row[col].iloc[0]}")
    
    # Encode for prediction
    print("\n6. Encoding for prediction...")
    test_encoded = pd.get_dummies(prediction_row, columns=['LGA'])
    
    print(f"   Encoded shape: {test_encoded.shape}")
    print(f"   Encoded columns: {test_encoded.columns.tolist()}")
    
    # Align with training features
    test_final = test_encoded.reindex(columns=features, fill_value=0)
    
    print(f"   Final prediction input shape: {test_final.shape}")
    print(f"   Final columns: {test_final.columns.tolist()}")
    
    # Check for any remaining NaN values
    if test_final.isnull().any().any():
        print(f"   ⚠️  WARNING: NaN values found in final input!")
        print(f"   NaN locations: {test_final.isnull().sum()}")
    else:
        print(f"   ✅ No NaN values in final input")
    
    # Make prediction
    print("\n7. Making prediction...")
    try:
        prediction = model.predict(test_final)[0]
        print(f"   Raw prediction: {prediction}")
        print(f"   Rounded prediction: {max(0, round(prediction, 2))}")
        
        # Test with different values
        print(f"\n8. Testing with different input values...")
        
        test_values = [
            {'temp': 70, 'precip': 5, 'humidity': 50},
            {'temp': 95, 'precip': 100, 'humidity': 90},
            {'temp': 82.5, 'precip': 25, 'humidity': 70}
        ]
        
        for i, values in enumerate(test_values):
            print(f"\n   Test {i+1}: Temp={values['temp']}°F, Precip={values['precip']}mm, Humidity={values['humidity']}%")
            
            # Create new test input
            new_test = pd.DataFrame({
                'Date': [pd.to_datetime('2020-12-28')],
                'LGA': ['Akoko South West'],
                'Year': [2020],
                'Week': [52],
                'air_temp': [values['temp']],
                'precipitation': [values['precip']],
                'relative_humidity': [values['humidity']],
                'cases': [np.nan]
            })
            
            # Process through the same pipeline
            new_combined = pd.concat([merged_df, new_test], ignore_index=True)
            new_combined.sort_values(by=['LGA', 'Date'], inplace=True)
            new_featured = create_features(new_combined)
            new_pred_row = new_featured.tail(1)
            new_encoded = pd.get_dummies(new_pred_row, columns=['LGA'])
            new_final = new_encoded.reindex(columns=features, fill_value=0)
            
            # Predict
            new_pred = model.predict(new_final)[0]
            print(f"   Prediction: {new_pred:.2f} cases")
            
    except Exception as e:
        print(f"   ❌ Prediction failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_prediction_process()
