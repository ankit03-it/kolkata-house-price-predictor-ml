# =============================================================================
# KOLKATA HOUSE PRICE PREDICTION - PROFESSIONAL ML PIPELINE
# =============================================================================

# --------------------
# STEP 1: IMPORTS
# --------------------
import pandas as pd
import numpy as np
import os
import joblib

# Scikit-learn components
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Model persistence files
MODEL_FILE = "kolkata_model.pkl"
PIPELINE_FILE = "kolkata_pipeline.pkl"

# --------------------
# STEP 2: DATA LOADING & BASIC INFO
# --------------------
df = pd.read_csv('House_Price.csv')
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# --------------------
# STEP 3: DATA CLEANING - REMOVE USELESS COLUMNS
# --------------------
columns_to_drop = [
    'HOUSE_TYPE',      # Single value
    'Purpose',         # Single value  
    'css-11nfaq3',     # Scraping artifact
    'Unnamed: 4',      # Unknown columns
    'Unnamed: 6', 
    'Unnamed: 7',
    'Owner_name',      # Won't help prediction
    'EMI_Starts'       # Data leakage - derived from price
]

df_clean = df.drop(columns=columns_to_drop)
print(f"After dropping useless columns: {df_clean.shape}")

# --------------------
# STEP 4: DATA CLEANING FUNCTIONS
# --------------------
def clean_price(price_str):
    """Convert Indian price notation to numeric values"""
    if pd.isna(price_str):
        return None
    if '-' in price_str:
        parts = price_str.split('-')
        if len(parts) == 2:
            price1 = clean_price(parts[0].strip())
            price2 = clean_price(parts[1].strip())
            if price1 and price2:
                return (price1 + price2) / 2
        return None
    
    price_str = price_str.replace('₹', '').replace(',', '').strip()
    
    if 'Cr' in price_str:
        return float(price_str.replace(' Cr', '')) * 10000000
    elif 'L' in price_str or any(x in price_str.lower() for x in ['lac', 'acs']):
        number_part = price_str.replace(' L', '').replace('lac', '').replace('acs', '').replace(' ', '').strip()
        return float(number_part) * 100000
    elif 'K' in price_str:
        return float(price_str.split(' K')[0]) * 1000
    elif '/' in price_str:
        return float(price_str.split('/')[0])
    else:
        return float(price_str)

def clean_bhk(bhk_str):
    """Extract BHK number from text"""
    if pd.isna(bhk_str) or not str(bhk_str).strip():
        return None
    
    bhk_str = str(bhk_str).strip().upper()
    
    # Extract numbers (handle decimals)
    number_str = ''
    for char in bhk_str:
        if char.isdigit() or char == '.':
            number_str += char
        elif number_str:
            break
    
    if number_str:
        bhk_value = float(number_str)
        # Convert RK to BHK equivalent
        return bhk_value * 0.5 if 'RK' in bhk_str else bhk_value
    return None

def clean_sqft(sqft_str):
    """Extract square footage from text"""
    if pd.isna(sqft_str) or not any(char.isdigit() for char in str(sqft_str)):
        return None
    
    parts = str(sqft_str).strip().split()
    return float(parts[0]) if parts else None

# --------------------
# STEP 5: APPLY CLEANING FUNCTIONS
# --------------------
df_clean['Flat_Price_Cleaned'] = df_clean['Flat_Price'].apply(clean_price)
df_clean['BHK_Cleaned'] = df_clean['BHK'].apply(clean_bhk)
df_clean['Total_Sq.ft_Cleaned'] = df_clean['Total_Sq.ft'].apply(clean_sqft)
df_clean['Price_per_sq.ft_Cleaned'] = df_clean['Price_per_sq.ft'].apply(clean_price)

# Remove original text columns
df_final = df_clean.drop(columns=['Flat_Price', 'BHK', 'Total_Sq.ft', 'Price_per_sq.ft'])
print(f"Final cleaned data: {df_final.shape}")

# --------------------
# STEP 6: DEFINE FEATURE COLUMNS
# --------------------
numerical_columns = ['BHK_Cleaned', 'Total_Sq.ft_Cleaned']
categorical_columns = ['Location', 'Area_Type', 'Owner_type']

# --------------------
# STEP 7: BUILD PREPROCESSING PIPELINE
# --------------------
def build_pipeline(num_cols, cat_cols):
    """Build professional preprocessing pipeline"""
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols)
    ])
    
    return full_pipeline

# --------------------
# STEP 8: PROFESSIONAL TRAINING/INFERENCE WORKFLOW
# --------------------
if not os.path.exists(MODEL_FILE):
    print("\n=== TRAINING PHASE ===")
    
    # Prepare data
    target_column = 'Flat_Price_Cleaned'
    X = df_final[numerical_columns + categorical_columns]
    y = df_final[target_column]
    
    # Handle outliers in target variable
    lower_bound, upper_bound = y.quantile(0.01), y.quantile(0.99)
    outlier_mask = (y >= lower_bound) & (y <= upper_bound)
    X, y = X[outlier_mask], y[outlier_mask]
    
    # Scale target to lakhs for better numerical stability
    y = y / 100000
    
    print(f"Training data: {X.shape[0]} samples")
    print(f"Price range: {y.min():.1f} to {y.max():.1f} lakhs")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Build pipeline and models
    preprocessing_pipeline = build_pipeline(numerical_columns, categorical_columns)
    
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
    }
    
    # Train and compare models
    best_r2 = float('-inf')
    best_pipeline = None
    best_name = ""
    
    for name, model in models.items():
        full_pipeline = Pipeline([
            ("preprocessor", preprocessing_pipeline),
            ("model", model)
        ])
        
        full_pipeline.fit(X_train, y_train)
        y_pred = full_pipeline.predict(X_test)
        
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"{name:20} MAE = {mae:6.2f} lakhs, R² = {r2:.4f}")
        
        if r2 > best_r2:
            best_r2, best_pipeline, best_name = r2, full_pipeline, name
    
    print(f"\n🏆 BEST MODEL: {best_name} (R² = {best_r2:.4f})")
    
    # Save model and pipeline
    joblib.dump(best_pipeline, MODEL_FILE)
    joblib.dump(preprocessing_pipeline, PIPELINE_FILE)
    print("Model and pipeline saved successfully!")

else:
    print("\n=== INFERENCE PHASE ===")
    
    # Load saved model
    model_pipeline = joblib.load(MODEL_FILE)
    
    # Sample prediction
    sample_input = pd.DataFrame({
        'BHK_Cleaned': [3, 2, 4],
        'Total_Sq.ft_Cleaned': [1200, 800, 1500],
        'Location': ['Ballygunge, Kolkata', 'Salt Lake, Kolkata', 'New Alipore, Kolkata'],
        'Area_Type': ['Build Up Area', 'Build Up Area', 'Build Up Area'],
        'Owner_type': ['Owner', 'Housing Expert', 'Owner']
    })
    
    predictions = model_pipeline.predict(sample_input)
    sample_input['Predicted_Price_Lakhs'] = predictions
    
    print("Sample Predictions:")
    print(sample_input[['BHK_Cleaned', 'Total_Sq.ft_Cleaned', 'Location', 'Predicted_Price_Lakhs']])
    
    sample_input.to_csv("kolkata_predictions.csv", index=False)
    print("Predictions saved to kolkata_predictions.csv")

print("\n=== PROCESS COMPLETE ===")