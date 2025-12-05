import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

# --- Configuration ---
DATA_FILE = 'cleaned_yield_data.csv'
MODEL_FILE = 'rice_yield_model.pkl'

def train_model():
    print("--- Loading Data ---")
    try:
        df = pd.read_csv(DATA_FILE)
        print(f"Data Shape: {df.shape}")
    except FileNotFoundError:
        return

    X = df.drop(['Yield'], axis=1)
    y = df['Yield']

    # Preprocessing
    categorical_features = ['State', 'Season']
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='passthrough'
    )

    # --- OPTIMIZATION: Grid Search ---
    # Instead of one model, we define a "grid" of settings to test.
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(random_state=42))
    ])

    param_grid = {
        'regressor__n_estimators': [50, 100, 200],  # Try different numbers of trees
        'regressor__max_depth': [None, 10, 20],     # Try limiting tree depth to prevent overfitting
        'regressor__min_samples_split': [2, 5]      # Try different split criteria
    }

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("\n--- Tuning Model (this may take a minute) ---")
    # GridSearchCV trains multiple models to find the best one
    grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring='r2', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    print(f"Best Parameters: {grid_search.best_params_}")

    # Evaluation
    y_pred = best_model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    
    print("\n--- Final Results ---")
    print(f"R² Score: {r2:.4f}")

    # Save
    joblib.dump(best_model, MODEL_FILE)
    print(f"Optimized model saved to '{MODEL_FILE}'")

if __name__ == "__main__":
    train_model()