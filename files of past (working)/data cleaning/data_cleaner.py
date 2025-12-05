import pandas as pd
import numpy as np
import joblib 

# --- Configuration ---
CROP_FILE = 'crop_data.csv'
RAIN_FILE = 'rainfall_data.csv'

def process_and_merge_data():
    print("--- Loading Manual Cleaned Data ---")
    
    # 1. Load the datasets (ISO-8859-1 handles any lingering special chars)
    try:
        df_crop = pd.read_csv(CROP_FILE, encoding='ISO-8859-1')
        df_rain = pd.read_csv(RAIN_FILE, encoding='ISO-8859-1')
    except FileNotFoundError:
        print("❌ Error: CSV files not found. Please check file names.")
        return

    # 2. Standardize Column Names (To match your manual work)
    # Ensure no leading/trailing spaces in headers
    df_crop.columns = df_crop.columns.str.strip()
    df_rain.columns = df_rain.columns.str.strip()
    
    print(f"Crop Data Columns: {list(df_crop.columns)}")
    print(f"Rain Data Columns: {list(df_rain.columns)}")

    # 3. Aggregate Rainfall Data (Daily -> Annual)
    # Your file has daily entries. We need ONE row per State per Year.
    print("\n--- Aggregating Rainfall Data ---")
    
    # Convert cols to numeric, forcing errors to NaN
    df_rain['Actual'] = pd.to_numeric(df_rain['Actual'], errors='coerce')
    df_rain['Deviation'] = pd.to_numeric(df_rain['Deviation'], errors='coerce')
    
    # Group by State and Year
    rain_agg = df_rain.groupby(['State', 'Year']).agg({
        'Actual': 'sum',      # Total annual rainfall
        'Deviation': 'mean'   # Average deviation for the year
    }).reset_index()
    
    rain_agg.rename(columns={
        'Actual': 'Annual_Rainfall', 
        'Deviation': 'Rainfall_Deviation'
    }, inplace=True)
    
    print(f"Aggregated Rain Data Shape: {rain_agg.shape}")

    # 4. Prepare Crop Data
    # Calculate Yield (Target Variable)
    df_crop['Yield'] = (df_crop['Production'] / df_crop['Area']) * 1000
    
    # Filter for Rice only (to keep model accurate)
    # You can remove this line if you want ALL crops, but Rice is best for this demo
    df_crop = df_crop[df_crop['Crop'].str.contains('Rice', case=False, na=False)]
    
    # Standardize Season Names (Grouping Winter/Summer/etc)
    season_map = {
        'Kharif': 'Kharif',
        'Rabi': 'Rabi',
        'Autumn': 'Kharif',
        'Summer': 'Rabi',
        'Winter': 'Rabi',
        'Whole Year': 'Whole Year'
    }
    # Use a lambda to look up keys safely (handles extra spaces like 'Kharif   ')
    df_crop['Season'] = df_crop['Season'].astype(str).str.strip().map(season_map)
    df_crop.dropna(subset=['Season'], inplace=True)

    # 5. Merge Datasets
    print("\n--- Merging Data ---")
    
    # Merge on 'State' and 'Year'
    final_df = pd.merge(
        df_crop,
        rain_agg,
        left_on=['State', 'Year'],
        right_on=['State', 'Year'],
        how='inner' 
    )
    
    # Select Final Columns
    final_df = final_df[['State', 'Year', 'Season', 'Annual_Rainfall', 'Rainfall_Deviation', 'Yield']]
    
    # Remove extreme outliers (Top 1%)
    final_df = final_df[final_df['Yield'] < final_df['Yield'].quantile(0.99)]

    print(f"✅ Final Merged Shape: {final_df.shape}")
    
    if final_df.shape[0] > 0:
        # Save to CSV
        final_df.to_csv('cleaned_yield_data.csv', index=False)
        
        # Save lists for the App UI
        states = sorted(final_df['State'].unique().tolist())
        seasons = sorted(final_df['Season'].unique().tolist())
        joblib.dump(states, 'states_list.pkl')
        joblib.dump(seasons, 'seasons_list.pkl')
        
        print("\nSUCCESS! 'cleaned_yield_data.csv' created.")
        print(f"States available: {len(states)}")
    else:
        print("\n❌ ERROR: Merge resulted in 0 rows.")
        print("Check: Are state names IDENTICAL in both files? (Case sensitive)")
        print(f"Crop States Sample: {df_crop['State'].unique()[:5]}")
        print(f"Rain States Sample: {rain_agg['State'].unique()[:5]}")

if __name__ == "__main__":
    process_and_merge_data()
