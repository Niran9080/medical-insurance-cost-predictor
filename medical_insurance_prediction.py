import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import urllib.request
import os
import sys

def main():
    print("=== Medical Insurance Cost Prediction ===")
    
    # ---------------------------------------------------------
    # 1. Load Data
    # ---------------------------------------------------------
    url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
    data_file = "insurance.csv"
    
    if not os.path.exists(data_file):
        print("\n[1/7] Downloading dataset...")
        urllib.request.urlretrieve(url, data_file)
        print("Dataset downloaded successfully as 'insurance.csv'.")
    else:
        print("\n[1/7] Dataset 'insurance.csv' already exists.")
        
    print("Loading dataset into Pandas DataFrame...")
    df = pd.read_csv(data_file)
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # ---------------------------------------------------------
    # 2. Data Cleaning & Handling missing values
    # ---------------------------------------------------------
    print("\n[2/7] Checking for missing values:")
    missing_values = df.isnull().sum()
    print(missing_values)
    if missing_values.sum() == 0:
        print("No missing values found! The data is clean.")
    else:
        print("Missing values found. In a real-world scenario, we would impute them.")
        
    # ---------------------------------------------------------
    # 3. Define Features (X) and Target (y)
    # ---------------------------------------------------------
    print("\n[3/7] Separating features (X) and target variable (y)...")
    # 'charges' is our target variable for prediction
    X = df.drop('charges', axis=1)
    y = df['charges']
    
    # Identify numerical and categorical columns for processing
    categorical_cols = ['sex', 'smoker', 'region']
    numerical_cols = ['age', 'bmi', 'children']
    
    # ---------------------------------------------------------
    # 4. Feature Scaling and Encoding
    # ---------------------------------------------------------
    print("\n[4/7] Setting up preprocessing pipeline (Encoding categorical & Scaling numerical)...")
    # We use ColumnTransformer to apply different preprocessing to different columns:
    # - StandardScaler standardizes numeric features (mean=0, variance=1).
    # - OneHotEncoder converts categorical text into binary dummy variables.
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(drop='first'), categorical_cols)
        ])
    
    # Combine the preprocessor and our machine learning model into a single Pipeline
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression())
    ])
    
    # ---------------------------------------------------------
    # 5. Train-Test Split
    # ---------------------------------------------------------
    print("\n[5/7] Splitting the data into Training (80%) and Testing (20%) sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training data size: {X_train.shape[0]} rows")
    print(f"Testing data size: {X_test.shape[0]} rows")
    
    # ---------------------------------------------------------
    # 6. Train the Model and Evaluate it
    # ---------------------------------------------------------
    print("\n[6/7] Training the Linear Regression model...")
    model.fit(X_train, y_train)
    print("Model trained successfully!")
    
    print("\nEvaluating the model on testing data...")
    y_pred = model.predict(X_test)
    
    # Calculate Root Mean Squared Error (RMSE) and R-squared (R2)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print("\n--- Model Evaluation ---")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f} (Average prediction error magnitude)")
    print(f"R-squared (R2): {r2:.4f} (Model explains {r2*100:.2f}% of the variance in charges)")
    
    # ---------------------------------------------------------
    # 7. Visualization
    # ---------------------------------------------------------
    print("\n[7/7] Generating 'Actual vs Predicted' visualization...")
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.6, color='dodgerblue', edgecolor='k')
    
    # Plotting the diagonal line representing perfect prediction
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], '--r', linewidth=2, label='Perfect Prediction')
    
    plt.xlabel('Actual Medical Insurance Charges ($)')
    plt.ylabel('Predicted Medical Insurance Charges ($)')
    plt.title('Linear Regression: Actual vs Predicted Medical Insurance Costs')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plot_filename = 'actual_vs_predicted.png'
    plt.savefig(plot_filename, bbox_inches='tight')
    plt.close()
    print(f"Plot saved successfully as '{os.path.abspath(plot_filename)}'.")
    
    # ---------------------------------------------------------
    # 8. Interactive Prediction Loop
    # ---------------------------------------------------------
    print("\n" + "="*50)
    print("   INTERACTIVE MEDICAL INSURANCE COST PREDICTOR")
    print("="*50)
    print("Enter patient details to predict insurance costs.")
    print("Type 'q' or 'quit' at any prompt to exit.")
    
    while True:
        try:
            print("\n------------------------------------------------")
            # Get User Input
            age_input = input("1. Age (e.g., 28): ").strip()
            if age_input.lower() in ['q', 'quit']: break
            age = float(age_input)
            
            sex_input = input("2. Sex (male/female): ").strip().lower()
            if sex_input in ['q', 'quit']: break
            if sex_input not in ['male', 'female']:
                print("Invalid input. Please enter 'male' or 'female'.")
                continue
                
            bmi_input = input("3. BMI (e.g., 25.5): ").strip()
            if bmi_input.lower() in ['q', 'quit']: break
            bmi = float(bmi_input)
            
            children_input = input("4. Number of children/dependents (e.g., 0): ").strip()
            if children_input.lower() in ['q', 'quit']: break
            children = int(children_input)
            
            smoker_input = input("5. Smoker (yes/no): ").strip().lower()
            if smoker_input in ['q', 'quit']: break
            if smoker_input not in ['yes', 'no']:
                print("Invalid input. Please enter 'yes' or 'no'.")
                continue
                
            region_input = input("6. Region (southwest/southeast/northwest/northeast): ").strip().lower()
            if region_input in ['q', 'quit']: break
            if region_input not in ['southwest', 'southeast', 'northwest', 'northeast']:
                print("Invalid input. Please enter a valid US region.")
                continue
                
            # Formulate the input DataFrame
            user_data = pd.DataFrame({
                'age': [age],
                'sex': [sex_input],
                'bmi': [bmi],
                'children': [children],
                'smoker': [smoker_input],
                'region': [region_input]
            })
            
            # Predict
            user_pred_charge = model.predict(user_data)[0]
            print("\n>>> RESULT <<<")
            print(f"The predicted medical insurance cost is: ${user_pred_charge:,.2f}")
            
        except ValueError:
            print("\n[!] Invalid input type detected. Please ensure numeric fields contain only numbers.")
        except Exception as e:
            print(f"\n[!] An unexpected error occurred: {e}")
            
    print("\nExiting interactive loop. Thank you!")

if __name__ == "__main__":
    main()
