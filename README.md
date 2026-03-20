# Medical Insurance Cost Predictor 🏥

## Project Overview
This project is a Machine Learning application that predicts medical insurance costs based on patient demographic and health details like age, BMI, smoking status, and region. It uses a **Linear Regression** model to find patterns in historical data and provide accurate cost estimates.

## Features
- **Automated Data Processing:** Cleans and processes raw demographic and health data.
- **Feature Pipeline:** Uses `StandardScaler` for scaling numeric data and `OneHotEncoder` for representing categorical data.
- **Interactive Interface:** A command-line script where users can input patient details and instantly receive a predicted insurance cost.
- **Visualizations:** Generates a scatter plot (`actual_vs_predicted.png`) to visually demonstrate the model's accuracy.

## Performance Metrics
- **Root Mean Squared Error (RMSE):** ~5796
- **R-squared (R²):** ~0.78 (Explains 78% of the variance in charges)

## Technologies Used
- **Python 3**
- **Pandas & NumPy:** Data manipulation and analysis
- **Scikit-Learn:** Machine Learning (Linear Regression, Pipelines)
- **Matplotlib:** Data visualization

## How to Run it Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/medical-insurance-cost-predictor.git
   cd medical-insurance-cost-predictor
   ```
2. **Install dependencies:**
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
   ```
3. **Run the script:**
   ```bash
   python medical_insurance_prediction.py
   ```
4. **Follow the interactive prompts** to get a prediction!
