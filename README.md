# F1-Race-Strategy-Prediction
The F1 Race Strategy Predictor is a machine learning project that predicts a driver’s finishing position in a Formula 1 race based on key performance and contextual factors. This project demonstrates the use of data preprocessing, feature encoding, and regression modeling to generate race outcome predictions.

.

**Objective**

To build a predictive model that estimates a driver's final race position using:
 - Starting grid position
 - Driver identity
 - Constructor (team)
 - Average race speed
This simulates how race teams analyze performance data to support strategic decision-making.

**How it Works:**

**1. Data Preprocessing**
  - Loads race data from a CSV file
  - Removes rows with missing critical values
  - Encodes categorical variables (driver and constructor) using label encoding
    
**2.  Feature Engineering**
    Selected features:
      - Grid position
      - Driver (encoded)
      - Constructor (encoded)
      - Average speed
    
**3. Model Training**
  - Uses a Random Forest Regressor to learn patterns from historical race data
  - Trains the model to predict finishing position
    
**4. Prediction System**
  - User inputs:
      - Driver name
      - Team (constructor)
      - Starting grid position
  - The system calculates the driver’s average speed from historical data
  - Outputs a predicted finishing position

**Technologies Used**
  - Python
  - Pandas (data handling)
  - Scikit-learn (machine learning)

**Features**
  - Interactive command-line interface for predictions
  - Real-time input validation for drivers and teams
  - Automated feature generation (average speed per driver)
  - Machine learning-based prediction using ensemble methods

**Dataset**
  The dataset can be access from this repository: https://github.com/muharsyad/formula-one-datasets. For this project the **"race_results.csv"** was used.
