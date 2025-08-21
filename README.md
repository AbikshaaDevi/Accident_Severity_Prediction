# Accident Severity Prediction

This repository contains a **Accident Severity Prediction** project that applies machine learning models to predict the severity of road accidents based on various factors such as weather, location, time, and vehicle conditions.

## Features
- Data preprocessing and feature engineering
- Exploratory data analysis (EDA) with visualizations
- Model training using:
  - Logistic Regression
  - Decision Trees & Random Forest
  - Gradient Boosting (XGBoost, LightGBM)
- Model evaluation with accuracy, precision, recall, F1-score, and confusion matrix

## Tech Stack
- **Python**
- **Pandas, NumPy, Matplotlib, Seaborn**
- **Scikit-learn, XGBoost, LightGBM**
- **Jupyter Notebook**

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/AbikshaaDevi/Accident_Severity_Prediction.git
   cd Accident_Severity_Prediction
   ```
2. Create a virtual environment and activate it:
   ```bash
   python -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
1. Launch Jupyter notebooks for EDA and model training:
   ```bash
   jupyter notebook
   ```
2. Modify parameters or try different models to improve accuracy.

## Dataset
- The dataset includes features like accident time, weather conditions, road type, vehicle type, number of casualties, etc.
- Possible sources: [UK Accident Dataset](https://data.gov.uk/dataset/road-accidents-safety-data) or similar datasets.

## Folder Structure
```
Accident_Severity_Prediction/
│-- data/               # Raw and processed datasets
│-- notebooks/          # Jupyter notebooks for EDA and modeling
│-- models/             # Trained models (if any)
│-- requirements.txt    # Dependencies
│-- README.md           # Project documentation
```

## Future Improvements
- Incorporate geospatial analysis with maps
- Add deep learning models for classification
- Deploy as a real-time accident severity prediction app

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
