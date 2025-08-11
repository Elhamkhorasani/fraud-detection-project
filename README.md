# Fraud Detection Project

## Overview  
This project aims to build a fraud detection model using client and invoice data. The goal is to identify potentially fraudulent clients to minimize financial losses.

## Data Sources  
- **client_train.csv**: Contains client information and a target variable indicating fraud.  
- **invoice_train.csv**: Contains detailed invoice data associated with clients.  
- **client_test.csv**: Contains client information for testing.  
- **invoice_test.csv**: Contains invoice data for testing.

## Exploratory Data Analysis (EDA)  
- **Target Variable Distribution**: Significant class imbalance observed, with far more non-fraudulent cases than fraudulent ones. This highlights the need for techniques to address imbalance.  
- **Missing Values**: No missing values found in any of the datasets.  
- **Unique Values in Invoice Data**: Identified features with high and low to medium cardinality.  
- **Distribution of Categorical Features (Client Data)**: Visualized the distribution of district, region, and client_catg.  
- **Unique Values in Specific Invoice Columns**: Found and addressed inconsistencies in counter_statue.  
- **Invoice Feature Comparison (Fraudulent vs Non-Fraudulent)**: A radar chart was used to compare the average values of key invoice features between fraudulent and non-fraudulent clients, highlighting potential differences in consumption patterns or account activity.

## Feature Engineering  
- Created new features in `client_train` and `client_test`:  
  - `region_group`: Grouped regions into three categories.  
  - `coop_time`: Calculated the cooperation time in months.  
- Created new features in `invoice_train` and `invoice_test`:  
  - `counter_type`: Encoded as 0 for GAZ and 1 for ELEC.  
  - `counter_statue`: Cleaned and standardized inconsistent values.  
  - `invoice_month` and `invoice_year`: Extracted from `invoice_date`.  
  - `is_weekday`: Binary feature indicating if the invoice date is a weekday.  
  - `delta_index`: Calculated the difference between `new_index` and `old_index`.

## Data Preprocessing  
- **Aggregation**: Aggregated invoice data to the client level by calculating the mean of relevant features.  
- **Merging**: Merged aggregated invoice data with client data.  
- **Handling Categorical Features**: Applied one-hot encoding to categorical columns in the merged dataframes.  
- **Addressing Imbalance**: Used SMOTE (Synthetic Minority Over-sampling Technique) on the training data to balance the target variable.  
- **Splitting Data**: Split the balanced training data into training and validation sets.  
- **Feature Scaling**: Scaled numerical features using StandardScaler.

## Model Selection and Training  
Evaluated three models:  
- Logistic Regression  
- Random Forest Classifier  
- XGBoost Classifier  

Each model was trained on the scaled and SMOTE-resampled training data.

## Model Evaluation  
Evaluated models on the validation set using:  
- **ROC AUC Score**: Measures the ability to distinguish between classes.  
- **Classification Report**: Provides precision, recall, and F1-score.

## Results  

### Baseline Model (Logistic Regression) on Validation Data:  
- ROC AUC Score: 0.8884  
- Classification Report (Class 1 - Fraudulent):  
  - Precision: 0.81  
  - Recall: 0.85  
  - F1-score: 0.82  

### Improved Models on Validation Data:  

| Model          | ROC AUC (Validation) | Precision (Class 1) | Recall (Class 1) | F1-score (Class 1) |  
|----------------|----------------------|---------------------|------------------|--------------------|  
| RandomForest   | 0.9807               | 0.95                | 0.94             | 0.94               |  
| XGBoost        | 0.9612               | 0.90                | 0.89             | 0.90               |  

The ROC AUC curve comparison visually confirms the superior performance of RandomForest and XGBoost over Logistic Regression.

## Overfitting Check  
Evaluated RandomForest and XGBoost on the training data to check for overfitting.

## Predictions on Test Data  
Used the trained models to predict fraud probabilities on the scaled test data.

## Conclusion and Future Work  
- RandomForest and XGBoost show promising performance, with XGBoost appearing more robust.  
- **Next Steps**: Hyperparameter tuning (XGBoost), feature importance analysis, cross-validation, exploring other models, and integrating business context.
