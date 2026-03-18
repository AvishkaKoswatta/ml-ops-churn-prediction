# # preprocess.py
# import numpy as np
# import pandas as pd
# import argparse
# import warnings

# warnings.filterwarnings('ignore')

# def preprocess_data(input_path, output_path):
#     """
#     Preprocess Telco Churn dataset from local path and save processed CSV back to local path.

#     Args:
#         input_path (str): Path for raw CSV
#         output_path (str): Path for processed CSV
#     """
#     # Load CSV
#     df = pd.read_csv(input_path)

#     # Drop 'customerID'
#     df.drop('customerID', axis=1, inplace=True)

#     # Map target
#     df['Churn'] = df['Churn'].map({'Yes':1, 'No':0})

#     # Clean categorical columns
#     df.replace({
#         'No phone service': 'No',
#         'No internet service': 'No'
#     }, inplace=True)

#     binary_cols = ['Partner','Dependents','PhoneService','PaperlessBilling',
#                    'OnlineSecurity','OnlineBackup','DeviceProtection',
#                    'TechSupport','StreamingTV','StreamingMovies','MultipleLines']
#     for col in binary_cols:
#         df[col] = df[col].map({'Yes':1, 'No':0})

#     df['gender'] = df['gender'].map({'Female': 0, 'Male': 1})

#     # One-hot encode categorical columns
#     df = pd.get_dummies(df, columns=['InternetService'], drop_first=True)
#     contract_map = {'Month-to-month':0,'One year':1,'Two year':2}
#     df['Contract'] = df['Contract'].map(contract_map)
#     df = pd.get_dummies(df, columns=['PaymentMethod'])

#     # Convert TotalCharges
#     df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
#     df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

#     bool_cols = df.select_dtypes(include=['bool']).columns
#     df[bool_cols] = df[bool_cols].astype(int)

#     # Create features
#     df_feat = df.copy()
#     service_cols = ['PhoneService','MultipleLines','OnlineSecurity','OnlineBackup',
#                     'DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
#     df_feat['n_services'] = df_feat[service_cols].sum(axis=1)
#     df_feat['charge_tenure_ratio'] = df_feat['MonthlyCharges'] / df_feat['tenure'].clip(lower=1)
#     df_feat['charge_consistency'] = df_feat['TotalCharges'] / (df_feat['MonthlyCharges'] * df_feat['tenure'].clip(lower=1))
#     df_feat['is_new_user'] = (df_feat['tenure'] <= 6).astype(int)
#     df_feat['is_long_term'] = (df_feat['tenure'] >= 48).astype(int)
#     df_feat['AvgCharges'] = df_feat['TotalCharges'] / df_feat['tenure'].clip(lower=1)
#     df_feat['LongTermCustomer'] = (df_feat['tenure'] > 24).astype(int)
#     df_feat['tenure_log'] = np.log1p(df_feat['tenure'])
#     df_feat['MonthlyCharges_log'] = np.log1p(df_feat['MonthlyCharges'])
#     df_feat['TotalCharges_log'] = np.log1p(df_feat['TotalCharges'])

#     df_feat.drop_duplicates(inplace=True)

#     # Save processed CSV
#     df_feat.to_csv(output_path, index=False)
#     print(f"Processed CSV saved to {output_path}")


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--input-data", type=str, required=True, help="Path to raw CSV")
#     parser.add_argument("--output-data", type=str, required=True, help="Path to save processed CSV")
#     args = parser.parse_args()

#     preprocess_data(args.input_data, args.output_data)








import numpy as np
import pandas as pd
import os
import warnings

warnings.filterwarnings('ignore')

INPUT_PATH = "/opt/ml/processing/input/Telco-Customer-Churn.csv"
OUTPUT_PATH = "/opt/ml/processing/output/processed.csv"


def preprocess_data():

    df = pd.read_csv(INPUT_PATH)

    df.drop('customerID', axis=1, inplace=True)

    df['Churn'] = df['Churn'].map({'Yes':1, 'No':0})

    df.replace({
        'No phone service': 'No',
        'No internet service': 'No'
    }, inplace=True)

    binary_cols = [
        'Partner','Dependents','PhoneService','PaperlessBilling',
        'OnlineSecurity','OnlineBackup','DeviceProtection',
        'TechSupport','StreamingTV','StreamingMovies','MultipleLines'
    ]

    for col in binary_cols:
        df[col] = df[col].map({'Yes':1, 'No':0})

    df['gender'] = df['gender'].map({'Female':0,'Male':1})

    df = pd.get_dummies(df, columns=['InternetService'], drop_first=True)

    contract_map = {'Month-to-month':0,'One year':1,'Two year':2}
    df['Contract'] = df['Contract'].map(contract_map)

    df = pd.get_dummies(df, columns=['PaymentMethod'])

    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

    bool_cols = df.select_dtypes(include=['bool']).columns
    df[bool_cols] = df[bool_cols].astype(int)

    df_feat = df.copy()

    service_cols = [
        'PhoneService','MultipleLines','OnlineSecurity','OnlineBackup',
        'DeviceProtection','TechSupport','StreamingTV','StreamingMovies'
    ]

    df_feat['n_services'] = df_feat[service_cols].sum(axis=1)

    df_feat['charge_tenure_ratio'] = df_feat['MonthlyCharges'] / df_feat['tenure'].clip(lower=1)

    df_feat['charge_consistency'] = df_feat['TotalCharges'] / (
        df_feat['MonthlyCharges'] * df_feat['tenure'].clip(lower=1)
    )

    df_feat['is_new_user'] = (df_feat['tenure'] <= 6).astype(int)
    df_feat['is_long_term'] = (df_feat['tenure'] >= 48).astype(int)

    df_feat.drop_duplicates(inplace=True)

    os.makedirs("/opt/ml/processing/output", exist_ok=True)

    df_feat.to_csv(OUTPUT_PATH, index=False)

    print("Processed file saved")


if __name__ == "__main__":
    preprocess_data()