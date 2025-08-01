import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def preprocess_user_input(user_input_dict, X_columns, label_encoders):
    input_df = pd.DataFrame([user_input_dict], columns=X_columns)

    for col in X_columns:
        if col not in input_df.columns:
            input_df[col] = "NA"
    input_df = input_df.fillna("NA")

    for col in input_df.columns:
        if col in label_encoders:
            le = label_encoders[col]
            val = input_df.at[0, col]
            if val in le.classes_:
                input_df[col] = le.transform([val])
            else:
                print(f"Warning: Value '{val}' for column '{col}' not seen in training. Setting as -1 (unknown).")
                input_df[col] = -1
        else:
            input_df[col] = 0  # Only if this is appropriate for your model

    input_df = input_df.fillna(-1)  # Fill any remaining NaNs with -1
    return input_df

def encode_features(X):
    encoders = {}
    X_encoded = X.copy()
    for col in X_encoded.select_dtypes(include="object").columns:
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
        encoders[col] = le
    return X_encoded, encoders