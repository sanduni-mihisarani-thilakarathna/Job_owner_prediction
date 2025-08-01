from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pandas as pd
from preprocessing.preprocess import encode_features

def train_model(df: pd.DataFrame):
    y = df["first_name"]
    X = df[["job_order_type_name", "name"]].fillna("NA")

    X_encoded, encoders = encode_features(X)

    le_y = LabelEncoder()
    y_encoded = le_y.fit_transform(y)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_encoded, y_encoded)

    X_columns = X_encoded.columns.tolist()
    return model, le_y, encoders, X_columns