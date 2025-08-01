import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from build_pipeline import build_pipeline

def train_model(df):
    df = df.dropna(subset=["first_name"])
    X = df[["job_order_type_name", "name"]].fillna("")
    y = df["first_name"]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

    model = build_pipeline()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, preds))
    
    #  FIX: Use np.arange(len(le.classes_)) to cover all classes
    print(classification_report(
        y_test, preds,
        labels=np.arange(len(le.classes_)),
        target_names=le.classes_,
        zero_division=0
    ))

    return model, le
