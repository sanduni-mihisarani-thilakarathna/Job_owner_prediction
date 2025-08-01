import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from scipy.sparse import hstack, csr_matrix
import joblib

def preprocess_and_train_compare(df, model_path="saved_model.pkl"):
    df = df.dropna(subset=["first_name"])
    y = df["first_name"]
    features = ["job_order_type_name", "name"]
    X_raw = df[features].fillna("")

    le_y = LabelEncoder()
    y_encoded = le_y.fit_transform(y)

    tfidf = TfidfVectorizer(max_features=100)
    name_tfidf = tfidf.fit_transform(X_raw["name"])
    job_type_ohe = pd.get_dummies(X_raw["job_order_type_name"], prefix="job_type")
    X_combined = hstack([csr_matrix(job_type_ohe.values), name_tfidf])

    X_train, X_test, y_train, y_test = train_test_split(X_combined, y_encoded, test_size=0.2, random_state=42)

    models = {
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "SVM": SVC(probability=True, random_state=42)
    }

    best_model, best_accuracy, best_name = None, 0, None

    print("="*50)
    print("Model training and evaluation results")
    print("="*50)

    for name, model in models.items():
        if name in ["Gradient Boosting", "Random Forest"]:
            model.fit(X_train.toarray(), y_train)
            preds = model.predict(X_test.toarray())
        else:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        print(f"\n{name} Accuracy: {acc:.4f}")
        all_labels = np.arange(len(le_y.classes_))
        print(classification_report(y_test, preds, labels=all_labels, target_names=le_y.classes_, zero_division=0))

        if acc > best_accuracy:
            best_accuracy, best_model, best_name = acc, model, name

    print("\n" + "="*50)
    print(f"Best Model Selected: {best_name} with accuracy {best_accuracy:.4f}")
    print("="*50)

    joblib.dump((best_model, le_y, tfidf, job_type_ohe.columns), model_path)
    return best_model, le_y, tfidf, job_type_ohe.columns
