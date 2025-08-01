import pandas as pd
import numpy as np

def predict_first_name(model, le):
    print("\nPlease enter the following details for prediction:")
    job_type = input("Enter job_order_type_name: ").strip()
    fault_name = input("Enter fault name: ").strip()

    user_input = pd.DataFrame([{"job_order_type_name": job_type, "name": fault_name}])
    proba = model.predict_proba(user_input)[0]

    top_indices = np.argsort(proba)[::-1][:5]

    print("\nBest Match (Highest Confidence):")
    print(f"→ {le.inverse_transform([top_indices[0]])[0]} (Confidence: {proba[top_indices[0]]:.2f})")

    print("\nTop 5 Predictions:")
    for rank, idx in enumerate(top_indices, start=1):
        print(f"{rank}. {le.inverse_transform([idx])[0]}: {proba[idx]:.2f}")
