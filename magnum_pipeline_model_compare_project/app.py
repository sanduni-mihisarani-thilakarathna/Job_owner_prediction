import streamlit as st
from src.predict import predict_first_name

st.title("🔍 Magnum Prediction App")
st.write("Predict the responsible user's first name based on job type and fault name.")

job_type = st.text_input("Enter Job Order Type:")
fault_name = st.text_input("Enter Fault Name:")

if st.button("Predict"):
    user_input = {
        "job_order_type_name": job_type,
        "name": fault_name
    }
    predicted_name, confidence, top_preds = predict_first_name(user_input)
    st.success(f" Best Match: {predicted_name} (Confidence: {confidence:.2f})")
    st.subheader("📌 Top 5 Predictions:")
    for rank, (name, score) in enumerate(top_preds, start=1):
        st.write(f"{rank}. {name}: {score:.2f}")

