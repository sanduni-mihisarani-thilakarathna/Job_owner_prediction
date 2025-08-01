from fetch_data import fetch_and_merge_data
from train_model import train_model
from predict_model import predict_first_name

if __name__ == "__main__":
    print(" Fetching and merging data...")
    merged_df = fetch_and_merge_data()

    print(" Training model...")
    model, le = train_model(merged_df)

    print(" Making predictions...")
    predict_first_name(model, le)
