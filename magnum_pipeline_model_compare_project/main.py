from src.data_loader import fetch_and_merge_data
from src.train_model import preprocess_and_train_compare

paths = {
    "fault": "data/magnum_fault.csv",
    "job_order": "data/magnum_jo.csv",
    "fault_mapping": "data/magnum_fault_mapping.csv",
    "user": "data/magnum_user.csv",
    "user_task": "data/magnum_user_task.csv",
    "task": "data/magnum_task.csv",
    "job_type": "data/magnum_jo_type.csv"
}

print("Fetching and merging data...")
merged_df = fetch_and_merge_data(paths)
print("Training model...")
preprocess_and_train_compare(merged_df)
