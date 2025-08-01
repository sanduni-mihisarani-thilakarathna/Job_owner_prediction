import pandas as pd

def fetch_and_merge_data():
    dfs = {
        "fault": pd.read_csv("data/magnum_fault.csv"),
        "job_order": pd.read_csv("data/magnum_jo.csv"),
        "fault_mapping": pd.read_csv("data/magnum_fault_mapping.csv"),
        "user": pd.read_csv("data/magnum_user.csv"),
        "user_task": pd.read_csv("data/magnum_user_task.csv"),
        "task": pd.read_csv("data/magnum_task.csv"),
        "job_type": pd.read_csv("data/magnum_jo_type.csv")
    }

    dfs["fault"].rename(columns={"id": "fault_id"}, inplace=True)
    dfs["job_order"].rename(columns={"id": "job_order_id"}, inplace=True)
    dfs["user"].rename(columns={"id": "user_id"}, inplace=True)
    dfs["user_task"].rename(columns={"id": "user_task_id"}, inplace=True)
    dfs["task"].rename(columns={"id": "task_id"}, inplace=True)
    dfs["job_type"].rename(columns={"id": "job_order_type_id", "name": "job_order_type_name"}, inplace=True)

    dfs["fault"]["name_number"] = dfs["fault"]["name"].astype(str).str.extract(r'(\d+)').fillna(0).astype(int)

    keys = ["fault_id", "job_order_id", "order_owner_id", "user_id", "task_id", "job_order_type_id"]
    for df_name, df in dfs.items():
        for col in keys:
            if col in df.columns:
                df[col] = df[col].astype(str)

    merged_df = pd.merge(dfs["fault"], dfs["fault_mapping"], on="fault_id", how="inner")
    merged_df = pd.merge(merged_df, dfs["job_order"], on="job_order_id", how="inner")
    merged_df = pd.merge(merged_df, dfs["job_type"], on="job_order_type_id", how="left")
    merged_df = pd.merge(merged_df, dfs["user"], left_on="order_owner_id", right_on="user_id", how="left")
    merged_df = pd.merge(merged_df, dfs["task"], on="job_order_id", how="left", suffixes=("", "_task"))
    merged_df = pd.merge(merged_df, dfs["user_task"], on="task_id", how="left")

    return merged_df
