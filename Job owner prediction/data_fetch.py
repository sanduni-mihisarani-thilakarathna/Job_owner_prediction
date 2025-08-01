import pandas as pd
from sqlalchemy import create_engine
from urllib.parse import quote

USERNAME = "sanduni"
PASSWORD = "sanduniP@ssw0rd"
HOST = "206.189.92.195"
PORT = 3306
DATABASE = "custella_18"

def fetch_and_merge_data():
    encoded_password = quote(PASSWORD)
    engine = create_engine(f"mysql+pymysql://{USERNAME}:{encoded_password}@{HOST}:{PORT}/{DATABASE}")

    fault_df = pd.read_sql("SELECT id AS fault_id, name, fault_code FROM fault", engine)
    job_order_df = pd.read_sql("SELECT id AS job_order_id, order_owner_id, job_order_type_id, fault_id FROM job_order", engine)
    fault_mapping_df = pd.read_sql("SELECT fault_id, job_order_id FROM fault_job_order_mapping", engine)
    user_df = pd.read_sql("SELECT id AS user_id, first_name FROM jhi_user", engine)
    user_task_df = pd.read_sql("SELECT id AS user_task_id, task_id FROM user_task", engine)
    task_df = pd.read_sql("SELECT id AS task_id, job_order_id FROM task", engine)
    job_order_type_df = pd.read_sql("SELECT id AS job_order_type_id, name AS job_order_type_name FROM job_order_type", engine)

    fault_df["name_number"] = fault_df["name"].str.extract(r'(\d+)')

    merged_df = pd.merge(fault_df, fault_mapping_df, on="fault_id", how="inner")
    merged_df = pd.merge(merged_df, job_order_df, on="job_order_id", how="inner")
    merged_df = pd.merge(merged_df, job_order_type_df, on="job_order_type_id", how="left")
    merged_df = pd.merge(merged_df, user_df, left_on="order_owner_id", right_on="user_id", how="left")
    merged_df = pd.merge(merged_df, task_df, on="job_order_id", how="left", suffixes=("", "_task"))
    merged_df = pd.merge(merged_df, user_task_df, on="task_id", how="left")

    return merged_df.dropna(subset=["first_name"])
