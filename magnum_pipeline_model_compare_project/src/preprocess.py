import pandas as pd
from scipy.sparse import hstack, csr_matrix

def preprocess_user_input(user_input, tfidf, job_type_cols, all_job_types):
    job_type_name = user_input.get("job_order_type_name", "")
    name_text = user_input.get("name", "")

    name_vec = tfidf.transform([name_text])
    job_type_vec = pd.DataFrame(0, index=[0], columns=job_type_cols)
    if job_type_name in all_job_types:
        col_name = f"job_type_{job_type_name}"
        job_type_vec.at[0, col_name] = 1

    X_user = hstack([csr_matrix(job_type_vec.values), name_vec])
    return X_user.toarray()
