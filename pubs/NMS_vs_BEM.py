"""Compare NMS with BEM (Capytaine) for small arrays: errors and computation times.

Saves two files per WEC type in the data folder:
  raw_data_for_NMS_vs_BEM_...h5   every runtime and all hydrodynamic coefficients (ignored by git)
  summary_for_NMS_vs_BEM_...h5    errors and every total runtime (small, commit this one)
accuracy_runtime_vs_num_WECs_and_sep_dis.ipynb plots from the summary.

Run from the pubs folder:  python -u NMS_vs_BEM.py
"""
import numpy as np
import sys
sys.path.append("..")
import case_study_parameters as params
import case_study_functions as functs

# WEC architectures
list_of_WEC_types = ['RM3', 'RM5']

sea_state_index = 0
# controller = "complex conjugate"
controller = "passive"
N_rows = 10
list_of_methods = ['BEM',
                   'NMS']
ground_truth_method = 'BEM'

# Closest sep distance
sep_dis = 100 #[m]

# Number of WECs
N_max = 10
N_WECs_list = np.arange(2,N_max+1,2)

# Timed repetitions, and warm-up repetitions run before them (the first Capytaine run is slower).
# Every runtime is saved, warm-up first; the notebook leaves the warm-up out.
num_reps = 5
num_warmup_reps = 1

# True: skip WEC farms already in the raw-data file (resume an interrupted run). False: recompute them all.
use_saved_data = True


for WEC_type in list_of_WEC_types:
    file_name = functs.raw_data_file_name(WEC_type, N_max, 1, num_reps, num_warmup_reps, study="NMS_vs_BEM")
    print(f"{WEC_type}: saving to {file_name}")

    functs.save_raw_data_settings(file_name, {"WEC_type": WEC_type,
                                              "N_rows": N_rows,
                                              "list_of_methods": list_of_methods,
                                              "sep_dis_list": np.array([sep_dis]),
                                              "N_WECs_list": N_WECs_list,
                                              "num_reps": num_reps,
                                              "num_warmup_reps": num_warmup_reps,
                                              "omegas": params.omegas})

    for N_WECs in N_WECs_list:
        print(f"Running {N_WECs} WECs")
        key = functs.farm_key(N_WECs, 0)
        if use_saved_data and functs.farm_is_saved(file_name, key):
            print(f"  {key} already saved, skipping")
            continue
        farm = functs.generate_farm_raw_data(WEC_type,
                                             sep_dis,
                                             N_rows,
                                             N_WECs,
                                             list_of_methods,
                                             num_reps=num_reps,
                                             num_warmup_reps=num_warmup_reps)
        functs.save_farm_to_hdf5(file_name, key, farm)  # saved after every farm

    summary_file = functs.summary_file_name(WEC_type, N_max, 1, num_reps, num_warmup_reps,
                                            sea_state_index, controller, study="NMS_vs_BEM")
    functs.save_summary(file_name, summary_file, list_of_methods, ground_truth_method, sea_state_index, controller)
    print(f"Saved summary to {summary_file}")

print("Done")
