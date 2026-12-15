import numpy as np
import capytaine as cpt
import matplotlib.pyplot as plt
import gmsh, pygmsh
from capytaine.io.meshio import load_from_meshio
import xarray as xr
import sys
sys.path.append("..")
from src.mshydro.defaultvalues import _default_environment_settings
from WEC_floatingbody_objects import RM3_floatingbody, RM5_floatingbody, CorPower_floatingbody
from plot_info import colors, marker_list, color_list, plot_info_per_method, color_list2
import src.mshydro as msh
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
import case_study_parameters as params
import case_study_functions as functs
from pathlib import Path
save_folder = Path("figs")
import string
from matplotlib.colors import LogNorm
import matplotlib.ticker as ticker



# Model array of 4 WECs at closest seperation distance
sea_state_index = 0 
controller = "passive"
N_rows =  10
list_of_methods = ['NMS',
                   'IMS',
                   'PAA',
                   'NMS+PWA',
                   'NMS+IDCA',
                   'NMS+MBEA',
                   'NMS+MBEA+IDCA',
                   'UA'] 

ground_truth_method = 'NMS'
show_WEC_mesh = False
show_array_layout = False
show_hydrodynamic_coefficients=False
show_hydrodynamic_coefficients_error=False

# Save figs
save_hydrodynamic_coefficients=False
save_hydrodynamic_coefficients_error=False

# Closest sep distance
num_sep_dis = 20
sep_dis_list = np.linspace(100,2000,num_sep_dis) #[m]
print(f"Seperation distances:{sep_dis_list}")

# Number of WECs
N_max = 50
N_WECs_list = np.arange(2,N_max+1,2)
print(f"Number of WECs:{N_WECs_list}")
num_WECs = len(N_WECs_list)

# Number of times calculations are repeated. Every runtime is saved; the statistic (median, mean or min)
# is chosen later in accuracy_runtime_vs_num_WECs_and_sep_dis.ipynb
num_reps = 5
# Warm-up repetitions run before the timed ones, to absorb first-call costs (imports, thread pools, numba
# compilation, first read of the cached isolated bodies). Their runtimes are saved too (first in each
# array) and are dropped by default when the notebook summarizes the data.
num_warmup_reps = 1

# WEC architecture
WEC_type = 'RM5'

# Max error shown [%]
max_error_shown = 25

# True: skip WEC farms already in the raw-data file (resume an interrupted run). False: recompute them all.
use_saved_data = True



# Raw data: hydrodynamic coefficients and every runtime, for every method and WEC farm.
# Power and errors are computed afterwards in accuracy_runtime_vs_num_WECs_and_sep_dis.ipynb.
file_name = functs.raw_data_file_name(WEC_type, N_max, num_sep_dis, num_reps, num_warmup_reps)
print(f"Saving to {file_name}")

functs.save_raw_data_settings(file_name, {"WEC_type": WEC_type,
                                          "N_rows": N_rows,
                                          "list_of_methods": list_of_methods,
                                          "sep_dis_list": sep_dis_list,
                                          "N_WECs_list": N_WECs_list,
                                          "num_reps": num_reps,
                                          "num_warmup_reps": num_warmup_reps,
                                          "omegas": params.omegas})

for n, N_WECs in enumerate(N_WECs_list):
    print(f"Running {N_WECs} WECs")
    for s, sep_dis in enumerate(sep_dis_list):
        key = functs.farm_key(N_WECs, s)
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

# Small summary (errors and every total runtime) for the plotting notebook. Commit this file to git;
# the raw-data file is too large for GitHub and is ignored.
summary_file = functs.summary_file_name(WEC_type, N_max, num_sep_dis, num_reps, num_warmup_reps, sea_state_index, controller)
functs.save_summary(file_name, summary_file, list_of_methods, ground_truth_method, sea_state_index, controller)
print(f"Saved summary to {summary_file}")

print("Done")
