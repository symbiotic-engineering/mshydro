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

# Number of times calculations are repeated. The average of num_rep computation times is used
num_reps = 5

# WEC architecture
WEC_type = 'RM3'

# Max error shown [%]
max_error_shown = 25

# Recompute or load saved results
use_saved_data = False



file_name = f"data_for_{WEC_type}_N_max_{N_max}_num_sep_dis_{num_sep_dis}_num_reps_{num_reps}_sea_state_{sea_state_index}.h5"
data_labels = ["Computation Time [s]",
                "Percent Error [$\%$]",
                "Power Error [$\%$]"]

file_path = Path(file_name)
if use_saved_data and file_path.is_file():
    print('Loaded data')
    data = functs.load_hdf5_to_dict(file_name)
else:

    data = {}
    for method in list_of_methods:
        data_dict={}
        for label in data_labels:
            data_dict[label]=np.zeros((num_sep_dis,num_WECs))
            if method=='IMS':
                data_dict['scattering_order']=np.zeros((num_sep_dis,num_WECs))

        data[method]=data_dict

    for n, N_WECs in enumerate(N_WECs_list):
        print(f"Running {N_WECs} WECs")
        for s, sep_dis in enumerate(sep_dis_list):

            list_of_hydrodynamic_coefficients, list_of_P_bar_mat, list_of_p_bar_total, list_of_solvers, hydrodynamic_coefficient_errors, power_errors, sep_dis_diameters, results, max_theoretical_power = functs.WEC_array_calculations(WEC_type,
                                    sep_dis,
                                    N_rows,
                                    sea_state_index,
                                    list_of_methods,
                                    ground_truth_method,
                                    controller,
                                    num_reps=num_reps,
                                    N_WECs=N_WECs,
                                    show_WEC_mesh=show_WEC_mesh,
                                    show_array_layout=show_array_layout,
                                    show_hydrodynamic_coefficients=show_hydrodynamic_coefficients,
                                    save_hydrodynamic_coefficients=save_hydrodynamic_coefficients,
                                    show_hydrodynamic_coefficients_error=show_hydrodynamic_coefficients_error,
                                    save_hydrodynamic_coefficients_error=save_hydrodynamic_coefficients_error)

            for m, method in enumerate(list_of_methods):
                # Time
                data[method][data_labels[0]][s,n] = np.mean(list_of_solvers[m].tracker.runtimes['compute hydrodynamic coefficients'])
                if method!=ground_truth_method:
                    # Hydrodynamic coeff error
                    data[method][data_labels[1]][s,n] = np.mean(np.array(list(hydrodynamic_coefficient_errors[method].values())))
                    # Power error
                    data[method][data_labels[2]][s,n] = power_errors[method]  
                    if method=='IMS':
                        for result in results[m]:
                            scattering_order_per_prob = []
                            scattering_order_per_prob.append(result.scattering_order)
                        data[method]['scattering_order'][s,n] = np.max(np.array(scattering_order_per_prob))

    functs.save_dict_to_hdf5(data, file_name)

print("Done")