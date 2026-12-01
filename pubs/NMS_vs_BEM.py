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




use_saved_data = False


# Model array of 4 WECs at closest seperation distance
sea_state_index = 0 
# controller = "complex conjugate"
controller = "passive"
N_rows =  10
list_of_methods = ['BEM',
                   'NMS'] 

ground_truth_method = 'BEM'
show_WEC_mesh = False
show_array_layout = False
show_hydrodynamic_coefficients=False
show_hydrodynamic_coefficients_error=False

# Save figs
save_hydrodynamic_coefficients=False
save_hydrodynamic_coefficients_error=False

# Closest sep distance
sep_dis = 100 #[m]

# Number of times calculations are repeated. The average of num_rep computation times is used
num_reps = 5 + 1 # plus 1 since 1st run not counted


# RM3
WEC_type = 'RM5'

power_errors_list = []
sep_dis_list = []
solver_list = []
results_list = []
hydrodynamic_coefficient_errors_list = []

N_max = 10
N_WECs_list = np.arange(2,N_max+1,2)
num_WECs = len(N_WECs_list)
print(N_WECs_list)



file_name = f"data_for_NMS_vs_BEM_{WEC_type}_N_max_{N_max}_num_reps_{num_reps}_sea_state_{sea_state_index}.h5"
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
            data_dict[label]=np.zeros((num_WECs))

        data[method]=data_dict

    for n, N_WECs in enumerate(N_WECs_list):
        print(f"Running {N_WECs} WECs")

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
            data[method][data_labels[0]][n] = np.mean(list_of_solvers[m].tracker.runtimes['compute hydrodynamic coefficients'][1:])
            if method!=ground_truth_method:
                # Hydrodynamic coeff error
                data[method][data_labels[1]][n] = np.mean(np.array(list(hydrodynamic_coefficient_errors[method].values())))
                # Power error
                data[method][data_labels[2]][n] = power_errors[method]  
               
functs.save_dict_to_hdf5(data, file_name)

print("Done")