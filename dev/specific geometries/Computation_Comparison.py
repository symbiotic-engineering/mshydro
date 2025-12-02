import numpy as np
from scipy import optimize
from Multiple_Scattering import *
from Capytaine_Array import *
import logging
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
plt.rcParams['font.family'] = 'serif'
plt.rcParams['text.usetex'] = True
# logging.getLogger('capytaine').setLevel(logging.ERROR)

# Environment parameters
h = 100 # water depth [m]
g = 9.81 # acceleration due to gravity [m/s**s]
omega = 1 # wave frequency [rad/s]
beta = np.pi/3 # angle of incident wave with respect to global coordinate system [rad]

# Matrix dimensions
M = 10 # truncation order

# WEC parameters (so far only homogeneous arrays all with same DOF)
geometry = {
    'shape': 'vertical_cylinder',
    'center': (0,0,0),
    'length': 20,
    'radius': 5,
    'faces_max_radius': 0.4
    }

N_WEC = 2
N_WEC_vec = np.arange(2, N_WEC+1)

IMS_time_vec = np.zeros_like(N_WEC_vec, dtype=float)
NMS_time_vec = np.zeros_like(N_WEC_vec, dtype=float)
BEM_time_vec = np.zeros_like(N_WEC_vec, dtype=float)

num_reps = 10 # number of times computations repeated for each value of N_WEC_vec
max_num_WECs_BEM = 7 # max number of WECs modeled using BEM

results = []


for i in range(len(N_WEC_vec)):

    # Number of WECs
    N = N_WEC_vec[i]
    print('Modeling ',N,' WECs')

    # Degrees of freedom
    DOF = np.zeros((N,6)) #surge, sway, heave, roll, pitch, yaw
    DOF[:,2] = 1 # add heave dof

    # Define layout of array
    gamma = np.zeros((N,1)) # vector of angles describing the orientation of each WEC with respect to the gloabl coordinate system [rad]
    sep_dis = 50 # separation distance between each WEC [m]
    X = np.arange(N) * sep_dis
    Y = np.arange(N) * 0

    print('Running IMS')
    # Iterative MS
    time_vec_temp = np.zeros(num_reps)
    for ii in range(len(time_vec_temp)):
        start_time = time.time()
        MS_version = 'iterative'
        F_ex_global, A_global, B_global, num_panels = get_hydrodynamic_coefficients(geometry, DOF, X, Y, gamma, h, omega, beta, M,
                                                                                    MS_version, save_isolated_props=True, use_saved_isolated_props=True) 
        end_time = time.time()
        time_vec_temp[ii] = end_time - start_time
    IMS_time_vec[i] = np.mean(time_vec_temp)

    print('Running NMS')
    # Noniterative MS
    time_vec_temp = np.zeros(num_reps)
    for ii in range(len(time_vec_temp)):
        start_time = time.time()
        MS_version = 'noniterative'
        F_ex_global, A_global, B_global, num_panels = get_hydrodynamic_coefficients(geometry, DOF, X, Y, gamma, h, omega, beta, M,
                                                                                    MS_version, save_isolated_props=True, use_saved_isolated_props=True)
        end_time = time.time()
        time_vec_temp[ii] = end_time - start_time
    NMS_time_vec[i] = np.mean(time_vec_temp)


    if N <= max_num_WECs_BEM:
        print('Running BEM')
        # BEM
        time_vec_temp = np.zeros(num_reps)
        for ii in range(len(time_vec_temp)):
            start_time = time.time()
            MS_version = 'noniterative'
            F_ex_vec, K_mat, M_mat, A_mat, B_mat = get_hydrodynamic_coefficients_CPT(X,Y,beta,omega,h,geometry,DOF)
            end_time = time.time()
            time_vec_temp[ii] = end_time - start_time
        BEM_time_vec[i] = np.mean(time_vec_temp[1:]) # exclude first run

    # Save mean times for this iteration
    results.append({
        "N_WEC": N,
        "IMS_mean": IMS_time_vec[i],
        "NMS_mean": NMS_time_vec[i],
        "BEM_mean": BEM_time_vec[i] if N <= max_num_WECs_BEM else None
    })

    # Optionally write to CSV each iteration (safer if long runs)
    pd.DataFrame(results).to_csv("mean_times.csv", index=False)

plt.rcParams['font.family'] = 'serif'
plt.rcParams['text.usetex'] = True
colors = {
"pure_black": "#000000",
"dark_gray": "#252525",
"medium_gray": "#676767",
"pure_white": "#ffffff",
"midnight_navy": "#171723",
"deep_teal": "#004949",
"cyan_teal": "#009999",
"bright_green": "#22cf22",
"deep_purple": "#490092",
"royal_blue": "#006ddb",
"lavender": "#b66dff",
"hot_pink": "#ff6db6",
"crimson_red": "#920000",
"burnt_orange": "#8f4e00",
"vivid_orange": "#db6d00",
"soft_yellow": "#ffdf4d"
}

l_width = 2
m_size = 6
lab_size = 20
leg_size = 12

# IMS
IMS_coeffs = np.polyfit(N_WEC_vec, IMS_time_vec, 2)  # Degree 
IMS_fit = np.poly1d(IMS_coeffs)
N_WEC_smooth = np.linspace(np.min(N_WEC_vec), np.max(N_WEC_vec), 500)  
IMS_fit_values = IMS_fit(N_WEC_smooth)

# NMS
NMS_coeffs = np.polyfit(N_WEC_vec, NMS_time_vec, 4)  # Degree 
NMS_fit = np.poly1d(NMS_coeffs)
N_WEC_smooth = np.linspace(np.min(N_WEC_vec), np.max(N_WEC_vec), 500)  
NMS_fit_values = NMS_fit(N_WEC_smooth)

# BEM
BEM_coeffs = np.polyfit(N_WEC_vec[:max_num_WECs_BEM-1], BEM_time_vec[:max_num_WECs_BEM-1], 3)  # Degree 
BEM_fit = np.poly1d(BEM_coeffs)
N_WEC_smooth = np.linspace(np.min(N_WEC_vec), np.max(N_WEC_vec), 500)  
BEM_fit_values = BEM_fit(N_WEC_smooth)


fig, ax = plt.subplots(figsize=(5, 4))
# IMS
ax.plot(N_WEC_vec,
        IMS_time_vec,
        marker='o',
        linestyle='none',
        color=colors["royal_blue"],
        label='IMS',
        linewidth=l_width,
        markersize=m_size,
        zorder=3)
ax.plot(N_WEC_smooth,
        IMS_fit_values,
        marker='none',
        linestyle='-',
        color=colors["royal_blue"],
        label='Quadratic Fit',
        linewidth=l_width,
        markersize=m_size,
        zorder=3)
# NMS
ax.plot(N_WEC_vec,
        NMS_time_vec,
        marker='D',
        linestyle='none',
        color=colors["vivid_orange"],
        label='NMS',
        linewidth=l_width,
        markersize=m_size,
        zorder=2)
ax.plot(N_WEC_smooth,
        NMS_fit_values,
        marker='none',
        linestyle='-',
        color=colors["vivid_orange"],
        label='Quartic Fit',
        linewidth=l_width,
        markersize=m_size,
        zorder=2)
# BEM
# ax.plot(N_WEC_vec,
#         BEM_time_vec,
#         marker='s',
#         linestyle='none',
#         color=colors["crimson_red"],
#         label='BEM',
#         linewidth=l_width,
#         markersize=m_size,
#         zorder=1)
# ax.plot(N_WEC_smooth,
#         BEM_fit_values,
#         marker='none',
#         linestyle='-',
#         color=colors["crimson_red"],
#         label='Cubic Fit',
#         linewidth=l_width,
#         markersize=m_size,
#         zorder=1)

# ax.set_yscale('log')  
ax.set_xlabel("Number of WECs",fontsize=lab_size)
ax.set_ylabel("Computation Time [s]",fontsize=lab_size)
# ax.set_title("Noniterative Multiple Scattering",fontsize=22)
ax.legend(fontsize=leg_size, frameon=False, loc="upper left")
fig.savefig('Computation_Comparison_IMS_NMS_optimized.jpg', format='jpeg', dpi=300, bbox_inches='tight')