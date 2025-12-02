import numpy as np
from scipy.special import hankel1 # replace with exponential scaled version
from scipy.special import hankel2 # replace with exponential scaled version
from scipy.special import iv as besseli # replace with exponential scaled version
from scipy.special import kv as besselk # replace with exponential scaled version
import xarray as xr
from scipy import optimize
from Noniterative_MS import *
from Capytaine_Array import *
import logging
import pandas as pd
import matplotlib.pyplot as plt
# from matplotlib import rcParams
# plt.rcParams['font.family'] = 'serif'
# plt.rcParams['text.usetex'] = True
logging.getLogger('capytaine').setLevel(logging.ERROR)

# Environment parameters
h = 100 # water depth [m]
g = 9.81 # acceleration due to gravity [m/s**s]
omega = 0.75 # wave frequency [rad/s]
beta = 0 # angle of incident wave with respect to global coordinate system [rad]

# Matrix dimensions
M = 5 # truncation order
N = 2 # number of WECs

# Degrees of freedom
DOF = np.zeros((N,6)) #surge, sway, heave, roll, pitch, yaw
DOF[:,2] = 1 # add heave dof
print(DOF)

# Define layout of array
gamma = np.zeros((N,1)) # vector of angles describing the orientation of each WEC with respect to the gloabl coordinate system [rad]
sep_dis = 50 # separation distance between each WEC [m]
X = np.arange(N) * sep_dis
Y = np.arange(N) * 0

g = 9.81
N = len(DOF[:,0]) # number of bodies
Q_j = np.sum(DOF == 1, axis=1) # number of DOF (the value of the element) for each body (the number of the column)
Q = int(np.sum(Q_j)) # total number of DOF of entire array
Q_j = int(Q_j[0])

N_theta = 2
N_h = 2 
k_0 = get_k_0(h,g,omega)


max_r_vals = np.linspace(0.1, 0.5, 10)
num_vals = len(max_r_vals)
A_j_vals = np.zeros((Q_j,Q_j,num_vals))
B_j_vals = np.zeros((Q_j,Q_j,num_vals))



for i in range(num_vals):
    # WEC parameters (so far only homogeneous arrays all with same DOF)
    geometry = {
        'shape': 'vertical_cylinder',
        'center': (0,0,0),
        'length': 20,
        'radius': 5,
        'faces_max_radius': max_r_vals[i]
        }
    mesh, isolated_body, num_panels = get_isolated_body_and_mesh(geometry, DOF, show_body=False)
    A_j, B_j, a_R_qj_global = get_isolated_radiation_properties(geometry, isolated_body, omega, N, M, Q, Q_j, k_0, h, g, N_theta, N_h)
    A_j_vals[:,:,i] = np.real(A_j[0][0][0])
    B_j_vals[:,:,i] = np.real(B_j[0][0][0])

print(A_j_vals)

# Colors from https://lospec.com/palette-list/colorblind-16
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
lab_size = 13
leg_size = 12


# Added Mass
fig, ax = plt.subplots(figsize=(6,6))
ax.plot(max_r_vals,
        A_j_vals.reshape(max_r_vals.shape)/1000,
        marker='^',
        linestyle='-',
        color=colors['royal_blue'],
        label='Isolated Body',
        linewidth=l_width,
        markersize=m_size)
ax.legend(loc='best', fontsize=leg_size, frameon=False)
ax.set_xlim([np.min(max_r_vals), np.max(max_r_vals)])
ax.set_ylabel('Added Mass [kN/m$\mathrm{s}^2$]', fontsize=lab_size)        
ax.set_xlabel('Face Max Radius', fontsize=lab_size)
plt.show()

# Damping
fig, ax = plt.subplots(figsize=(6,6))
ax.plot(max_r_vals,
        B_j_vals.reshape(max_r_vals.shape)/1000,
        marker='^',
        linestyle='-',
        color=colors['royal_blue'],
        label='Isolated Body',
        linewidth=l_width,
        markersize=m_size)
ax.legend(loc='best', fontsize=leg_size, frameon=False)
ax.set_xlim([np.min(max_r_vals), np.max(max_r_vals)])
ax.set_ylabel('Radiation Damping [kN/ms]', fontsize=lab_size)        
ax.set_xlabel('Face Max Radius', fontsize=lab_size)
plt.show()