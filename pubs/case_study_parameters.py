import numpy as np

# roughly from Sandia RM3 paper
sea_state_1 = {"T_p":6.5,"H_s":1.75}
sea_state_2 = {"T_p":7.5,"H_s":1.75}
sea_state_3 = {"T_p":8.5,"H_s":1.75}

omega_0 = 0.1 # fundamental frequency [rad/s] 
N_omega = 20 # number of frequencies 
omega_end = omega_0 + (N_omega * omega_0) # highest frequency [rad/s]
omegas = np.arange(omega_0, omega_end,omega_0) # vector of frequencies [rad/s]


h = 100.0 # fluid depth [m]
rho = 1000.0 # fluid density [kg/m^3]
g = 9.81 # acceleration due to gravity [m/s^2]