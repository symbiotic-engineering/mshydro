import numpy as np
from WEC_floatingbody_objects import RM3_floatingbody, RM5_floatingbody, CorPower_floatingbody
import sys
sys.path.append("..")
import src.mshydro as msh

# roughly from Sandia RM3 paper
sea_state_1 = {"T_p":6.5/0.858,"H_s":1.75} # Most likely sea state
sea_state_2 = {"T_p":7.5/0.858,"H_s":1.75}
sea_state_3 = {"T_p":8.5/0.858,"H_s":1.75}
sea_states = [sea_state_1, sea_state_2, sea_state_3]

omega_0 = 0.1 # fundamental frequency [rad/s] 
N_omega = 20 # number of frequencies 
omega_end = omega_0 + (N_omega * omega_0) # highest frequency [rad/s]
omegas = np.arange(omega_0, omega_end,omega_0) # vector of frequencies [rad/s]
betas = np.array([0.0]) # wave directions [rad]

h = 100.0 # fluid depth [m]
rho = 1025.0 # fluid density [kg/m^3]
g = 9.81 # acceleration due to gravity [m/s^2]


# From convergence studies
# number of panels
RM3_mesh_size_factor = 0.4
RM5_mesh_size_factor = 0.35
CorPower_mesh_size_factor = 0.35
# number of N_theta=N_h
RM3_N_th = 143
RM5_N_th = 143
CorPower_N_th = 143
# number of incident wave directions
RM3_N_beta = 1
RM5_N_beta = 26
CorPower_N_beta = 1
# truncation order M
RM3_M = 7
RM5_M = 11
CorPower_M = 4

def get_convergence_params(WEC_type):
    if WEC_type=='RM3':
        WEC_floatingbody=RM3_floatingbody
        mesh_size_factor=RM3_mesh_size_factor
        N_th = RM3_N_th
        N_beta = RM3_N_beta
        M = RM3_M
    elif WEC_type=='RM5':
        WEC_floatingbody=RM5_floatingbody
        mesh_size_factor = RM5_mesh_size_factor
        N_th = RM5_N_th
        N_beta = RM5_N_beta
        M = RM5_M
    elif WEC_type=='CorPower':
        WEC_floatingbody=CorPower_floatingbody
        mesh_size_factor=CorPower_mesh_size_factor
        N_th = CorPower_N_th
        N_beta = CorPower_N_beta
        M = CorPower_M
    return WEC_floatingbody, mesh_size_factor, N_th, N_beta, M



# InteractionSolver settings
IMS_max_order = 500
# IMS_conv_perc = 1e-1
IMS_conv_perc = 1e0 # the percent that the diffracted wave
                     # coeffs must converge between orders of scattering [%]
cut_off_perc = None # percent that velocity potential should decay before neglecting interactions between another WEC [%]
cut_off_distance = 600 # distance that interactions are cut off [m]
MBE_max_order = 2 # maximum number of bodies modeled at once for MBE
matrix_product_method='dense'
linear_solve_method='LU'
linear_solve_GMRES_settings=msh.defaultvalues._default_matrix_settings["GMRES_settings"]

# Standard methods
NMS_settings = {'waveform':'cylindrical',
                'multiple_scattering_method':'noniterative',
                'maximum_scattering_order':None,
                'percent_convergence_between_iterations':None,
                'cut_off_distance':None,
                'percent_decay_before_cut_off':None,
                'MBE_max_order':None,
                'matrix_product_method':matrix_product_method,
                'linear_solve_method':linear_solve_method}

IMS_settings = {'waveform':'cylindrical',
                'multiple_scattering_method':'iterative',
                'maximum_scattering_order':IMS_max_order,
                'percent_convergence_between_iterations':IMS_conv_perc,
                'cut_off_distance':None,
                'percent_decay_before_cut_off':None,
                'MBE_max_order':None,
                'matrix_product_method':matrix_product_method,
                'linear_solve_method':None}

# Uncoupled approximation
UA_settings = {'waveform':'cylindrical',
                'multiple_scattering_method':'iterative',
                'maximum_scattering_order':0,
                'percent_convergence_between_iterations':IMS_conv_perc,
                'cut_off_distance':1e-3,
                'percent_decay_before_cut_off':None,
                'MBE_max_order':None,
                'matrix_product_method':matrix_product_method,
                'linear_solve_method':linear_solve_method}

# Point absorber approximation
PAA_settings = {'waveform':'cylindrical',
                'multiple_scattering_method':'iterative',
                'maximum_scattering_order':1,
                'percent_convergence_between_iterations':IMS_conv_perc,
                'cut_off_distance':None,
                'percent_decay_before_cut_off':None,
                'MBE_max_order':None,
                'matrix_product_method':matrix_product_method,
                'linear_solve_method':linear_solve_method}

# Plane wave methods
NMS_PWA_settings = {'waveform':'plane',
                'multiple_scattering_method':'noniterative',
                'maximum_scattering_order':None,
                'percent_convergence_between_iterations':None,
                'cut_off_distance':None,
                'percent_decay_before_cut_off':None,
                'MBE_max_order':None,
                'matrix_product_method':matrix_product_method,
                'linear_solve_method':linear_solve_method}

# Cut-off methods
NMS_IDCA_settings = {'waveform':'cylindrical',
                'multiple_scattering_method':'noniterative',
                'maximum_scattering_order':None,
                'percent_convergence_between_iterations':None,
                'cut_off_distance':cut_off_distance,
                'percent_decay_before_cut_off':cut_off_perc,
                'MBE_max_order':None,
                'matrix_product_method':matrix_product_method,
                'linear_solve_method':linear_solve_method}

NMS_IDCA_GMRES_settings = {'waveform':'cylindrical',
                'multiple_scattering_method':'noniterative',
                'maximum_scattering_order':None,
                'percent_convergence_between_iterations':None,
                'cut_off_distance':cut_off_distance,
                'percent_decay_before_cut_off':cut_off_perc,
                'MBE_max_order':None,
                'matrix_product_method':matrix_product_method,
                'linear_solve_method':'GMRES'}

NMS_IDCA_GMRES_precond_settings = {'waveform':'cylindrical',
                'multiple_scattering_method':'noniterative',
                'maximum_scattering_order':None,
                'percent_convergence_between_iterations':None,
                'cut_off_distance':cut_off_distance,
                'percent_decay_before_cut_off':cut_off_perc,
                'MBE_max_order':None,
                'matrix_product_method':matrix_product_method,
                'linear_solve_method':'GMRES',
                'linear_solve_GMRES_settings':
                {
                "restart": 50,            
                "rtol": 1e-5,
                "atol": 0.0,
                "maxiter": 1000,
                "drop_tol": 1e-4,          
                "fill_factor": 50.0,       
                "diag_pivot_thresh": 0.5,  
                "permc_spec": "COLAMD",
                "precondition":True
                }}




# Many body expansion methods
NMS_MBEA_settings = {'waveform':'cylindrical',
                'multiple_scattering_method':'noniterative',
                'maximum_scattering_order':None,
                'percent_convergence_between_iterations':None,
                'cut_off_distance':None,
                'percent_decay_before_cut_off':None,
                'MBE_max_order':MBE_max_order,
                'matrix_product_method':matrix_product_method,
                'linear_solve_method':linear_solve_method}

NMS_MBEA_3_settings = {'waveform':'cylindrical',
                'multiple_scattering_method':'noniterative',
                'maximum_scattering_order':None,
                'percent_convergence_between_iterations':None,
                'cut_off_distance':None,
                'percent_decay_before_cut_off':None,
                'MBE_max_order':3,
                'matrix_product_method':matrix_product_method,
                'linear_solve_method':linear_solve_method}

NMS_MBEA_IDCA_settings = {'waveform':'cylindrical',
                'multiple_scattering_method':'noniterative',
                'maximum_scattering_order':None,
                'percent_convergence_between_iterations':None,
                'cut_off_distance':cut_off_distance,
                'percent_decay_before_cut_off':cut_off_perc,
                'MBE_max_order':MBE_max_order,
                'matrix_product_method':matrix_product_method,
                'linear_solve_method':linear_solve_method}

NMS_MBEA_3_IDCA_settings = {'waveform':'cylindrical',
                'multiple_scattering_method':'noniterative',
                'maximum_scattering_order':None,
                'percent_convergence_between_iterations':None,
                'cut_off_distance':cut_off_distance,
                'percent_decay_before_cut_off':cut_off_perc,
                'MBE_max_order':3,
                'matrix_product_method':matrix_product_method,
                'linear_solve_method':linear_solve_method}

NMS_MBEA_IDCA_GMRES_settings = {'waveform':'cylindrical',
                'multiple_scattering_method':'noniterative',
                'maximum_scattering_order':None,
                'percent_convergence_between_iterations':None,
                'cut_off_distance':cut_off_distance,
                'percent_decay_before_cut_off':cut_off_perc,
                'MBE_max_order':MBE_max_order,
                'matrix_product_method':matrix_product_method,
                'linear_solve_method':'GMRES'}

NMS_PWA_GMRES_settings = NMS_PWA_settings.copy()
NMS_PWA_GMRES_settings['linear_solve_method'] = 'GMRES'

InteractionSolver_settings = {'UA':UA_settings,
                              'NMS':NMS_settings,
                              'IMS':IMS_settings,
                              'PAA':PAA_settings,
                              'NMS+PWA':NMS_PWA_settings,
                              'NMS+PWA (LU)':NMS_PWA_settings,
                              'NMS+PWA (GMRES)':NMS_PWA_GMRES_settings,
                              'NMS+IDCA':NMS_IDCA_GMRES_settings,
                              'NMS+IDCA (LU)':NMS_IDCA_settings,
                              'NMS+IDCA (GMRES)':NMS_IDCA_GMRES_settings,
                              'NMS+IDCA (precond GMRES)':NMS_IDCA_GMRES_precond_settings,
                              'NMS+MBEA':NMS_MBEA_settings,
                              'NMS+MBEA ($N_\mathrm{b}=2$)':NMS_MBEA_settings,
                              'NMS+MBEA ($N_\mathrm{b}=3$)':NMS_MBEA_3_settings,
                              'NMS+MBEA+IDCA':NMS_MBEA_IDCA_settings,
                              'NMS+MBEA+IDCA ($N_\mathrm{b}=2$)':NMS_MBEA_IDCA_settings,
                              'NMS+MBEA+IDCA ($N_\mathrm{b}=3$)':NMS_MBEA_3_IDCA_settings,} 