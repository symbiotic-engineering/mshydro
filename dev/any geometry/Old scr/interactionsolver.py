# InteractionSolver Class
# CapytaineSolver Class
from .utils import log_runtime
import numpy as np
from scipy.special import hankel2e 
from scipy import optimize
import capytaine as cpt
import time
import hashlib
import json
import pickle
import os
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import csr_matrix

from .interactionproblem import InteractionProblem
from .equations import *
from .constants import *

class InteractionSolver:

    def __init__(self):
        # Create a dictionary to hold the durations of each solve
        self.runtimes = {}
    
    @log_runtime
    def RadiationSolve(self,
                       interactionproblem:InteractionProblem,
                       settings:dict):
        
        #unpack
        omega = interactionproblem.fluidenvironment.omega
        h = interactionproblem.fluidenvironment.h
        a_A_qj_global = interactionproblem.global_rad_wave_coefs_list
        A_j = interactionproblem.global_isolated_added_mass
        B_j = interactionproblem.global_isolated_damping
        G_global = interactionproblem.global_force_transfer_matrix
        D_global = interactionproblem.global_diffraction_transfer_matrix
        arraylayout = interactionproblem.arraylayout
        X = arraylayout.X
        Y = arraylayout.Y
        gamma = arraylayout.gamma
        beta = interactionproblem.fluidenvironment.beta
        dof_list = interactionproblem.bodyproperties.dof_list

        M = int((len(a_A_qj_global[0][:,0])-1)/2)
        N = len(X)
        Q_i_list = np.array([len(dofs) for dofs in dof_list], dtype=int)
        Q = np.sum(Q_i_list)

        # Assign cut-off distance
        cutoff = settings.get('cut-off distance')
        percent = settings.get('percent decay before cutting-off')
        if cutoff is None and percent is None:
            cut_off_distance=None # no cut-off
            max_radial_dim_list = None
            percent_decay = None
        elif cutoff is not None and percent is None:
            cut_off_distance=settings['cut-off distance'] # specifiy cut-off distance directly
            max_radial_dim_list = None 
            percent_decay = None
        elif percent is not None:
            mesh_list = interactionproblem.arraymesh.mesh_list
            max_radial_dim_list = [] # specifiy cut-off distance through percent decay of      
            for mesh in mesh_list:
                max_radial_dim_list.append(get_max_radial_dim(mesh))            
            cut_off_distance = None 
            percent_decay = settings['percent decay before cutting-off']
            if cutoff is not None:
                print("Using percent decay before cutting-off instead of cut-off distance")      

        # general calcs
        k_0 = get_k_0(h,g,omega)
        a_P_global = get_ambient_incident_wave_coeffs(N, M, beta, k_0, X, Y)
        T_global = get_global_transformation_matrix(X, Y, k_0, N, M, cut_off_distance, max_radial_dim_list, percent_decay)
        a_A_qj_global = get_global_radiated_wave_coeffs(a_A_qj_global, T_global, N, M, Q, Q_i_list)


        if 'array interactions' not in settings or True==settings['array interactions']:

            if 'waveform' not in settings or 'cylindrical'==settings['waveform']: # general cylindrical wave form for scattered and radiaterd waves

                D_global_times_T_global = get_D_global_times_T_global(D_global, T_global, N, M, CSR=False)     

                if settings['version'] == 'noniterative':
                    # print('NMS Rad')
                    reuse_LU = settings['reuse LU']
                    lu, piv = get_LU_decomp_DT(D_global_times_T_global, N, M)
                    a_D_qj_global = get_diffracted_wave_coeffs_for_rad_force_NMS(lu, piv, D_global_times_T_global, D_global, a_A_qj_global, N, M, Q, reuse_LU)
                    A_global, B_global = get_added_mass_and_damping_matrices_NMS(a_A_qj_global, T_global, a_D_qj_global,
                                                                                G_global, A_j, B_j, omega, N, M, Q, Q_i_list)  
                    max_order_s_rad_vec = None 
                    

                elif settings['version'] == 'iterative':
                    # print('IMS Rad')
                    max_s = settings['maximum order of scattering']
                    perc_conv = settings['percent convergence']
                    A_global, B_global, max_order_s_rad_vec = get_added_mass_and_damping_matrices_IMS(D_global_times_T_global, a_A_qj_global, A_j, B_j, omega, Q_i_list, Q,
                                                                            N, M, D_global, T_global, G_global, max_s, perc_conv, CSR=False)
                    
            elif 'plane'==settings['waveform']: # plane wave form for scattered and radiated waves
                
                L_ij_mat, alpha_ij_mat = get_L_ij_and_alpha_ij(X, Y, N)
                E_global_mat = get_E_global(N, M, alpha_ij_mat)
                D_P_global_mat = get_D_P_global(k_0, M, L_ij_mat, alpha_ij_mat, D_global, cut_off_distance, max_radial_dim_list, percent_decay)
                D_P_global_times_E_global_mat = get_D_P_global_times_E_global(E_global_mat, D_P_global_mat, CSR=False)
                    
                if settings['version'] == 'noniterative':
                    # print('PWA NMS Rad')
                    lu, piv = get_LU_decomp_D_P_E(D_P_global_times_E_global_mat, N)
                    a_I_qj_PWA = get_PWA_incident_coeffs_for_rad_force_NMS(lu, piv, D_P_global_mat, a_A_qj_global, N, E_global_mat)
                    A_global, B_global = get_added_mass_and_damping_matrices_NMS_PWA(a_A_qj_global, a_I_qj_PWA, G_global, A_j, B_j, omega, N, M, Q, Q_i_list)
                    max_order_s_rad_vec = None

                elif settings['version'] == 'iterative':
                    # print('PWA IMS Rad')
                    max_s = settings['maximum order of scattering']
                    perc_conv = settings['percent convergence']
                    A_global, B_global, max_order_s_rad_vec = get_added_mass_and_damping_matrices_IMS_PWA(D_P_global_times_E_global_mat, a_A_qj_global, A_j, B_j, omega, Q_i_list, Q,
                                                                            N, M, D_P_global_mat, E_global_mat, G_global, max_s, perc_conv, CSR=False)
        elif settings['array interactions']==False: # WECs are hydrodynamically uncoupled
            A_global = A_j
            B_global = B_j
            max_order_s_rad_vec = None

        return A_global, B_global, max_order_s_rad_vec
    



    @log_runtime
    def DiffractionSolve(self,
                       interactionproblem:InteractionProblem,
                       settings:dict):
        
        #unpack
        omega = interactionproblem.fluidenvironment.omega
        h = interactionproblem.fluidenvironment.h
        a_A_qj_global = interactionproblem.global_rad_wave_coefs_list
        A_j = interactionproblem.global_isolated_added_mass
        B_j = interactionproblem.global_isolated_damping
        G_global = interactionproblem.global_force_transfer_matrix
        D_global = interactionproblem.global_diffraction_transfer_matrix
        arraylayout = interactionproblem.arraylayout
        X = arraylayout.X
        Y = arraylayout.Y
        gamma = arraylayout.gamma
        beta = interactionproblem.fluidenvironment.beta
        dof_list = interactionproblem.bodyproperties.dof_list

        M = int((len(a_A_qj_global[0][:,0])-1)/2)
        N = len(X)
        Q_i_list = np.array([len(dofs) for dofs in dof_list], dtype=int)
        Q = np.sum(Q_i_list)

        # Assign cut-off distance
        cutoff = settings.get('cut-off distance')
        percent = settings.get('percent decay before cutting-off')
        if cutoff is None and percent is None:
            cut_off_distance=None # no cut-off
            max_radial_dim_list = None
            percent_decay = None
        elif cutoff is not None and percent is None:
            cut_off_distance=settings['cut-off distance'] # specifiy cut-off distance directly
            max_radial_dim_list = None 
            percent_decay = None
        elif percent is not None:
            mesh_list = interactionproblem.arraymesh.mesh_list
            max_radial_dim_list = [] # specifiy cut-off distance through percent decay of      
            for mesh in mesh_list:
                max_radial_dim_list.append(get_max_radial_dim(mesh))            
            cut_off_distance = None 
            percent_decay = settings['percent decay before cutting-off']
            if cutoff is not None:
                print("Using percent decay before cutting-off instead of cut-off distance")   

        # general calcs
        k_0 = get_k_0(h,g,omega)
        a_P_global = get_ambient_incident_wave_coeffs(N, M, beta, k_0, X, Y)
        T_global = get_global_transformation_matrix(X, Y, k_0, N, M, cut_off_distance, max_radial_dim_list, percent_decay)


        if 'array interactions' not in settings or True==settings['array interactions']:

            if 'waveform' not in settings or 'cylindrical'==settings['waveform']: # general cylindrical wave form for scattered and radiaterd waves
                    
                D_global_times_T_global = get_D_global_times_T_global(D_global, T_global, N, M, CSR=False)
                
                if settings['version'] == 'noniterative':
                    # print('NMS Diff')
                    reuse_LU = settings['reuse LU']
                    lu, piv = get_LU_decomp_DT(D_global_times_T_global, N, M)
                    a_D_vec = get_diffracted_wave_coeffs_for_ex_force_NMS(lu, piv, D_global, a_P_global, N, M)
                    F_ex_global = get_excitation_force_vector_NMS(T_global, a_P_global, a_D_vec, G_global, Q, Q_i_list, N, M)
                    max_order_s_diff = None
                
                elif settings['version'] == 'iterative':
                    # print('IMS Diff')
                    max_s = settings['maximum order of scattering']
                    perc_conv = settings['percent convergence']
                    F_ex_global, max_order_s_diff = get_excitation_force_vector_IMS(D_global_times_T_global, D_global, a_P_global, T_global, G_global, Q, Q_i_list, N, M, max_s, perc_conv, CSR=False)
            
            elif 'plane'==settings['waveform']: # plane wave form for scattered and radiated waves

                L_ij_mat, alpha_ij_mat = get_L_ij_and_alpha_ij(X, Y, N)
                E_global_mat = get_E_global(N, M, alpha_ij_mat)
                D_P_global_mat = get_D_P_global(k_0, M, L_ij_mat, alpha_ij_mat, D_global, cut_off_distance, max_radial_dim_list, percent_decay)
                D_P_global_times_E_global_mat = get_D_P_global_times_E_global(E_global_mat, D_P_global_mat, CSR=True)
                    
                if settings['version'] == 'noniterative':
                    # print('PWA NMS Diff')
                    lu, piv = get_LU_decomp_D_P_E(D_P_global_times_E_global_mat, N)
                    a_I_PWA = get_PWA_incident_coeffs_for_ex_force_NMS(lu, piv, D_P_global_mat, a_P_global, E_global_mat)
                    F_ex_global = get_excitation_force_vector_NMS_PWA(a_I_PWA, a_P_global, G_global, Q, Q_i_list, N, M)
                    max_order_s_diff = None

                elif settings['version'] == 'iterative':
                    # print('PWA IMS Diff')
                    max_s = settings['maximum order of scattering']
                    perc_conv = settings['percent convergence']
                    F_ex_global, max_order_s_diff = get_excitation_force_vector_IMS_PWA(D_P_global_times_E_global_mat, D_P_global_mat, E_global_mat, a_P_global, G_global, Q, Q_i_list, N, M, max_s, perc_conv, CSR=False)
        
        elif settings['array interactions']==False: # WECs are hydrodynamically uncoupled

            F_ex_global = np.zeros((Q,1), dtype=np.complex128)
            prev_index = 0
            for i in range(N): 
                Q_i = Q_i_list[i]
                F_ex_global[prev_index:prev_index+Q_i,:] = G_global[prev_index:prev_index+Q_i,:] @ a_P_global[i*(2*M+1):(i+1)*(2*M+1)]
                prev_index = prev_index + Q_i
            max_order_s_diff = None

        return F_ex_global, max_order_s_diff
    
    
    
    








        

            
            

        