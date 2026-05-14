# IsolatedBodySolver Class
from .utils import log_runtime
import numpy as np
import capytaine as cpt
from .arraymesh import ArrayMesh
from .bodyproperties import BodyProperties
from .fluidenvironment import FluidEnvironment
from .isolatedbodyproblem import IsolatedBodyProblem 
from .constants import g 
from .equations import *

class IsolatedBodySolver:


    def __init__(self):
        self.runtimes = {}

    @log_runtime
    def RadiationSolve(self, 
                       isolatedbodyproblem:IsolatedBodyProblem, 
                       M, 
                       N_theta, 
                       N_h, 
                       save_isolated_props = True, 
                       use_saved_isolated_props = True):

        #unpack
        h = isolatedbodyproblem.fluidenvironment.h
        omega = isolatedbodyproblem.fluidenvironment.omega
        floating_body_list = isolatedbodyproblem.uniquebodies
        N_uniq = len(floating_body_list)

        # solve dispersion relation
        k_0 = get_k_0(h,g,omega)        

        #Get added mass matrix, damping matrix, and radiation wave coefficient vector for each unique body
        a_j_list = []
        b_j_list = []
        a_R_qj_i_list = []
        for n in range(N_uniq):
            isolated_body = floating_body_list[n]

            # everything that determines the isolated by properties of the nth WEC
            data = [isolatedbodyproblem.uniquebodies[n].mesh.vertices,
                    isolatedbodyproblem.uniquebodies[n].center_of_mass,
                    isolatedbodyproblem.uniquebodies[n].active_dofs,
                    isolatedbodyproblem.uniquebodies[n].rotation_center,
                    isolatedbodyproblem.fluidenvironment.h,
                    isolatedbodyproblem.fluidenvironment.omega,
                    [M, N_theta, N_h]] 
            
            signature = compute_signature(data)

            # If user wants to use saved isolated body properties and these exact isolated body properties have been saved before
            if use_saved_isolated_props:
                cached = load_results(signature, CACHE_DIR_rad)
                if cached is not None:
                    # print("Loaded cached isolated radiation properties.")
                    a_j = cached['a_j']
                    b_j = cached['b_j']
                    a_R_qj_i = cached['a_R_qj_i']
                else:
                    # If not already saved, compute normally 
                    # print('No cached isolated radiation properties. Computing isolated radiation properties.')
                    a_j, b_j, a_R_qj_i = get_isolated_radiation_properties(isolated_body, omega, M, k_0, h, g, N_theta, N_h)
            else:
                # If do not want to use saved, compute normally
                # print('Computing isolated radiation properties.')
                a_j, b_j, a_R_qj_i = get_isolated_radiation_properties(isolated_body, omega, M, k_0, h, g, N_theta, N_h)
            
            a_j_list.append(a_j)
            b_j_list.append(b_j)
            a_R_qj_i_list.append(a_R_qj_i)


            # Save if requested
            if save_isolated_props:
                results = {
                    'a_R_qj_i': a_R_qj_i,
                    'a_j': a_j,
                    'b_j': b_j
                }
                save_results(signature, results, CACHE_DIR_rad)
                # print("Isolated radiation properties saved.")
            # else:
            #     print("Isolated radiation properties not saved.")
        
        RadiationCharacteristics = {'Added_Mass':a_j_list, 'Radiation_Damping': b_j_list, 'Radiated_Wave_Coefficients':a_R_qj_i_list}
        
        return RadiationCharacteristics

    @log_runtime
    def DiffractionSolve(self,
                         isolatedbodyproblem:IsolatedBodyProblem,
                         M,
                         N_theta,
                         N_h,
                         num_beta,
                         z_axisymmetry = False,
                         save_isolated_props = True, 
                         use_saved_isolated_props = True):

        #unpack
        h = isolatedbodyproblem.fluidenvironment.h
        omega = isolatedbodyproblem.fluidenvironment.omega
        floating_body_list = isolatedbodyproblem.uniquebodies
        N_uniq = len(floating_body_list)

        # solve dispersion relation
        k_0 = get_k_0(h,g,omega) 

        # Get diffraction stransfer and force transfer matrices for each unique body
        G_i_list = []
        D_i_list = []
        for n in range(N_uniq):
            isolated_body = floating_body_list[n]
            # everything that determines the isolated by properties of the nth WEC
            data = [isolatedbodyproblem.uniquebodies[n].mesh.vertices,
                    isolatedbodyproblem.uniquebodies[n].center_of_mass,
                    isolatedbodyproblem.uniquebodies[n].active_dofs,
                    isolatedbodyproblem.uniquebodies[n].rotation_center,
                    isolatedbodyproblem.fluidenvironment.h,
                    isolatedbodyproblem.fluidenvironment.omega,
                    [M, N_theta, N_h]] 
            
            signature = compute_signature(data)

            # If user wants to use saved isolated body properties and these exact isolated body properties have been saved before
            if use_saved_isolated_props:
                cached = load_results(signature, CACHE_DIR_dif)
                if cached is not None:
                    # print("Loaded cached isolated diffraction properties.")
                    G_i = cached['G_i']
                    D_i = cached['D_i']
                else:
                    # If not already saved, compute normally 
                    # print('No cached isolated diffraction properties. Computing isolated diffraction properties.')
                    G_i, D_i = get_force_and_diffraction_transfer_matrices(isolated_body, M, h, k_0, omega, g, N_theta, N_h, num_beta, z_axisymmetry)
            else:
                # If do not want to use saved, compute normally
                # print('Computing isolated diffraction properties.')
                G_i, D_i = get_force_and_diffraction_transfer_matrices(isolated_body, M, h, k_0, omega, g, N_theta, N_h, num_beta, z_axisymmetry)
            
            G_i_list.append(G_i)
            D_i_list.append(D_i)


            # Save if requested
            if save_isolated_props:
                results = {
                    'G_i': G_i,
                    'D_i': D_i
                }
                save_results(signature, results, CACHE_DIR_dif)
                # print("Isolated diffraction properties saved.")
            # else:
            #     print("Isolated diffraction properties not saved.")

        DiffractionCharacteristics = {'Force_Transfer_Matrices' : G_i_list, 'Diffraction_Transfer_Matrices' : D_i_list}
        # print(f"G_i_list {G_i_list}")
        # print(f"D_i_list {D_i_list}")
        return DiffractionCharacteristics


        
        