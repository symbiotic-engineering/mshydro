# IsolatedBodySolver Class
from .utils import log_runtime
import numpy as np
import capytaine as cpt
from .arraymesh import ArrayMesh
from .bodyproperties import BodyProperties
from .fluidenvironment import FluidEnvironment
from .isolatedbodyproblem import IsolatedBodyProblem # type: ignore
from .constants import g # type: ignore
from .equations import get_k_0, get_force_and_diffraction_transfer_matrices, get_isolated_radiation_properties # type: ignore

class IsolatedBodySolver:


    def __init__(self):
        self.runtimes = {}


    def RadiationSolve(self, isolatedbodyproblem:IsolatedBodyProblem, M, N_theta, N_h):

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
            a_j, b_j, a_R_qj_i = get_isolated_radiation_properties(isolated_body, omega, M, k_0, h, g, N_theta, N_h) #kernal issue rn, assume it works and put into .py file
            a_j_list.append(a_j)
            b_j_list.append(b_j)
            a_R_qj_i_list.append(a_R_qj_i)
        
        RadiationCharacteristics = {'Added_Mass':a_j_list, 'Radiation_Damping': b_j_list, 'Radiated_Wave_Coefficients':a_R_qj_i_list}
        
        return RadiationCharacteristics

    def DiffractionSolve(self, isolatedbodyproblem:IsolatedBodyProblem, M, N_theta, N_h, num_beta, z_axisymmetry):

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
            G_i, D_i = get_force_and_diffraction_transfer_matrices(isolated_body, M, h, k_0, omega, g, N_theta, N_h, num_beta, z_axisymmetry)
            G_i_list.append(G_i)
            D_i_list.append(D_i)

        DiffractionCharacteristics = {'Force_Transfer_Matrices' : G_i_list, 'Diffraction_Transfer_Matrices' : D_i_list}

        return DiffractionCharacteristics

    # def get_isolated
        
        