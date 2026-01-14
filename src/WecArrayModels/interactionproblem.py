# InteractionProblem Class
import numpy as np
import capytaine as cpt
from .arraymesh import ArrayMesh
from .bodyproperties import BodyProperties
from .fluidenvironment import FluidEnvironment
from .isolatedbodyproperties import IsolatedBodyProperties
from .arraylayout import ArrayLayout
from .bodyproperties import BodyProperties
from .equations import *
from scipy.linalg import block_diag


class InteractionProblem:

    def __init__(self,
                 arraylayout:ArrayLayout,
                 fluidenvironment:FluidEnvironment,
                 isolatedbodyproperties:IsolatedBodyProperties,
                 bodyproperties:BodyProperties,
                 arraymesh:ArrayMesh,
                 body_prop_assignment=None,
                 global_isolated_added_mass=None,
                 global_isolated_damping=None,
                 global_rad_wave_coefs_list=None,
                 global_force_transfer_matrix=None,
                 global_diffraction_transfer_matrix=None
                 ):
        
        # instance variables
        self.arraylayout = arraylayout
        self.fluidenvironment = fluidenvironment
        self.isolatedbodyproperties = isolatedbodyproperties
        self.bodyproperties = bodyproperties
        self.arraymesh = arraymesh
        self.body_prop_assignment = body_prop_assignment
        self.global_isolated_added_mass = global_isolated_added_mass
        self.global_isolated_damping = global_isolated_damping
        self.global_rad_wave_coefs_list = global_rad_wave_coefs_list
        self.global_force_transfer_matrix = global_force_transfer_matrix
        self.global_diffraction_transfer_matrix = global_diffraction_transfer_matrix

    def get_global_matrices(self):

        #unpack
        arraylayout = self.arraylayout
        isolatedbodyproperties = self.isolatedbodyproperties
        RadiationCharacteristics = isolatedbodyproperties.RadiationCharacteristics
        DiffractionCharacteristics = isolatedbodyproperties.DiffractionCharacteristics
        a_j_list = RadiationCharacteristics['Added_Mass']
        b_j_list = RadiationCharacteristics['Radiation_Damping']
        a_R_qj_i_list = RadiationCharacteristics['Radiated_Wave_Coefficients']
        G_i_list = DiffractionCharacteristics['Force_Transfer_Matrices']
        D_i_list = DiffractionCharacteristics['Diffraction_Transfer_Matrices']



        uniquebodies = isolatedbodyproperties.isolatedbodyproblem.uniquebodies
        bodyproperties = self.bodyproperties
        arraymesh = self.arraymesh
        name_list = bodyproperties.name_list
        cm_list = bodyproperties.cm_list
        dof_list = bodyproperties.dof_list
        rot_cen_list = bodyproperties.rot_cen_list
        og_meshes = arraymesh.og_meshes 
        og_lids = arraymesh.og_lids




        # number of WECs in array
        N = len(arraylayout.X)

        # number of unique WECs
        N_uniq = len(uniquebodies)

        # assign each WEC in the array the isolated body properties for a specific isolated body
        body_prop_assignment = []
        for n in range(N):

            all_body_props = [name_list[n], cm_list[n], rot_cen_list[n], dof_list[n], og_meshes[n].vertices, og_lids[n].vertices]
            # print(all_body_props)

            for n_uniq in range(N_uniq):

                unique_body_props = [[uniquebodies[n_uniq].name], 
                                    uniquebodies[n_uniq].center_of_mass, 
                                    uniquebodies[n_uniq].rotation_center,
                                    list(uniquebodies[n_uniq].dofs.keys()),
                                    uniquebodies[n_uniq].mesh.vertices,
                                    uniquebodies[n_uniq].lid_mesh.vertices]  
                # print(unique_body_props)                   

                if props_match(all_body_props, unique_body_props): #this is a function in equations.py that checks each element

                    body_prop_assignment.append(n_uniq)
        self.body_prop_assignment




        #Now construct global matrices 
        global_added_mass_list = []
        global_damping_list = []
        global_rad_wave_coefs_list = []
        global_force_transfer_list = []
        global_diffraction_transfer_list = []



        for n in range(N):
            global_added_mass_list.append(a_j_list[body_prop_assignment[n]])
            global_damping_list.append(b_j_list[body_prop_assignment[n]])
            global_rad_wave_coefs_list.append(a_R_qj_i_list[body_prop_assignment[n]])
            global_force_transfer_list.append(G_i_list[body_prop_assignment[n]])
            global_diffraction_transfer_list.append(D_i_list[body_prop_assignment[n]])


        # print(global_force_transfer_list)
        added_mass_2d = [arr.squeeze() for arr in global_added_mass_list]
        self.global_isolated_added_mass = block_diag(*added_mass_2d)

        damping_2d = [arr.squeeze() for arr in global_damping_list]
        self.global_isolated_damping = block_diag(*damping_2d)     
        
        # self.global_rad_wave_coefs_matrix = np.hstack(global_rad_wave_coefs_list)
        self.global_rad_wave_coefs_list = global_rad_wave_coefs_list

        self.global_force_transfer_matrix = np.vstack(global_force_transfer_list)

        dif_2d = [arr.squeeze() for arr in global_diffraction_transfer_list]
        self.global_diffraction_transfer_matrix = block_diag(*dif_2d) 






    

        