# IsolatedBodyProblem Class
import numpy as np
import capytaine as cpt
from .arraymesh import ArrayMesh
from .bodyproperties import BodyProperties
from .fluidenvironment import FluidEnvironment


class IsolatedBodyProblem:

    def __init__(self,
                 bodyproperties:BodyProperties,
                 arraymesh: ArrayMesh,
                 fluidenvironment: FluidEnvironment,
                 uniquebodies = None):
        

        # instance variables
        self.arraymesh = arraymesh
        self.bodyproperties = bodyproperties
        self.fluidenvironment = fluidenvironment
        self.uniquebodies = uniquebodies

    def create_unique_bodies(self):

        # Identify unique bodies
        name_list = self.bodyproperties.name_list
        cm_list = self.bodyproperties.cm_list
        dof_list = self.bodyproperties.dof_list
        rot_cen_list = self.bodyproperties.rot_cen_list

        # These are the meshes before translation and rotation
        og_meshes = self.arraymesh.og_meshes 
        og_lids = self.arraymesh.og_lids

        # Identify which bodies are unique (aka will need to solve a different isolated body problem for each)
        unique_body_list = []
        for i in range(len(name_list)):

            all_body_props = [name_list[i], cm_list[i], rot_cen_list[i], dof_list[i], og_meshes[i], og_lids[i]]

            if all_body_props not in unique_body_list:
                unique_body_list.append(all_body_props)

        # Number of isolated body problems to solve
        N_uniq = len(unique_body_list)


        # Simplify lists to only include unique ones
        unique_name_list = []
        unique_cm_list = []
        unique_rot_cen_list = []
        unique_dof_list = []
        unique_mesh_list = []
        unique_lid_mesh_list = []
        for i in range(N_uniq):
            unique_name_list.append(unique_body_list[i][0])
            unique_cm_list.append(unique_body_list[i][1])
            unique_rot_cen_list.append(unique_body_list[i][2])
            unique_dof_list.append(unique_body_list[i][3])
            unique_mesh_list.append(unique_body_list[i][4])
            unique_lid_mesh_list.append(unique_body_list[i][5])
        

        # Create Capytaine floating bodies

        floating_body_list = []
        for n in range(N_uniq):

            # floating body
            fb = cpt.FloatingBody(mesh=unique_mesh_list[n], lid_mesh=unique_lid_mesh_list[n], name=unique_name_list [n][0])
            fb_DOFs = unique_dof_list[n]

            # prescribe DOFs
            fb.active_dofs = []
            for q in range(len(fb_DOFs)):
                if fb_DOFs[q] in ["Heave", "Surge", "Sway"]:
                    fb.add_translation_dof(name=fb_DOFs[q])
                    fb.active_dofs.append(fb_DOFs[q])
                elif fb_DOFs[q] in ["Pitch", "Roll", "Yaw"]:
                    fb.add_rotation_dof(name=fb_DOFs[q])
                    fb.active_dofs.append(fb_DOFs[q])            

            # prescribe center of mass
            fb.center_of_mass=unique_cm_list [n]
            
            # prescribe rotation center
            fb.rotation_center=unique_rot_cen_list [n]

            # save
            floating_body_list.append(fb)
        self.uniquebodies = floating_body_list


