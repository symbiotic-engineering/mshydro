# CapytaineProblem Class
import numpy as np
import capytaine as cpt
from .arraymesh import ArrayMesh
from .bodyproperties import BodyProperties
from .fluidenvironment import FluidEnvironment


class CapytaineProblem:

    def __init__(self,
                 arraymesh:ArrayMesh,
                 bodyproperties:BodyProperties,
                 fluidenvironment:FluidEnvironment,
                 bodies=None,
                 array=None):
        
        # instance variables
        self.arraymesh = arraymesh
        self.bodyproperties = bodyproperties
        self.fluidenvironment = fluidenvironment
        self.bodies = bodies
        self.array = array

    def MakeFlaotingBodies(self):

        cpt_mesh_list = self.arraymesh.mesh_list
        cpt_lid_mesh_list = self.arraymesh.lid_mesh_list
        name_list = self.bodyproperties.name_list
        dof_list = self.bodyproperties.dof_list
        cm_list = self.bodyproperties.cm_list
        rot_cen_list = self.bodyproperties.rot_cen_list
        N = len(cm_list)

        floating_body_list = []
        for n in range(N):

            # floating body
            fb = cpt.FloatingBody(mesh=cpt_mesh_list[n], lid_mesh=cpt_lid_mesh_list[n], name=f'fb_{n}')
            # prescribe center of mass
            fb.center_of_mass=cm_list[n]            
            # prescribe rotation center
            fb.rotation_center=rot_cen_list[n]
            
            fb_DOFs = dof_list[n]

            # prescribe DOFs
            fb.active_dofs = []
            for q in range(len(fb_DOFs)):
                if fb_DOFs[q] in ["Heave", "Surge", "Sway"]:
                    fb.add_translation_dof(name=fb_DOFs[q])
                    fb.active_dofs.append(fb_DOFs[q])
                elif fb_DOFs[q] in ["Pitch", "Roll", "Yaw"]:
                    fb.add_rotation_dof(name=fb_DOFs[q])
                    fb.active_dofs.append(fb_DOFs[q])            

            

            # save
            floating_body_list.append(fb)

        # print(f'floating_body_list',floating_body_list)

        # create array
        wec_array = floating_body_list[0]
        for ii in range(len(floating_body_list)-1):
            wec_array+=floating_body_list[ii+1]

        self.bodies = floating_body_list
        self.array = wec_array
        
