# ArrayMesh Class
import numpy as np
import capytaine as cpt
from capytaine.meshes.geometry import Axis
from .arraylayout import ArrayLayout

class ArrayMesh:

    def __init__(self,
                 mesh_list,
                 lid_mesh_list):

        # instance variables
        self.mesh_list = mesh_list #list:  list of meshes
        self.lid_mesh_list = lid_mesh_list #list: list of lid meshes
        self.og_meshes = [m.copy() for m in mesh_list] #list: original list of meshes specified
        self.og_lids = [l.copy() for l in lid_mesh_list] #list: original list of lid meshes specified

    def PositionForCapytaine(self, arraylayout:ArrayLayout): 

        # method that translates and rotates mesh_list and lid_mesh_list
        cpt_mesh_list = []
        cpt_lid_mesh_list = []
        mesh_list = self.mesh_list
        lid_mesh_list = self.lid_mesh_list
        N = len(arraylayout.X)
        X = arraylayout.X
        Y = arraylayout.Y
        gamma = arraylayout.gamma

        for n in range(N):

            current_mesh = mesh_list[n].copy()
            current_lid_mesh = lid_mesh_list[n].copy()

            # Translation
            current_mesh.translate([X[n], Y[n], 0])
            current_lid_mesh.translate([X[n], Y[n], 0])            

            # Rotation
            axis_of_rotation = Axis(vector=(0, 0, 1), point=(X[n], Y[n], 0))
            current_mesh.rotate(axis_of_rotation, gamma[n])
            current_lid_mesh.rotate(axis_of_rotation, gamma[n])

            cpt_mesh_list.append(current_mesh)
            cpt_lid_mesh_list.append(current_lid_mesh)
        
        self.mesh_list = cpt_mesh_list
        self.lid_mesh_list = cpt_lid_mesh_list

