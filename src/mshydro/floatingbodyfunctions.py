import numpy as np
import capytaine as cpt

class FloatingBodyFunctions:

    def __init__(self):
        raise NotImplementedError("FloatingBodyFunctions cannot be instanteated since it only contains static methods.")

    @staticmethod
    def orient_floatingbody(floatingbody, X, Y, gamma):

        fb = floatingbody.copy()

        mass = fb.mass
        new_mesh = fb.mesh
        new_lid_mesh = fb.lid_mesh
        center_of_mass = fb.center_of_mass

        # Translation
        new_mesh.translate([X, Y, 0])
        new_lid_mesh.translate([X, Y, 0]) 
        new_center_of_mass = center_of_mass + [X, Y, 0]  


        # Rotation
        axis_of_rotation = cpt.Axis(vector=(0, 0, 1), point=(X, Y, 0))
        new_mesh.rotate(axis_of_rotation, gamma)
        new_lid_mesh.rotate(axis_of_rotation, gamma)

        # Rotate each vector
        rot_mat = np.array([
            [np.cos(gamma), -np.sin(gamma), 0], 
            [np.sin(gamma), np.cos(gamma), 0],
            [0, 0, 1]])

        # Rotate dof vectors
        new_dofs = {}
        for dof_name in fb.dofs.keys():
            dof_mat = fb.dofs[dof_name]
            new_dof_mat = (rot_mat @ dof_mat.T).T
            new_dofs[dof_name] = new_dof_mat


        # Create new floating body
        oriented_floatingbody = cpt.FloatingBody(mesh=new_mesh,
                                                dofs = new_dofs,
                                                lid_mesh=new_lid_mesh,
                                                center_of_mass=new_center_of_mass,
                                                mass=mass,
                                                name=floatingbody.name)
        return oriented_floatingbody

    @staticmethod
    def orient_floatingbodies(floatingbody_list, X_vec, Y_vec, gamma_vec):
        new_floatingbody_list =[]
        for floatingbody, X, Y, gamma in zip(floatingbody_list, X_vec, Y_vec, gamma_vec):
            new_floatingbody_list.append(FloatingBodyFunctions.orient_floatingbody(floatingbody, X, Y, gamma))
        return new_floatingbody_list
    
    @staticmethod
    def bodies_are_equal(obj1, obj2):
        
        # Check mesh
        if obj1.mesh!=obj2.mesh:
            return False
        
        # Check lid mesh
        if obj1.lid_mesh!=obj2.lid_mesh:
            return False 
        
        # Check dofs
        obj1dofs = list(obj1.dofs.keys())
        obj2dofs = list(obj2.dofs.keys())
        if obj1dofs!=obj2dofs:
            return False
        else:
            for dof_name in obj1dofs:
                if not np.array_equal(obj1.dofs[dof_name], obj2.dofs[dof_name]):
                    return False
        return True

    @staticmethod
    def identify_unique_floatingbodies(floatingbody_list, N_beta_list, N_theta_list, N_h_list, z_axisymmetry_list):
        # note, this is only based on unique floatingbody objects, not unique N_beta, N_theta, ... 
        # It is assumed that a user would not specify a different N_beta, N_theta, ect. for the exact 
        # same floatingbody object. If the user does specify this, the N_ values associated with the
        # first floatingbody of its kind will be used. This should probably be changed in the future.
        unique_floatingbody_list = []
        unique_N_beta_list = []
        unique_N_theta_list = []
        unique_N_h_list = []
        unique_z_axisymmetry_list = []
        for fb, N_beta, N_theta, N_h, z_axisymmetry in zip(floatingbody_list, N_beta_list, N_theta_list, N_h_list, z_axisymmetry_list):
            if not any(FloatingBodyFunctions.bodies_are_equal(fb, u) for u in unique_floatingbody_list):
                unique_floatingbody_list.append(fb)
                unique_N_beta_list.append(N_beta)
                unique_N_theta_list.append(N_theta)
                unique_N_h_list.append(N_h)
                unique_z_axisymmetry_list.append(z_axisymmetry)
        return unique_floatingbody_list, unique_N_beta_list, unique_N_theta_list, unique_N_h_list, unique_z_axisymmetry_list

