# CapytaineSolver Class
from .utils import log_runtime
import numpy as np
import capytaine as cpt
from .capytaineproblem import CapytaineProblem

class CapytaineSolver:

    def __init__(self):
        # Create a dictionary to hold the durations of each solve
        self.runtimes = {}

    @log_runtime
    def HydrostaticsSolve(self, capytaineproblem:CapytaineProblem):

        floating_body_list = capytaineproblem.bodies
        dof_list = capytaineproblem.bodyproperties.dof_list

        hydrostatics = {body:body.compute_hydrostatics() for body in floating_body_list}                # solves hydrostatics problem (no waves)
        K = {body:np.array(hydrostatics[body]["hydrostatic_stiffness"]) for body in floating_body_list} # hydrostatic stiffness
        M = {body:np.array(hydrostatics[body]["inertia_matrix"]) for body in floating_body_list}        # mass
        
        if len(floating_body_list) > 1:
            dofs = {
                body: [f"{body.name}__{dof}" for dof in body.active_dofs]
                for body in floating_body_list
            }
        else:
            dofs = {
                body: body.active_dofs[:]  # just the names directly
                for body in floating_body_list
            }


        # Flatten all DOFs into one global list
        all_dofs = [(body, dof) for body, dof_list in dofs.items() for dof in dof_list]
        Q = len(all_dofs)

        # Hydrostatics → diagonal block matrices
        K_mat = np.zeros((Q, Q))
        M_mat = np.zeros((Q, Q))

        for q, (body, dof) in enumerate(all_dofs):
            # find index of this DOF in the body's dof list
            idx = dofs[body].index(dof)
            K_mat[q, q] = K[body][idx, idx]
            M_mat[q, q] = M[body][idx, idx]
        
        return K_mat, M_mat



    @log_runtime
    def RadiationSolve(self, capytaineproblem:CapytaineProblem):

        floating_body_list = capytaineproblem.bodies
        wec_array = capytaineproblem.array
        h = capytaineproblem.fluidenvironment.h
        omega = capytaineproblem.fluidenvironment.omega
        dof_list = capytaineproblem.bodyproperties.dof_list

        solver = cpt.BEMSolver()

        if len(floating_body_list) > 1:
            dofs = {
                body: [f"{body.name}__{dof}" for dof in body.active_dofs]
                for body in floating_body_list
            }
        else:
            dofs = {
                body: body.active_dofs[:]  # just the names directly
                for body in floating_body_list
            } 

        rad_prob = [
            cpt.RadiationProblem(
                body=wec_array,
                omega=omega,
                radiating_dof=dof,
                water_depth=h
            )
            for body, dof_list in dofs.items()
            for dof in dof_list
            ]
        
        # solve
        rad_result = solver.solve_all(rad_prob,keep_details=(True))
        dataset = cpt.assemble_dataset(rad_result)

        # Flatten all DOFs into one global list
        all_dofs = [(body, dof) for body, dof_list in dofs.items() for dof in dof_list]
        # Q = len(all_dofs)

        # Added mass (Q,Q)
        A_mat = np.array([
            [dataset['added_mass'].sel(influenced_dof=inf_dof, radiating_dof=rad_dof).values.squeeze()
            for _, rad_dof in all_dofs]
            for _, inf_dof in all_dofs
        ])

        # Radiation damping (Q,Q)
        B_mat = np.array([
            [dataset['radiation_damping'].sel(influenced_dof=inf_dof, radiating_dof=rad_dof).values.squeeze()
            for _, rad_dof in all_dofs]
            for _, inf_dof in all_dofs
        ])

        return A_mat, B_mat

    @log_runtime
    def DiffractionSolve(self, capytaineproblem:CapytaineProblem):

        floating_body_list = capytaineproblem.bodies
        wec_array = capytaineproblem.array
        h = capytaineproblem.fluidenvironment.h
        omega = capytaineproblem.fluidenvironment.omega
        beta = capytaineproblem.fluidenvironment.beta
        dof_list = capytaineproblem.bodyproperties.dof_list

        solver = cpt.BEMSolver()

        if len(floating_body_list) > 1:
            dofs = {
                body: [f"{body.name}__{dof}" for dof in body.active_dofs]
                for body in floating_body_list
            }
        else:
            dofs = {
                body: body.active_dofs[:]  # just the names directly
                for body in floating_body_list
            } 

        diff_prob = cpt.DiffractionProblem(body=wec_array, wave_direction=beta, omega=omega, water_depth=h)                       # diffraction
        print('diff_prob',diff_prob)
        
        # solve
        diff_result = solver.solve(diff_prob,keep_details=(True))
        print('diff_result',diff_result)
        dataset = cpt.assemble_dataset([diff_result])

        # Flatten all DOFs into one global list
        all_dofs = [(body, dof) for body, dof_list in dofs.items() for dof in dof_list]
        Q = len(all_dofs)

        # External force vector (Q,1)
        F_ex_vec = np.array([
            (dataset['diffraction_force'].sel(influenced_dof=dof) +
            dataset['Froude_Krylov_force'].sel(influenced_dof=dof)).values
            for _, dof in all_dofs
        ]).reshape(Q, 1).conj()
    
        return F_ex_vec

            
     