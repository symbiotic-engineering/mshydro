import numpy as np
import xarray as xr
import pandas as pd
import scipy as sp
import joblib # type: ignore
from .defaultvalues import (_default_environment_settings,
                            _default_isolated_body_solver_settings,
                            _default_interaction_solver_settings,
                            _default_matrix_settings)
from .matrixoperations import MatrixOperations
from .interactionproblemsandresults import (InteractionProblem,
                                               CylindricalWaveInteractionProblem,
                                               PlaneWaveInteractionProblem,
                                               CylindricalWaveDiffractionInteractionProblem,
                                               CylindricalWaveRadiationInteractionProblem,
                                               PlaneWaveDiffractionInteractionProblem,
                                               PlaneWaveRadiationInteractionProblem,
                                               InteractionResult,
                                               DiffractionInteractionResult,
                                               RadiationInteractionResult,
                                               CylindricalWaveInteractionResult,
                                               PlaneWaveInteractionResult,
                                               CylindricalWaveDiffractionInteractionResult,
                                               CylindricalWaveRadiationInteractionResult,
                                               PlaneWaveDiffractionInteractionResult,
                                               PlaneWaveRadiationInteractionResult)
from .isolatedbody import IsolatedBody, IsolatedBodySolver
from .globaldata import GlobalData
from .runtimetracker import RuntimeTracker
from .manybodyexpansion import ManyBodyExpansion

class InteractionSolver:
    def __init__(self, *,
                        waveform=_default_interaction_solver_settings["waveform"],
                        MBE_max_order=_default_interaction_solver_settings["MBE_max_order"],
                        multiple_scattering_method=_default_interaction_solver_settings["multiple_scattering_method"],
                        maximum_scattering_order=_default_interaction_solver_settings["maximum_scattering_order"],
                        percent_convergence_between_iterations=_default_interaction_solver_settings["percent_convergence_between_iterations"],
                        cut_off_distance=_default_interaction_solver_settings["cut_off_distance"],
                        percent_decay_before_cut_off=_default_interaction_solver_settings["percent_decay_before_cut_off"],
                        truncation_order=_default_isolated_body_solver_settings["truncation_order"],
                        N_beta=_default_isolated_body_solver_settings["N_beta"],
                        N_theta=_default_isolated_body_solver_settings["N_theta"],
                        N_h=_default_isolated_body_solver_settings["N_h"],
                        matrix_product_method=_default_matrix_settings["matrix_product_method"],
                        matrix_product_atol=_default_matrix_settings["absolute_tolerance_for_zeroing"],
                        matrix_product_rtol=_default_matrix_settings["relative_tolerance_for_zeroing"],
                        matrix_product_use_last_output=_default_matrix_settings["matrix_product_use_last_output"],
                        matrix_product_save_input_and_output=_default_matrix_settings["matrix_product_save_input_and_output"],
                        linear_solve_method=_default_matrix_settings["linear_solve_method"],
                        linear_solve_GMRES_settings=_default_matrix_settings["GMRES_settings"],
                        linear_solve_use_last_output=_default_matrix_settings["linear_solve_use_last_output"],
                        linear_solve_save_input_and_output=_default_matrix_settings["linear_solve_save_input_and_output"],
                        use_saved_isolatedbodies=_default_isolated_body_solver_settings["use_saved_isolatedbodies"],
                        save_isolatedbodies=_default_isolated_body_solver_settings["save_isolatedbodies"],
                        z_axisymmetry=_default_isolated_body_solver_settings["z_axisymmetry"],
                        mat_ops=MatrixOperations(),
                        n_jobs=_default_isolated_body_solver_settings["n_jobs"],
                        n_threads=_default_isolated_body_solver_settings["n_threads"],
                        tracker=None):
        
        self.waveform=waveform
        self.MBE_max_order=MBE_max_order
        self.multiple_scattering_method=multiple_scattering_method
        self.maximum_scattering_order=maximum_scattering_order
        self.percent_convergence_between_iterations=percent_convergence_between_iterations
        self.cut_off_distance=cut_off_distance
        self.percent_decay_before_cut_off=percent_decay_before_cut_off 
        self.truncation_order=truncation_order
        self.N_beta=N_beta
        self.N_theta=N_theta
        self.N_h=N_h
        self.matrix_product_method=matrix_product_method
        self.matrix_product_atol=matrix_product_atol
        self.matrix_product_rtol=matrix_product_rtol
        self.matrix_product_use_last_output=matrix_product_use_last_output
        self.matrix_product_save_input_and_output=matrix_product_save_input_and_output
        self.linear_solve_method=linear_solve_method
        self.linear_solve_GMRES_settings=linear_solve_GMRES_settings
        self.linear_solve_use_last_output=linear_solve_use_last_output
        self.linear_solve_save_input_and_output=linear_solve_save_input_and_output
        self.use_saved_isolatedbodies=use_saved_isolatedbodies
        self.save_isolatedbodies=save_isolatedbodies
        self.z_axisymmetry=z_axisymmetry
        self.mat_ops=mat_ops
        self.n_jobs=n_jobs
        self.n_threads=n_threads
        self.tracker = tracker or RuntimeTracker()

    @property
    def runtimes(self):
        return self.tracker.runtimes
    

    def NMS_solver(self,
                   D_eff,
                   T_eff,
                   D_eff_mask,
                   T_eff_mask,
                   a_A_eff):
        # D_eff = D_global or D_P_global
        # T_eff = T_global or E_global
        # a_A_eff = a_A_I_global or a_A_R_global

        D_times_T = self.mat_ops.matrix_product(
                       A=D_eff,
                       B=T_eff,
                       A_mask=D_eff_mask,
                       B_mask=T_eff_mask,
                       method=self.matrix_product_method)
        
        # Must reshape into 2D matrix
        D_times_T_mat = InteractionSolver.D_times_T_array_to_mat(D_times_T)
        D_eff_mat = InteractionSolver.D_array_to_mat(D_eff)   

        # Solve
        a_D_eff = self.mat_ops.linear_solve(A=np.eye(D_times_T_mat.shape[0])-D_times_T_mat,
                                                  b=D_eff_mat@a_A_eff,
                                                  method=self.linear_solve_method,
                                                  GMRES_settings=self.linear_solve_GMRES_settings,
                                                  use_last_output=self.linear_solve_use_last_output,
                                                  save_input_and_output=self.linear_solve_save_input_and_output)
        return a_D_eff

    def IMS_solver(self,
                   D_eff,
                   T_eff,
                   D_eff_mask,
                   T_eff_mask,
                   a_A_eff):
        # D_eff = D_global or D_P_global
        # T_eff = T_global or E_global
        # a_A_eff = a_A_I_global or a_A_R_global

        max_s = self.maximum_scattering_order
        perc_conv = self.percent_convergence_between_iterations  

        D_times_T = self.mat_ops.matrix_product(
                        A=D_eff,
                        B=T_eff,
                        A_mask=D_eff_mask,
                        B_mask=T_eff_mask,
                        method=self.matrix_product_method)

        # Must reshape into 2D matrix
        D_times_T_mat = InteractionSolver.D_times_T_array_to_mat(D_times_T)
        D_eff_mat = InteractionSolver.D_array_to_mat(D_eff) 

        # Note, this is not cumulative
        a_D_eff_all_orders = np.zeros((D_times_T_mat.shape[0],max_s), dtype=np.complex128)
              
        eps = 1e-14  # Absolute threshold for numerical zero (avoid divisions with zero)
        c_s_list = []
        for s in range(max_s):
            if s==0:
                a_D_eff_all_orders[:,0] = D_eff_mat @ a_A_eff 
                a_D_eff = a_D_eff_all_orders[:,0].copy() # Note, a_D_eff is cumulative (a view would keep all orders in memory)
            else:  
                a_D_eff_all_orders[:,s] = D_times_T_mat @ a_D_eff_all_orders[:,s-1] 
                a_D_eff += a_D_eff_all_orders[:,s]

                num=np.linalg.norm(a_D_eff_all_orders[:,s])
                den=np.linalg.norm(a_D_eff)

                if num < eps:
                    continue

                if den < eps:
                    continue

                c = 100 * num/den
                c_s_list.append(c)

                if c < perc_conv:
                    break
    
        return a_D_eff, s, c_s_list
    


    def MS_solver(self,
                  D_eff,
                  T_eff,
                  D_eff_mask,
                  T_eff_mask,
                  a_A_eff):

        if self.multiple_scattering_method=='noniterative':
            a_D_eff = self.NMS_solver(D_eff,
                                      T_eff,
                                      D_eff_mask,
                                      T_eff_mask,
                                      a_A_eff)
            s = None   
            c_s_list = None             
        elif self.multiple_scattering_method=='iterative':
            a_D_eff, s, c_s_list = self.IMS_solver(D_eff,
                                         T_eff,
                                         D_eff_mask,
                                         T_eff_mask,
                                         a_A_eff)
        return a_D_eff, s, c_s_list
    
    
    def compute_force_from_cylindrical_waves(self, a_A_global, a_D_global, T_global, G_global):
        if a_D_global is None: #UA
            force = G_global @ a_A_global
        else:
            T_mat = InteractionSolver.T_global_array_to_mat(T_global)
            a_I_global = T_mat @ a_D_global
            force = G_global @ (a_A_global + a_I_global)
        return force
    
    def compute_force_from_plane_waves(self, a_A_global, a_P_global, E_global, G_global):
        E_mat = InteractionSolver.E_global_array_to_mat(E_global)
        a_I_global = E_mat @ a_P_global
        force = G_global @ (a_A_global + a_I_global)
        return force 

    def solve(self, interactionproblem):
  
        G_global = interactionproblem.G_global
        omega = interactionproblem.omega
        dof_list = interactionproblem.dof_list

        if isinstance(interactionproblem,CylindricalWaveInteractionProblem):
            D_global = interactionproblem.D_global
            D_global_mask = interactionproblem.D_global_mask
            T_global = interactionproblem.T_global
            T_global_mask = interactionproblem.T_global_mask
            
            if isinstance(interactionproblem,CylindricalWaveDiffractionInteractionProblem):
                a_A_I_global = interactionproblem.a_A_I_global
                if self.maximum_scattering_order==0: # UA
                    a_D_global = None
                    s = 0  
                    c_s_list = None                  
                else:
                    a_D_global, s, c_s_list = self.MS_solver(D_eff=D_global,
                                                    T_eff=T_global,
                                                    D_eff_mask=D_global_mask,
                                                    T_eff_mask=T_global_mask,
                                                    a_A_eff=a_A_I_global,
                                                    )
                force = self.compute_force_from_cylindrical_waves(a_A_I_global, a_D_global, T_global, G_global)
                result = CylindricalWaveDiffractionInteractionResult(
                    interactionproblem=interactionproblem,
                    a_D_global=a_D_global,
                    force=force,
                    scattering_order=s,
                    scattering_convergence=c_s_list)
                
            elif isinstance(interactionproblem,CylindricalWaveRadiationInteractionProblem):
                a_A_R_global = interactionproblem.a_A_R_global
                if self.maximum_scattering_order==0: # UA
                    a_D_global = None
                    s = 0   
                    c_s_list = None                  
                else:
                    a_D_global, s, c_s_list = self.MS_solver(D_eff=D_global,
                                                    T_eff=T_global,
                                                    D_eff_mask=D_global_mask,
                                                    T_eff_mask=T_global_mask,
                                                    a_A_eff=a_A_R_global,
                                                    )

                A_vec = interactionproblem.added_mass
                B_vec = interactionproblem.radiation_damping
                force = (omega**2 * A_vec + 1j * omega * B_vec) + self.compute_force_from_cylindrical_waves(a_A_R_global, a_D_global, T_global, G_global)
                result = CylindricalWaveRadiationInteractionResult(
                    interactionproblem=interactionproblem,
                    a_D_global=a_D_global,
                    force=force,
                    scattering_order=s,
                    scattering_convergence=c_s_list) 
                           
        if isinstance(interactionproblem,PlaneWaveInteractionProblem):
            D_P_global = interactionproblem.D_P_global
            D_P_global_mask = interactionproblem.D_P_global_mask
            E_global = interactionproblem.E_global
            E_global_mask = interactionproblem.E_global_mask

            if isinstance(interactionproblem,PlaneWaveDiffractionInteractionProblem):
                a_A_I_global = interactionproblem.a_A_I_global
                a_P_global, s, c_s_list = self.MS_solver(D_eff=D_P_global,
                                               T_eff=E_global,
                                               D_eff_mask=D_P_global_mask,
                                               T_eff_mask=E_global_mask,
                                               a_A_eff=a_A_I_global,
                                               )                
                force = self.compute_force_from_plane_waves(a_A_I_global, a_P_global, E_global, G_global)
                result = PlaneWaveDiffractionInteractionResult(
                    interactionproblem=interactionproblem,
                    a_P_global=a_P_global,
                    force=force,
                    scattering_order=s,
                    scattering_convergence=c_s_list)                

            elif isinstance(interactionproblem,PlaneWaveRadiationInteractionProblem):
                a_A_R_global = interactionproblem.a_A_R_global
                a_P_global, s, c_s_list = self.MS_solver(D_eff=D_P_global,
                                                T_eff=E_global,
                                                D_eff_mask=D_P_global_mask,
                                                T_eff_mask=E_global_mask,
                                                a_A_eff=a_A_R_global,
                                                ) 
                A_vec = interactionproblem.added_mass
                B_vec = interactionproblem.radiation_damping
                force = (omega**2 * A_vec + 1j * omega * B_vec) + self.compute_force_from_plane_waves(a_A_R_global, a_P_global, E_global, G_global)
                result = PlaneWaveRadiationInteractionResult(
                    interactionproblem=interactionproblem,
                    a_P_global=a_P_global,
                    force=force,
                    scattering_order=s,
                    scattering_convergence=c_s_list)
        return result
    
    def solve_group_of_problems(self, group):
        # sequentially solve problems in the same group (same omega) so caching can be used.
        group_results = [self.solve(interactionproblem) for interactionproblem in group]
        return group_results

    def solve_all(self, interactionproblems):
        if self.n_jobs==1:
            # solve problems sequentially 
            results = [self.solve(interactionproblem) for interactionproblem in interactionproblems]
        else: 
            # solve problems in parallel. This is done by grouping problems into groups with 
            # the same omega. Then, each job is to solve all problems associated with the same 
            # omega. This is useful for taking advantage of parallelization and caching matrices
            # that are the same for problems with the same omega.
            groups_of_problems = self.group_problems_for_paralellization(interactionproblems)

            

            with joblib.parallel_config(backend='loky', inner_max_num_threads=self.n_threads):
                    parallel = joblib.Parallel(return_as="generator", n_jobs=self.n_jobs)
                    groups_of_results = parallel(joblib.delayed(self.solve_group_of_problems)(group) for group in groups_of_problems)

            results = []
            for group_results in groups_of_results:
                results.extend(group_results)
                       
        return results
    
    def _assemble_dicts(self, results):

        excitation_force_dict = {}
        added_mass_dict = {}
        radiation_damping_dict = {}

        for result in results:
            if isinstance(result, DiffractionInteractionResult):
                omega = result.interactionproblem.omega
                beta = result.interactionproblem.beta
                force = result.force
                excitation_force_dict[(omega, beta)] = force
            if isinstance(result, RadiationInteractionResult):
                omega = result.interactionproblem.omega
                radiating_dof = result.interactionproblem.radiating_dof
                force = result.force
                added_mass_dict[(omega, radiating_dof)] = (1/omega**2) * np.real(force)
                radiation_damping_dict[(omega, radiating_dof)] = (1/omega) * np.imag(force)

        return excitation_force_dict, added_mass_dict, radiation_damping_dict
    

    def assemble_dicts_for_MBE(self, results):

        excitation_force_dict = {}
        added_mass_dict = {}
        radiation_damping_dict = {}

        for result in results:
            MBE_body_indices = tuple(result.interactionproblem.MBE_body_indices)
            MBE_order = result.interactionproblem.MBE_order
            omega = result.interactionproblem.omega
            force = result.force

            dof_list = result.interactionproblem.dof_list
            dofs = []
            for item in dof_list:
                if isinstance(item, object):
                    dofs.extend(item) 
                else:
                    dofs.append(item) 
        
            if isinstance(result, DiffractionInteractionResult):
                beta = result.interactionproblem.beta
                for i, inf_dof in enumerate(dofs):
                    excitation_force_dict[(inf_dof, omega, beta, MBE_order, MBE_body_indices)] = force[i]

            if isinstance(result, RadiationInteractionResult):
                radiating_dof = result.interactionproblem.radiating_dof
                for i, inf_dof in enumerate(dofs):
                    added_mass_dict[(inf_dof, omega, radiating_dof, MBE_order, MBE_body_indices)] = (1/omega**2) * np.real(force[i])
                    radiation_damping_dict[(inf_dof, omega, radiating_dof, MBE_order, MBE_body_indices)] = (1/omega) * np.imag(force[i])

        return excitation_force_dict, added_mass_dict, radiation_damping_dict
    
    
    def assemble_dicts(self, results):

        if self.MBE_max_order is None:
            return self._assemble_dicts(results)        
        else:
            return self.assemble_dicts_for_MBE(results)


    
    def _assemble_array(self,
                       excitation_force_dict,
                       added_mass_dict,
                       radiation_damping_dict,
                       omegas, betas, dofs):
        N_dof=len(dofs)
        N_omega=len(omegas)
        N_beta=len(betas)

        added_mass_array = np.zeros((N_omega, N_dof, N_dof))
        radiation_damping_array = np.zeros((N_omega, N_dof, N_dof))
        excitation_force_array = np.zeros((N_omega, N_beta, N_dof),dtype=np.complex128)

        for i_omega, omega in enumerate(omegas):
            for i_rad_dof, radiating_dof in enumerate(dofs):

                added_mass_array[i_omega,i_rad_dof,:] = added_mass_dict[(omega, radiating_dof)]
                radiation_damping_array[i_omega,i_rad_dof,:] = radiation_damping_dict[(omega, radiating_dof)]

            for i_beta, beta in enumerate(betas):
                excitation_force_array[i_omega,i_beta,:] = excitation_force_dict[(omega, beta)]

        return excitation_force_array, added_mass_array, radiation_damping_array
    

    def assemble_array_for_MBE(self,
                                excitation_force_dict,
                                added_mass_dict,
                                radiation_damping_dict,
                                omegas, betas, dof_list, dofs,
                                coupled_bodies=None):
        
        N_dof=len(dofs)
        N_omega=len(omegas)
        N_beta=len(betas)
        num_bodies = len(dof_list)

        added_mass_array = np.zeros((N_omega, N_dof, N_dof))
        radiation_damping_array = np.zeros((N_omega, N_dof, N_dof))
        excitation_force_array = np.zeros((N_omega, N_beta, N_dof),dtype=np.complex128)
        
        MBE_orders = np.arange(0, self.MBE_max_order)+1 #1,2,3,...,MBE_max_order
        
        for MBE_order in MBE_orders:
            if MBE_order==1:
                indices = list(np.arange(0, num_bodies))
                # Sum all hydro coefficients for bodies in isolation
                A_1_total, B_1_total, f_ex_1_total = self.compute_total_psi(
                                MBE_order,
                                excitation_force_dict,
                                added_mass_dict,
                                radiation_damping_dict,
                                omegas, betas, dof_list, dofs, indices)
                added_mass_array+=A_1_total
                radiation_damping_array+=B_1_total
                excitation_force_array+=f_ex_1_total
            else:
                # Sum all delta hydro coefficients for all possible groups of MBE_order bodies
                # ("total" in the sense that the delta psi for all combinations of MBE_order
                # bodies are accounted for; it is zero for groups left uncoupled by the cut-off)
                delta_A_total, delta_B_total, delta_f_ex_total = self.compute_total_delta_psi(
                                MBE_order,
                                excitation_force_dict,
                                added_mass_dict,
                                radiation_damping_dict,
                                omegas, betas, dof_list, dofs,
                                coupled_bodies=coupled_bodies)
                added_mass_array+=delta_A_total
                radiation_damping_array+=delta_B_total
                excitation_force_array+=delta_f_ex_total
                        
        return excitation_force_array, added_mass_array, radiation_damping_array     

    
    # Sum all hydro coefficients for all groups of MBE_order bodies with indices in "indices" 
    def compute_total_psi(self, MBE_order,
                                excitation_force_dict,
                                added_mass_dict,
                                radiation_damping_dict,
                                omegas, betas, dof_list, dofs, indices):
        
        N_dof=len(dofs)
        N_omega=len(omegas)
        N_beta=len(betas)

        added_mass_array = np.zeros((N_omega, N_dof, N_dof))
        radiation_damping_array = np.zeros((N_omega, N_dof, N_dof))
        excitation_force_array = np.zeros((N_omega, N_beta, N_dof),dtype=np.complex128)

        list_of_indices = ManyBodyExpansion().generate_combinations_of_indices(indices, MBE_order) # all of same order
        
        for MBE_body_indices in list_of_indices:

             # get dofs for MBE subproblem
            MBE_dofs = []
            for index in MBE_body_indices:
                MBE_dofs.extend(dof_list[index])


            for inf_dof in MBE_dofs:
                for i_omega, omega in enumerate(omegas):

                    i_inf_dof = dofs.index(inf_dof)

                    for radiating_dof in MBE_dofs: 

                        i_rad_dof = dofs.index(radiating_dof)                  

                        added_mass_array[i_omega,i_rad_dof,i_inf_dof] += added_mass_dict[(inf_dof, omega, radiating_dof, MBE_order, MBE_body_indices)]
                        radiation_damping_array[i_omega,i_rad_dof,i_inf_dof] += radiation_damping_dict[(inf_dof, omega, radiating_dof, MBE_order, MBE_body_indices)]

                    for i_beta, beta in enumerate(betas):
        
                        excitation_force_array[i_omega,i_beta,i_inf_dof] += excitation_force_dict[(inf_dof, omega, beta, MBE_order, MBE_body_indices)]

        return added_mass_array, radiation_damping_array, excitation_force_array
    

    def compute_delta_psi(self,
                            MBE_order,
                            excitation_force_dict,
                            added_mass_dict,
                            radiation_damping_dict,
                            omegas, betas, dof_list, dofs, indices):
        
        N_dof=len(dofs)
        N_omega=len(omegas)
        N_beta=len(betas)

        delta_A = np.zeros((N_omega, N_dof, N_dof))
        delta_B = np.zeros((N_omega, N_dof, N_dof))
        delta_f_ex = np.zeros((N_omega, N_beta, N_dof),dtype=np.complex128)        
        
        for mbe_order in range(MBE_order):
            sign = (-1)**(mbe_order)
            A, B, f_ex = self.compute_total_psi(MBE_order-mbe_order, 
                                                excitation_force_dict,
                                                added_mass_dict,
                                                radiation_damping_dict,
                                                omegas, betas, dof_list, dofs, indices)
            delta_A += sign*A
            delta_B += sign*B
            delta_f_ex += sign*f_ex 

        return delta_A, delta_B, delta_f_ex

    

    def compute_total_delta_psi(self,
                                MBE_order,
                                excitation_force_dict,
                                added_mass_dict,
                                radiation_damping_dict,
                                omegas, betas, dof_list, dofs,
                                coupled_bodies=None):
        
        N_dof=len(dofs)
        N_omega=len(omegas)
        N_beta=len(betas)
        num_bodies = len(dof_list)

        delta_A_total = np.zeros((N_omega, N_dof, N_dof))
        delta_B_total = np.zeros((N_omega, N_dof, N_dof))
        delta_f_ex_total = np.zeros((N_omega, N_beta, N_dof),dtype=np.complex128)

        list_of_indices = ManyBodyExpansion().generate_list_of_connected_indices(MBE_order, num_bodies, coupled_bodies)

        # go through all groups of MBE_order bodies and add the coefficients
        for indices in list_of_indices:        
            delta_A, delta_B, delta_f_ex = self.compute_delta_psi(MBE_order,
                                                                excitation_force_dict,
                                                                added_mass_dict,
                                                                radiation_damping_dict,
                                                                omegas, betas, dof_list, dofs, indices)
            
            delta_A_total += delta_A
            delta_B_total += delta_B
            delta_f_ex_total += delta_f_ex

        return delta_A_total, delta_B_total, delta_f_ex_total




    def assemble_array(self,
                       excitation_force_dict,
                       added_mass_dict,
                       radiation_damping_dict,
                       omegas, betas, dof_list, dofs,
                       coupled_bodies=None):
        
        if self.MBE_max_order is None:        
            return self._assemble_array(excitation_force_dict,
                                        added_mass_dict,
                                        radiation_damping_dict,
                                        omegas, betas, dofs)
        else:
            return self.assemble_array_for_MBE(excitation_force_dict,
                                                added_mass_dict,
                                                radiation_damping_dict,
                                                omegas, betas, dof_list, dofs,
                                                coupled_bodies=coupled_bodies)
        

    

    def assemble_Xarray(self,
                        excitation_force_array,
                        added_mass_array,
                        radiation_damping_array,
                        betas,
                        omegas,
                        wavenumbers,
                        dofs,
                        g,
                        rho,
                        h):

        influenced_dof_cat = pd.Categorical(dofs)
        radiating_dof_cat = pd.Categorical(dofs)

        # "inertia_matrix": (["influenced_dof", "radiating_dof"], inertia_matrix_array),
        # "hydrostatic_stiffness": (["influenced_dof", "radiating_dof"], hydrostatic_stiffness_array)

        # Create the Dataset
        hydrodynamic_coefficients = xr.Dataset(
            data_vars={
                "added_mass": (["omega", "radiating_dof", "influenced_dof"], added_mass_array),
                "radiation_damping": (["omega", "radiating_dof", "influenced_dof"], radiation_damping_array),
                "excitation_force": (["omega", "wave_direction", "influenced_dof"], excitation_force_array)
            },
            coords={
                "g":g,
                "rho":rho,
                "water_depth":h,
                "forward_speed":0.0,
                "wave_direction": betas,
                "omega": omegas,
                "radiating_dof": radiating_dof_cat,
                "influenced_dof": influenced_dof_cat,
                "period": ("omega", (2*np.pi)/omegas), # seconds
                "wavenumber": ("omega", wavenumbers), # rad/m
                "wavelength": ("omega", (2*np.pi)/wavenumbers)                
            }
        )

        return hydrodynamic_coefficients



    def assemble_hydrodynamic_coefficients(self,
                                           results,
                                           dof_list,
                                           omegas,
                                           wavenumbers,
                                           betas,
                                           water_depth=_default_environment_settings["water_depth"],
                                           rho=_default_environment_settings["rho"],
                                           g=_default_environment_settings["g"],
                                           coupled_bodies=None):
        # coupled_bodies: GlobalData.coupled_bodies, must match the one used to generate the problems
        
        num_bodies = len(dof_list)
        h=water_depth
        # dof_list = results[0].interactionproblem.dof_list
        dofs = []
        for item in dof_list:
            if isinstance(item, object):
                dofs.extend(item) 
            else:
                dofs.append(item) 

        excitation_force_dict, added_mass_dict, radiation_damping_dict = self.assemble_dicts(results)     
        excitation_force_array, added_mass_array, radiation_damping_array = self.assemble_array(excitation_force_dict,
                                                                                                added_mass_dict,
                                                                                                radiation_damping_dict,
                                                                                                omegas, betas, dof_list, dofs,
                                                                                                coupled_bodies=coupled_bodies)
        hydrodynamic_coefficients = self.assemble_Xarray(excitation_force_array,
                        added_mass_array,
                        radiation_damping_array,
                        betas,
                        omegas,
                        wavenumbers,
                        dofs,
                        g,
                        rho,
                        h)
        
        return hydrodynamic_coefficients
    
    
    def group_problems_for_paralellization(self, problems):
        # make lists of problems corresponding to the same omega, and put these lists into a list

        omegas = list({problem.omega for problem in problems})

        list_of_lists_of_problems = []
        for omega in omegas:
            list_of_problems = []
            for problem in problems:
                if problem.omega==omega:
                    list_of_problems.append(problem)
            list_of_lists_of_problems.append(list_of_problems)
        return list_of_lists_of_problems    

    
    def compute_hydrodynamic_coefficients(self,
                                          floatingbody_list,
                                          X_vec,
                                          Y_vec,
                                          gamma_vec,
                                          omegas,
                                          betas,
                                          water_depth=_default_environment_settings["water_depth"],
                                          rho=_default_environment_settings["rho"],
                                          g=_default_environment_settings["g"]):
        
        with self.tracker.monitor("compute hydrodynamic coefficients"):            
            N_beta=self.N_beta
            N_theta=self.N_theta
            N_h=self.N_h
            z_axisymmetry=self.z_axisymmetry
            M=self.truncation_order
            N = len(floatingbody_list)
            h = water_depth

            # Solve isolated body problems
            with self.tracker.monitor("solve all isolated body problems"):
                ibs = IsolatedBodySolver(N_beta=N_beta,
                                        N_theta=N_theta,
                                        N_h=N_h,
                                        truncation_order=M,
                                        use_saved_isolatedbodies=self.use_saved_isolatedbodies,
                                        save_isolatedbodies=self.save_isolatedbodies,
                                        z_axisymmetry=z_axisymmetry,
                                        tracker=self.tracker) # stage timings appear in this solver's runtimes

                isolatedbody_list = ibs.compute_isolated_properties(floatingbody_list,
                                                                    omegas,
                                                                    water_depth=water_depth,
                                                                    rho=rho,
                                                                    g=g)    

            
            with self.tracker.monitor("assemble global data"):
                
                oriented_isolatedbody_list = ibs.orient_isolatedbody_list(isolatedbody_list, X_vec, Y_vec, gamma_vec)
                # Get list of DOFs 
                dof_list = [body.radiating_dofs for body in oriented_isolatedbody_list]

                k_0_vec = np.array([ibs.get_k_0(h=h,omega=omega,g=g) for omega in omegas])

               
                globaldata = GlobalData(isolatedbody_list=oriented_isolatedbody_list,
                                X_locations=X_vec,
                                Y_locations=Y_vec,
                                orientation_angles=gamma_vec,
                                wave_frequencies=omegas,
                                wavenumbers=k_0_vec,
                                wave_directions=betas,
                                num_bodies=N,
                                truncation_order=M)  

                globaldata.assemble_all_global_data(waveform=self.waveform,
                                                cut_off_distance=self.cut_off_distance,
                                                percent_decay_before_cut_off=self.percent_decay_before_cut_off)
            
                # Generate list of interaction problems. Assembling the data is within this function
                interactionproblems = globaldata.global_data_to_problems(self)
                                                          

            # Solve all interaction problems sequentially (if n_jobs==1) or in parallel for different omega (if n_jobs!=1)
            with self.tracker.monitor("solve all interaction problems"):
                results = self.solve_all(interactionproblems=interactionproblems)

            # assemble the Xarray of hydrodynamic coeffcinets
            with self.tracker.monitor("assemble hydrodynamic coefficients"):
                hydrodynamic_coefficients = self.assemble_hydrodynamic_coefficients(results=results,
                                                                                    dof_list=dof_list,
                                                                                    omegas=omegas,
                                                                                    wavenumbers=k_0_vec,
                                                                                    betas=betas,
                                                                                    water_depth=water_depth,
                                                                                    rho=rho,
                                                                                    g=g,
                                                                                    coupled_bodies=globaldata.coupled_bodies)

        return hydrodynamic_coefficients, globaldata, results   

    @staticmethod
    def D_times_T_array_to_mat(D_times_T):
        # Must reshape into 2D matrix
        N = D_times_T.shape[0]
        K_eff = D_times_T.shape[2] # either 2M+1 (cylindrical waves) or N-1 (plane waves)
        
        # (N, N, K_eff, K_eff) -> (N, K, N, K_eff) -> (N*K_eff, N*K_eff)
        D_times_T_mat = D_times_T.transpose(0, 2, 1, 3).reshape(N*K_eff, N*K_eff) 
        return D_times_T_mat 
     
    @staticmethod
    def D_array_to_mat(D_eff):
        # Case 1: (N, 1, 2M+1, 2M+1) -> Block Diagonal Matrix
        # Total matrix shape: (N * (2M+1), N * (2M+1))
        if D_eff.shape[1] == 1:
            # Block diagonal construction via block_diag
            blocks = [D_eff[i, 0, :, :] for i in range(D_eff.shape[0])]
            D_eff_mat = sp.linalg.block_diag(*blocks)

        # Case 2: (N, N, N-1, 2M+1) -> General 2D block structure
        # Reshape rows and columns into 2D: (N * (N - 1), N * (2M + 1))
        elif D_eff.shape[1] == D_eff.shape[0]:
            N, _, K_row, K_col = D_eff.shape
            D_eff_mat = D_eff.transpose(0, 2, 1, 3).reshape(N * K_row, N * K_col)

        return D_eff_mat

    @staticmethod
    def T_global_array_to_mat(T_global):
        # Shape: (N, N, 2M+1, 2M+1)
        N, _, K, _ = T_global.shape
        T_mat = T_global.transpose(0, 2, 1, 3).reshape(N*K, N*K)
        return T_mat

    @staticmethod
    def E_global_array_to_mat(E_global):
        # Shape: (1, N, 2M+1, N-1)
        blocks = [E_global[0, i, :, :] for i in range(E_global.shape[1])]
        E_mat = sp.linalg.block_diag(*blocks) 
        return E_mat


    

     
