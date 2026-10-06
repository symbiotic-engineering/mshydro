import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import lu_factor, lu_solve
from scipy.special import hankel2e
from .planewaveapproximation import PlaneWaveApproximation
from .defaultvalues import (_default_environment_settings,
                            _default_isolated_body_solver_settings,
                            _default_interaction_solver_settings,
                            _default_matrix_settings)
from .besselfunctions import BesselFunctions
from .isolatedbody import IsolatedBody, IsolatedBodySolver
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
from .manybodyexpansion import ManyBodyExpansion
import time

class GlobalData:

    def __init__(self, *,
                 isolatedbody_list=None,
                 X_locations=None,
                 Y_locations=None,
                 orientation_angles=None,
                 G_global=None,
                 D_global=None,
                 D_global_mask=None,
                 D_P_global=None,
                 D_P_global_mask=None,
                 T_global=None,
                 T_global_mask=None,
                 E_global=None,
                 E_global_mask=None,
                 a_A_I_global=None,
                 a_A_R_global=None,
                 A_global=None,
                 B_global=None,
                 wave_frequencies=None,
                 wavenumbers=None,
                 wave_directions=None,
                 influenced_dofs=None,
                 radiating_dofs=None,
                 num_bodies=None,
                 truncation_order=None,
                 MBE_order=None,
                 MBE_body_indices=None               
                 ):
        self.isolatedbody_list = isolatedbody_list
        self.X_locations = X_locations
        self.Y_locations = Y_locations
        self.orientation_angles = orientation_angles
        self.G_global = G_global
        self.D_global = D_global
        self.D_global_mask = D_global_mask
        self.D_P_global = D_P_global
        self.D_P_global_mask = D_P_global_mask
        self.T_global = T_global
        self.T_global_mask = T_global_mask
        self.E_global = E_global
        self.E_global_mask = E_global_mask
        self.a_A_I_global = a_A_I_global
        self.a_A_R_global = a_A_R_global
        self.A_global = A_global
        self.B_global = B_global
        self.wave_frequencies = wave_frequencies
        self.wavenumbers = wavenumbers
        self.wave_directions = wave_directions
        self.influenced_dofs = influenced_dofs
        self.radiating_dofs = radiating_dofs
        self.num_bodies = num_bodies
        self.truncation_order = truncation_order
        self.MBE_order = MBE_order
        self.MBE_body_indices = MBE_body_indices


    
    def assemble_global_force_transfer_matrix(self):
        M = self.truncation_order
        block_width = 2 * M + 1
        
        # 1. Pre-calculate DOFs list using a list comprehension instead of manual append loops
        N_inf_dofs_list = [len(body.influenced_dofs) for body in self.isolatedbody_list]
        N_inf_dofs = sum(N_inf_dofs_list)
        
        # 2. Extract frequency dimension length directly
        N_omega = self.isolatedbody_list[0].wave_frequencies.shape[0]
        G_width = block_width * len(self.isolatedbody_list)
        
        # 3. Pre-compute cumulative row boundaries (dof slices)
        row_starts = np.empty(len(N_inf_dofs_list) + 1, dtype=np.intp)
        row_starts[0] = 0
        np.cumsum(N_inf_dofs_list, out=row_starts[1:])
        
        # 4. Allocate full array once
        G_global = np.zeros((N_inf_dofs, G_width, N_omega), dtype=np.complex128)
        
        # 5. Populate block-diagonal structure with direct slice assignments
        for i, body in enumerate(self.isolatedbody_list):
            r0, r1 = row_starts[i], row_starts[i + 1]
            c0, c1 = i * block_width, (i + 1) * block_width
            G_global[r0:r1, c0:c1, :] = body.force_transfer_matrix
            
        self.G_global = G_global
        
    
    # def assemble_global_T_matrix(self,
    #                           cut_off_distance=_default_interaction_solver_settings["cut_off_distance"],
    #                           percent_decay_before_cut_off=_default_interaction_solver_settings["percent_decay_before_cut_off"]):

    #     cutoff = cut_off_distance
    #     percent_decay = percent_decay_before_cut_off

    #     k_0_vec = np.asarray(self.wavenumbers) # Shape: (N_omega,)
    #     N_omega = k_0_vec.shape[0]
        
    #     r_0_vec = np.array([body.maximum_radial_distance for body in self.isolatedbody_list]) # Shape: (N_bodies,)

    #     X = np.asarray(self.X_locations) # Shape: (N_bodies,)
    #     Y = np.asarray(self.Y_locations) # Shape: (N_bodies,)

    #     M = self.truncation_order
    #     N_bodies = self.num_bodies
    #     K = 2 * M + 1

    #     # 1. Pairwise spatial geometry (N_bodies, N_bodies)
    #     dX = X[:, None] - X[None, :]  
    #     dY = Y[:, None] - Y[None, :]  
        
    #     L_mat = np.hypot(dX, dY)        # L_ij matrix
    #     alpha_mat = np.arctan2(dY, dX)   # alpha_ij matrix

    #     # Off-diagonal mask (i != j)
    #     off_diag_mask = ~np.eye(N_bodies, dtype=bool)

    #     # 2. Build 3D Cutoff Matrix (N_bodies, N_bodies, N_omega)
    #     if percent_decay is not None:
    #         # rk_prod shape: (N_bodies, N_omega) -> row j is source body j
    #         rk_prod = r_0_vec[:, None] * k_0_vec[None, :]
    #         env_val = BesselFunctions.H2eEnvelope(rk_prod)
            
    #         # cutoff per source body j and frequency k: shape (N_bodies, N_omega)
    #         cutoff_mat = 2.0 / (np.pi * k_0_vec[None, :] * (percent_decay * env_val / 100.0)**2)
            
    #         # Broadcast across receiving bodies i (axis 0)
    #         cutoff_dist_3d = np.broadcast_to(cutoff_mat[None, :, :], (N_bodies, N_bodies, N_omega))
            
    #     elif cutoff is not None:
    #         # Properly create full 3D array for scalar or array cutoff
    #         cutoff_dist_3d = np.full((N_bodies, N_bodies, N_omega), cutoff, dtype=np.float64)
    #     else:
    #         cutoff_dist_3d = None

    #     # 3. Form interaction mask (True = Include Coupling, False = Distance >= Cutoff or Self-Interaction)
    #     if cutoff_dist_3d is not None:
    #         # L_mat shape: (N_bodies, N_bodies, 1) < cutoff_dist_3d shape: (N_bodies, N_bodies, N_omega)
    #         interaction_mask = (L_mat[:, :, None] < cutoff_dist_3d) & off_diag_mask[:, :, None]
    #     else:
    #         interaction_mask = np.broadcast_to(off_diag_mask[:, :, None], (N_bodies, N_bodies, N_omega))

    #     # Initialize full zero array
    #     T_global = np.zeros((N_bodies, N_bodies, K, K, N_omega), dtype=np.complex128)

    #     # If no pairs are within cutoff, return all-zeros matrix immediately
    #     if not np.any(interaction_mask):
    #         self.T_global = T_global
    #         return

    #     # 4. Compute modes diff_mat: (K, K) where K = 2M+1
    #     m_vals = np.arange(-M, M + 1)
    #     diff_mat = m_vals[:, None] - m_vals[None, :]  # (m - n)

    #     # Active interacting indices
    #     i_idx, j_idx, k_idx = np.where(interaction_mask)

    #     L_vals = L_mat[i_idx, j_idx]          
    #     alpha_vals = alpha_mat[i_idx, j_idx]  
    #     k0_vals = k_0_vec[k_idx]             

    #     kL_vals = k0_vals * L_vals           

    #     # Transposed difference operator: (n - m) = -diff_mat
    #     diff_T_3d = (-diff_mat)[:, :, None]

    #     H_vals = BesselFunctions.H2e(diff_T_3d, kL_vals[None, None, :])
    #     phase_vals = np.exp(1j * diff_T_3d * alpha_vals[None, None, :])

    #     T_active = H_vals * phase_vals  # Shape: (K, K, P)

    #     # 5. Scatter active block evaluations back into global matrix
    #     T_global[i_idx, j_idx, :, :, k_idx] = np.moveaxis(T_active, -1, 0)

    #     self.T_global = T_global

    def assemble_global_T_matrix(self,
                                  cut_off_distance=_default_interaction_solver_settings["cut_off_distance"],
                                  percent_decay_before_cut_off=_default_interaction_solver_settings["percent_decay_before_cut_off"]):
    
            cutoff = cut_off_distance
            percent_decay = percent_decay_before_cut_off
    
            k_0_vec = np.asarray(self.wavenumbers) # Shape: (N_omega,)
            N_omega = k_0_vec.shape[0]
            
            r_0_vec = np.array([body.maximum_radial_distance for body in self.isolatedbody_list]) # Shape: (N_bodies,)
    
            X = np.asarray(self.X_locations) # Shape: (N_bodies,)
            Y = np.asarray(self.Y_locations) # Shape: (N_bodies,)
    
            M = self.truncation_order
            N_bodies = self.num_bodies
            K = 2 * M + 1
    
            # 1. Pairwise spatial geometry (N_bodies, N_bodies)
            dX = X[:, None] - X[None, :]  
            dY = Y[:, None] - Y[None, :]  
            
            L_mat = np.hypot(dX, dY)        # L_ij matrix
            alpha_mat = np.arctan2(dY, dX)   # alpha_ij matrix
    
            # Off-diagonal mask (i != j)
            off_diag_mask = ~np.eye(N_bodies, dtype=bool)
    
            # 2. Build 3D Cutoff Matrix (N_bodies, N_bodies, N_omega)
            if percent_decay is not None:
                # rk_prod shape: (N_bodies, N_omega) -> row j is source body j
                rk_prod = r_0_vec[:, None] * k_0_vec[None, :]
                env_val = BesselFunctions.H2eEnvelope(rk_prod)
                
                # cutoff per source body j and frequency k: shape (N_bodies, N_omega)
                cutoff_mat = 2.0 / (np.pi * k_0_vec[None, :] * (percent_decay * env_val / 100.0)**2)
                
                # Broadcast across receiving bodies i (axis 0)
                cutoff_dist_3d = np.broadcast_to(cutoff_mat[None, :, :], (N_bodies, N_bodies, N_omega))
                
            elif cutoff is not None:
                # Properly create full 3D array for scalar or array cutoff
                cutoff_dist_3d = np.full((N_bodies, N_bodies, N_omega), cutoff, dtype=np.float64)
            else:
                cutoff_dist_3d = None
    
            # 3. Form interaction mask (True = Include Coupling, False = Distance >= Cutoff or Self-Interaction)
            if cutoff_dist_3d is not None:
                # L_mat shape: (N_bodies, N_bodies, 1) < cutoff_dist_3d shape: (N_bodies, N_bodies, N_omega)
                interaction_mask = (L_mat[:, :, None] < cutoff_dist_3d) & off_diag_mask[:, :, None]
            else:
                interaction_mask = np.broadcast_to(off_diag_mask[:, :, None], (N_bodies, N_bodies, N_omega))
    
            # Initialize full zero array
            T_global = np.zeros((N_bodies, N_bodies, K, K, N_omega), dtype=np.complex128)
    
            # If no pairs are within cutoff, return all-zeros matrix immediately
            if not np.any(interaction_mask):
                self.T_global = T_global
                return
    
            # 4. Compute modes diff_mat: (K, K) where K = 2M+1
            m_vals = np.arange(-M, M + 1)
            diff_mat = m_vals[:, None] - m_vals[None, :]  # (m - n)

            # Active interacting indices
            i_idx, j_idx, k_idx = np.where(interaction_mask)

            L_vals = L_mat[i_idx, j_idx]          
            alpha_vals = alpha_mat[i_idx, j_idx]  
            k0_vals = k_0_vec[k_idx]             

            kL_vals = k0_vals * L_vals           

            # Transposed difference operator: (n - m) = -diff_mat
            diff_T_3d = (-diff_mat)[:, :, None]  # Shape: (K, K, 1)

            # --- OPTIMIZED HANKEL EVALUATION WITH NEGATIVE REFLECTION ---
            # 1. Non-negative orders only: [0, 1, ..., 2M] (Length: 2M + 1)
            pos_orders = np.arange(0, 2 * M + 1)  # Shape: (2M+1,)
            
            # 2. Compute Hankel values ONLY for non-negative orders: (2M+1, P)
            H_pos = BesselFunctions.H2e(pos_orders[:, None], kL_vals[None, :])
            
            # 3. Reflect for negative orders: H_{-n}(z) = (-1)^n * H_n(z)
            # Orders 1 to 2M flipped with alternating signs for orders -1 to -2M
            sign_factors = np.power(-1.0, pos_orders[1:])[:, None]  # Shape: (2M, 1)
            H_neg = H_pos[1:] * sign_factors                        # Shape: (2M, P)
            
            # 4. Concatenate to build full range [-2M, ..., 0, ..., +2M] (Length: 4M + 1)
            # H_neg[::-1] flips -1..-2M into order -2M..-1
            H_unique = np.concatenate((H_neg[::-1], H_pos), axis=0)  # Shape: (4M+1, P)

            # 5. Map (-diff_mat) values in [-2M, 2M] to indices in [0, 4M]
            lookup_indices = (-diff_mat) + 2 * M  # Shape: (K, K)
            
            # 6. Gather Hankel values to (K, K, P) matrix structure
            H_vals = H_unique[lookup_indices, :]

            # Exact phase calculation matching original
            phase_vals = np.exp(1j * diff_T_3d * alpha_vals[None, None, :])

            T_active = H_vals * phase_vals  # Shape: (K, K, P)

            # 5. Scatter active block evaluations back into global matrix
            T_global[i_idx, j_idx, :, :, k_idx] = np.moveaxis(T_active, -1, 0)

            self.T_global = T_global




    # def assemble_global_T_matrix(self,
    #                          cut_off_distance=_default_interaction_solver_settings["cut_off_distance"],
    #                          percent_decay_before_cut_off=_default_interaction_solver_settings["percent_decay_before_cut_off"]):
    
    #     cutoff = cut_off_distance
    #     percent_decay = percent_decay_before_cut_off

    #     k_0_vec = np.asarray(self.wavenumbers)  # (N_omega,)
    #     N_omega = k_0_vec.shape[0]
        
    #     r_0_vec = np.array([body.maximum_radial_distance for body in self.isolatedbody_list])  # (N_bodies,)

    #     X = np.asarray(self.X_locations)  # (N_bodies,)
    #     Y = np.asarray(self.Y_locations)  # (N_bodies,)

    #     M = self.truncation_order
    #     N_bodies = self.num_bodies
    #     K = 2 * M + 1

    #     # 1. Pairwise spatial geometry (N_bodies, N_bodies)
    #     dX = X[:, None] - X[None, :]  
    #     dY = Y[:, None] - Y[None, :]  
        
    #     L_mat = np.hypot(dX, dY)         # L_ij matrix
    #     alpha_mat = np.arctan2(dY, dX)   # alpha_ij matrix

    #     # Base 2D off-diagonal spatial mask
    #     spatial_mask = ~np.eye(N_bodies, dtype=bool)

    #     if percent_decay is not None:
    #         rk_prod = r_0_vec[:, None] * k_0_vec[None, :]
    #         env_val = BesselFunctions.H2eEnvelope(rk_prod)
    #         cutoff_mat = 2.0 / (np.pi * k_0_vec[None, :] * (percent_decay * env_val / 100.0)**2)
    #         interaction_mask = (L_mat[:, :, None] < cutoff_mat[None, :, :]) & spatial_mask[:, :, None]

    #     elif cutoff is not None:
    #         spatial_cutoff_mask = (L_mat < cutoff) & spatial_mask
    #         interaction_mask = np.broadcast_to(spatial_cutoff_mask[:, :, None], (N_bodies, N_bodies, N_omega))

    #     else:
    #         interaction_mask = np.broadcast_to(spatial_mask[:, :, None], (N_bodies, N_bodies, N_omega))

    #     T_global = np.zeros((N_bodies, N_bodies, K, K, N_omega), dtype=np.complex128)

    #     if not np.any(interaction_mask):
    #         self.T_global = T_global
    #         return

    #     # Extract active interaction pairs
    #     i_idx, j_idx, k_idx = np.where(interaction_mask)

    #     L_vals = L_mat[i_idx, j_idx] 
    #     alpha_vals = alpha_mat[i_idx, j_idx] 
    #     k0_vals = k_0_vec[k_idx] 
    #     kL_vals = k0_vals * L_vals 

    #     # --- CORRECTION 1: Exact (n - m) indexing ---
    #     m_vals = np.arange(-M, M + 1)
    #     # n_minus_m matrix where entry (i, j) is m_vals[i] - m_vals[j]
    #     n_minus_m = m_vals[:, None] - m_vals[None, :]  # Shape: (K, K)

    #     # Orders required: 0 to 2*M
    #     orders = np.arange(2 * M + 1)  # Shape: (2M+1,)
        
    #     # Evaluate non-negative orders
    #     H_pos = hankel2e(orders[:, None], kL_vals[None, :]) * np.exp(-1j * kL_vals[None, :])
        
    #     # Negative orders: H_{-k}(z) = (-1)^k * H_k(z)
    #     sign_factors = np.power(-1.0, orders)  # (2M+1,)
    #     H_neg = H_pos[1:] * sign_factors[1:, None]
        
    #     # Index 0 corresponds to order -2M, index 2M is order 0, index 4M is order +2M
    #     H_diff_lookup = np.concatenate((H_neg[::-1], H_pos), axis=0)  # Shape: (4M+1, P)

    #     # Shift n_minus_m by +2M so values in [-2M, 2M] map to array indices [0, 4M]
    #     diff_idx = n_minus_m + 2 * M

    #     # Lookup precomputed Hankel values: Shape (K, K, P)
    #     H_vals = H_diff_lookup[diff_idx, :]

    #     # --- CORRECTION 2: Exact Phase Factorization ---
    #     # exp(i * (n - m) * alpha) = exp(i * n * alpha) * exp(-i * m * alpha)
    #     exp_pos = np.exp(1j * m_vals[:, None] * alpha_vals[None, :])   # exp(i * n * alpha)
    #     exp_neg = np.exp(-1j * m_vals[:, None] * alpha_vals[None, :])  # exp(-i * m * alpha)
    #     phase_vals = exp_pos[:, None, :] * exp_neg[None, :, :]         # Shape (K, K, P)

    #     # Combine and transpose to match output structure (P, K, K)
    #     T_active = np.moveaxis(H_vals * phase_vals, -1, 0)

    #     # Scatter back into global tensor
    #     T_global[i_idx, j_idx, :, :, k_idx] = T_active

    #     self.T_global = T_global



    # Effective coordinate transformation matrix for plane wave form
    def assemble_global_E_matrix(self):

        M = self.truncation_order
        N_bodies = self.num_bodies
        X = self.X_locations
        Y = self.Y_locations 
        L_ij_mat, alpha_ij_mat = PlaneWaveApproximation.get_L_ij_and_alpha_ij(X, Y, N_bodies)
        E_global = PlaneWaveApproximation.get_E_global(N_bodies, M, alpha_ij_mat)

        self.E_global = E_global # independnet of frequency, so only has 2 dims


    def assemble_global_D_matrix(self):
        # Stack all matrices into shape (N_bodies, K, K, N_omega) and add singleton axis 1 -> (N_bodies, 1, K, K, N_omega)
        self.D_global = np.stack(
            [body.diffraction_transfer_matrix for body in self.isolatedbody_list], 
            axis=0
        )[:, np.newaxis, :, :, :]

    
    # Effective diffraction transfer matrix for plane wave form
    def assemble_global_D_P_matrix(self,
                                 cut_off_distance=_default_interaction_solver_settings["cut_off_distance"],
                                 percent_decay_before_cut_off=_default_interaction_solver_settings["percent_decay_before_cut_off"]):
        N = self.num_bodies
        M = self.truncation_order
        K = 2*M+1
        k_0_vec = self.wavenumbers 
        X = self.X_locations
        Y = self.Y_locations
        N_omega = len(k_0_vec)
        r_0_list = []
        for isolatedbody in self.isolatedbody_list:
            r_0_list.append(isolatedbody.maximum_radial_distance)


        if self.D_global is None:
            self.assemble_global_D_matrix()
            D_global = self.D_global

        # D_P_global = np.zeros((N*(N-1),N*(2*M+1),N_omega), dtype=np.complex128)

        D_P_global = np.zeros((N, N, N-1, K, N_omega), dtype=np.complex128)

        for k in range(N): # Note, cut-off distanace is implenented in the function below
            R_k_times_D_k_P_mat = PlaneWaveApproximation.R_k_times_D_k_P(k,
                                                                        k_0_vec,
                                                                        M,
                                                                        X,
                                                                        Y,
                                                                        D_global,
                                                                        r_0_list, 
                                                                        cut_off_distance=cut_off_distance,
                                                                        percent_decay_before_cut_off=percent_decay_before_cut_off)
            # Replaces the entire 'for ell in range(N):' loop
            # (N-1, N*K, N_omega) -> (N-1, N, K, N_omega) -> (N, N-1, K, N_omega)
            D_P_global[k] = R_k_times_D_k_P_mat.reshape(N - 1, N, K, N_omega).transpose(1, 0, 2, 3)

        self.D_P_global = D_P_global
        

    def assemble_global_ambient_radiated_wave_coefficients(self, global_T_matrix):
        M = self.truncation_order
        N = self.num_bodies
        K = 2 * M + 1

        all_global_ambient_radiated_wave_coefficients = []

        for i_rad, isolatedbody_rad in enumerate(self.isolatedbody_list):
            n_rad_dofs = len(isolatedbody_rad.radiating_dofs)
            N_omega = isolatedbody_rad.wave_frequencies.shape[0]

            # Shape: (K, n_rad_dofs, N_omega)
            a_R_local = isolatedbody_rad.radiated_wave_coefficients

            # Allocate global output array for this radiating body:
            # Shape: (N * K, n_rad_dofs, N_omega)
            coeff_global = np.zeros((N * K, n_rad_dofs, N_omega), dtype=np.complex128)

            for i_inf in range(N):
                if i_rad == i_inf:
                    continue  # Remains zero block

                # T_block shape: (K, K, N_omega)
                T_block = global_T_matrix[i_inf, i_rad, :, :, :]

                # Compute matrix-vector product across all DOFs (j) and Frequencies (k) simultaneously
                # T_block: (m, n, k)  [m: output mode, n: input mode, k: frequency]
                # a_R_local: (n, j, k) [n: input mode, j: radiating dof, k: frequency]
                # Output: (m, j, k)    [m: output mode, j: radiating dof, k: frequency]
                res_block = np.einsum('mnk,njk->mjk', T_block, a_R_local)

                # Assign block to global matrix slice
                r0 = i_inf * K
                r1 = (i_inf + 1) * K
                coeff_global[r0:r1, :, :] = res_block

            all_global_ambient_radiated_wave_coefficients.append(coeff_global)

        self.a_A_R_global = all_global_ambient_radiated_wave_coefficients


    def assemble_global_ambient_incident_wave_coefficients(self):
        betas = self.wave_directions
        k_0_vec = self.wavenumbers
        M = self.truncation_order
        N = self.num_bodies
        K = 2 * M + 1

        # Extract all body coordinates into arrays
        X_vec = np.array([body.X_location for body in self.isolatedbody_list])
        Y_vec = np.array([body.Y_location for body in self.isolatedbody_list])

        # Single vectorized call computing all bodies, modes, frequencies, and angles in parallel
        coeff_4d = IsolatedBodySolver.compute_plane_wave_coefficients(
            M=M, beta=betas, a=1, k_0=k_0_vec, X=X_vec, Y=Y_vec
        )

        # Reshape (N_bodies, K, N_omega, N_beta) -> (N_bodies * K, N_omega, N_beta)
        self.a_A_I_global = coeff_4d.reshape(N * K, len(k_0_vec), len(betas))

     
    def assemble_global_added_mass_and_radiation_damping(self):
        num_omegas = self.wave_frequencies.shape[0]
        
        # 1. Extract radiating DOFs once
        radiating_dofs = [body.radiating_dofs for body in self.isolatedbody_list]
        self.radiating_dofs = radiating_dofs
        self.influenced_dofs = radiating_dofs

        # 2. Extract DOF counts per body and cumulative slice boundaries
        dof_counts = np.array([len(dofs) for dofs in radiating_dofs], dtype=np.intp)
        tot_dofs = int(dof_counts.sum())

        row_starts = np.empty(len(dof_counts) + 1, dtype=np.intp)
        row_starts[0] = 0
        np.cumsum(dof_counts, out=row_starts[1:])

        # 3. Pre-allocate output lists
        N_bodies = len(self.isolatedbody_list)
        A_list = [None] * N_bodies
        B_list = [None] * N_bodies

        # 4. Fill matrix blocks directly using slice bounds
        # Note: Using float64 (change to complex128 only if complex values are required downstream)
        dtype = np.float64  

        for i, body in enumerate(self.isolatedbody_list):
            r0, r1 = row_starts[i], row_starts[i + 1]
            cur_dofs = dof_counts[i]

            A_mat = np.zeros((tot_dofs, cur_dofs, num_omegas), dtype=dtype)
            A_mat[r0:r1, :, :] = body.added_mass
            A_list[i] = A_mat

            B_mat = np.zeros((tot_dofs, cur_dofs, num_omegas), dtype=dtype)
            B_mat[r0:r1, :, :] = body.radiation_damping
            B_list[i] = B_mat

        self.A_global = A_list
        self.B_global = B_list

    




    def assemble_all_global_data(self,
                                 waveform=_default_interaction_solver_settings["waveform"],
                                 cut_off_distance=_default_interaction_solver_settings["cut_off_distance"],
                                 percent_decay_before_cut_off=_default_interaction_solver_settings["percent_decay_before_cut_off"]
                                 ):

        # G_global N_DOF x (2*M+1)*N x N_omega
        start = time.perf_counter()
        self.assemble_global_force_transfer_matrix() 
        end = time.perf_counter()
        print(f"G_global: {(end - start)} s")

        # T_global (2*M+1)*N x (2*M+1)*N x N_omega 
        start = time.perf_counter()
        self.assemble_global_T_matrix(cut_off_distance=cut_off_distance,percent_decay_before_cut_off=percent_decay_before_cut_off) 
        end = time.perf_counter()
        print(f"T_global: {(end - start)} s")

        # a_A_I_global (2*M+1)*N x N_omega x N_beta
        start = time.perf_counter()
        self.assemble_global_ambient_incident_wave_coefficients() 
        end = time.perf_counter()
        print(f"a_A_I_global: {(end - start)} s")
        
        # a_A_R_global List of matrices (one per isolatedbody) of size (2*M+1)*N x N_rad_dofs x N_omega, where N_rad_dofs may be different for each isolatedbody
        start = time.perf_counter()
        self.assemble_global_ambient_radiated_wave_coefficients(self.T_global) 
        end = time.perf_counter()
        print(f"a_A_R_global: {(end - start)} s")

        # A_global and B_global Lists of matrices (one per isolatedbody) of size N_tot_dofs x N_rad_dofs x N_omega, where N_rad_dofs may be different for each isolatedbody and N_tot_dofs is total num of dofs
        start = time.perf_counter()
        self.assemble_global_added_mass_and_radiation_damping()
        end = time.perf_counter()
        print(f"A_global and B_global: {(end - start)} s")

        if waveform == 'cylindrical': # general cylindrical wave form for scattered and radiaterd waves
            
            # D_global (2*M+1)*N x (2*M+1)*N x N_omega
            self.assemble_global_D_matrix()
        
        elif waveform == 'plane': # plane wave form for scattered and radiated waves

            # E_global (2*M+1)*N x (N-1)*N, independent of frequency
            self.assemble_global_E_matrix()

            # D_P_global (N-1)*N x (2*M+1)*N x N_omega
            self.assemble_global_D_P_matrix(cut_off_distance=cut_off_distance,percent_decay_before_cut_off=percent_decay_before_cut_off)




    def _global_data_to_problems(self, waveform=_default_interaction_solver_settings["waveform"], num_bodies=None):

        interactionproblems = []

        # For MBE, set num_bodies for full array problem, not for MBE sub problem 
        if num_bodies is None:
            num_bodies = self.num_bodies

        for k, (omega, wavenumber) in enumerate(zip(self.wave_frequencies,self.wavenumbers)):
            # Diffraction problems
            for i, beta in enumerate(self.wave_directions):
                if waveform=='cylindrical': # general cylindrical wave form for scattered and radiaterd waves
                    interactionproblems.append(
                        CylindricalWaveDiffractionInteractionProblem(
                            omega=omega,
                            wavenumber=wavenumber,                                                                
                            dof_list=self.influenced_dofs,
                            G_global=self.G_global[:,:,k],
                            T_global=self.T_global[:,:,:,:,k],
                            D_global=self.D_global[:,:,:,:,k],
                            a_A_I_global=self.a_A_I_global[:,k,i],
                            beta=beta,
                            num_bodies=num_bodies,
                            truncation_order=self.truncation_order,
                            MBE_order=self.MBE_order,
                            MBE_body_indices=self.MBE_body_indices))
                    
                elif waveform=='plane': # plane wave form for scattered and radiated waves
                    interactionproblems.append(
                        PlaneWaveDiffractionInteractionProblem(
                            omega=omega,
                            wavenumber=wavenumber,                                                                
                            dof_list=self.influenced_dofs,
                            G_global=self.G_global[:,:,k],
                            E_global=self.E_global, # independent of frequency
                            D_P_global=self.D_P_global[:,:,:,:,k],
                            a_A_I_global=self.a_A_I_global[:,k,i],
                            beta=beta,
                            num_bodies=num_bodies,
                            truncation_order=self.truncation_order,
                            MBE_order=self.MBE_order,
                            MBE_body_indices=self.MBE_body_indices))
            
            # Radiation problems
            for b, isolatedbody in enumerate(self.isolatedbody_list):
                for j, rad_dof in enumerate(isolatedbody.radiating_dofs):
                    if waveform=='cylindrical': # general cylindrical wave form for scattered and radiaterd waves
                        interactionproblems.append(
                            CylindricalWaveRadiationInteractionProblem(
                                omega=omega,
                                wavenumber=wavenumber,                                                                
                                dof_list=self.influenced_dofs,
                                G_global=self.G_global[:,:,k],
                                T_global=self.T_global[:,:,:,:,k],
                                D_global=self.D_global[:,:,:,:,k],
                                a_A_R_global=self.a_A_R_global[b][:,j,k],
                                added_mass=self.A_global[b][:,j,k],
                                radiation_damping=self.B_global[b][:,j,k],
                                radiating_dof=rad_dof,
                                num_bodies=num_bodies,
                                truncation_order=self.truncation_order,
                                MBE_order=self.MBE_order,
                                MBE_body_indices=self.MBE_body_indices))
                        
                    elif waveform=='plane': # plane wave form for scattered and radiated waves
                        interactionproblems.append(
                        PlaneWaveRadiationInteractionProblem(
                            omega=omega,
                            wavenumber=wavenumber,                                                                
                            dof_list=self.influenced_dofs,
                            G_global=self.G_global[:,:,k],
                            E_global=self.E_global, # independent of frequency
                            D_P_global=self.D_P_global[:,:,:,:,k],
                            a_A_R_global=self.a_A_R_global[b][:,j,k],
                            added_mass=self.A_global[b][:,j,k],
                            radiation_damping=self.B_global[b][:,j,k],
                            radiating_dof=rad_dof,
                            num_bodies=num_bodies,
                            truncation_order=self.truncation_order,
                            MBE_order=self.MBE_order,
                            MBE_body_indices=self.MBE_body_indices))
                        
        return interactionproblems
    
    def global_data_to_problems(self,
                                interactionsolver):
        
        waveform=interactionsolver.waveform
        MBE_max_order=interactionsolver.MBE_max_order
        
        if MBE_max_order is None:
            self.assemble_all_global_data(waveform=interactionsolver.waveform,
                                            cut_off_distance=interactionsolver.cut_off_distance,
                                            percent_decay_before_cut_off=interactionsolver.percent_decay_before_cut_off)
            interactionproblems = self._global_data_to_problems(waveform=waveform)
        
        elif MBE_max_order is not None:
            self.assemble_global_added_mass_and_radiation_damping() # Needed for passive control
            num_bodies = self.num_bodies
            interactionproblems_for_all_orders = []

            for MBE_order in range(1,MBE_max_order+1):

                interactionproblems_for_MBE_order = []

                # Generate list of global data for all groups of MBE_order bodies
                list_of_global_data = self.assemble_global_data_list_for_MBE(MBE_order,
                                                                             interactionsolver)
                
                for global_data in list_of_global_data:
                    interactionproblems_for_MBE_order.extend(global_data._global_data_to_problems(waveform=waveform,num_bodies=num_bodies))
                    
                interactionproblems_for_all_orders.extend(interactionproblems_for_MBE_order)   
            
            interactionproblems = interactionproblems_for_all_orders

        return interactionproblems
    

    def assemble_global_data_list_for_MBE(self,
                                          MBE_order,
                                          interactionsolver):
        list_of_global_data = []

        list_of_isolated_body_indices = ManyBodyExpansion().generate_list_of_indices(MBE_order, self.num_bodies)        

        for isolated_body_indices in list_of_isolated_body_indices:
            global_data = self.assemble_global_data_for_MBE(MBE_order, isolated_body_indices, interactionsolver)
            list_of_global_data.append(global_data)

        return list_of_global_data   



    # method for generating assemble_global_data_for_MBE(num_bodies, isolated_body_indices)
    def assemble_global_data_for_MBE(self, MBE_order, isolated_body_indices, interactionsolver):

        # info for full array problem (quantities in self are for full array for this method)
        isolatedbody_list_old = self.isolatedbody_list
        X_locations_old = self.X_locations
        Y_locations_old = self.Y_locations
        orientation_angles_old = self.orientation_angles

        # info for sub array problem (MBE sub-problem)
        isolatedbody_list_new = [isolatedbody_list_old[i] for i in isolated_body_indices]
        X_locations_new = [X_locations_old[i] for i in isolated_body_indices]
        Y_locations_new = [Y_locations_old[i] for i in isolated_body_indices]
        orientation_angles_new = [orientation_angles_old[i] for i in isolated_body_indices]

        globaldata = GlobalData(isolatedbody_list=isolatedbody_list_new,
                            X_locations=X_locations_new,
                            Y_locations=Y_locations_new,
                            orientation_angles=orientation_angles_new,
                            wave_frequencies=self.wave_frequencies,
                            wavenumbers=self.wavenumbers,
                            wave_directions=self.wave_directions,
                            num_bodies=MBE_order,
                            truncation_order=self.truncation_order,
                            MBE_order=MBE_order,
                            MBE_body_indices=isolated_body_indices)
        
        globaldata.assemble_all_global_data(waveform=interactionsolver.waveform,
                                        cut_off_distance=interactionsolver.cut_off_distance,
                                        percent_decay_before_cut_off=interactionsolver.percent_decay_before_cut_off)


        return globaldata