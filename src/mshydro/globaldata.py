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
                 coupled_bodies=None,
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
        self.coupled_bodies = coupled_bodies # (num_bodies, num_bodies) bool, set with T_global. None if no cut-off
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
       
    # Distances and angles between bodies, and which of them interact at each frequency
    def compute_interaction_mask(self,
                                 cut_off_distance=_default_interaction_solver_settings["cut_off_distance"],
                                 percent_decay_before_cut_off=_default_interaction_solver_settings["percent_decay_before_cut_off"]):
        """Returns L_mat and alpha_mat (N_bodies, N_bodies), the distance and angle from source body j to
        receiver body i, and interaction_mask (N_bodies, N_bodies, N_omega), True if body j's waves reach
        body i (False beyond the cut-off and for i=j)."""
        k_0_vec = np.asarray(self.wavenumbers) # Shape: (N_omega,)
        r_0_vec = np.array([body.maximum_radial_distance for body in self.isolatedbody_list]) # Shape: (N_bodies,)
        X = np.asarray(self.X_locations) # Shape: (N_bodies,)
        Y = np.asarray(self.Y_locations) # Shape: (N_bodies,)
        N_bodies = self.num_bodies
        N_omega = k_0_vec.shape[0]

        # Pairwise spatial geometry
        dX = X[:, None] - X[None, :]
        dY = Y[:, None] - Y[None, :]
        L_mat = np.hypot(dX, dY)
        alpha_mat = np.arctan2(dY, dX)

        # Off-diagonal mask (i != j)
        interaction_mask = np.broadcast_to(~np.eye(N_bodies, dtype=bool)[:, :, None], (N_bodies, N_bodies, N_omega))

        if percent_decay_before_cut_off is not None:
            # cut-off per source body j and frequency k: shape (N_bodies, N_omega)
            env_val = BesselFunctions.H2eEnvelope(r_0_vec[:, None] * k_0_vec[None, :])
            cutoff_mat = 2.0 / (np.pi * k_0_vec[None, :] * (percent_decay_before_cut_off * env_val / 100.0)**2)
            interaction_mask = interaction_mask & (L_mat[:, :, None] < cutoff_mat[None, :, :])
        elif cut_off_distance is not None:
            interaction_mask = interaction_mask & (L_mat[:, :, None] < cut_off_distance)

        return L_mat, alpha_mat, interaction_mask

    def assemble_global_T_matrix(self,
                                  cut_off_distance=_default_interaction_solver_settings["cut_off_distance"],
                                  percent_decay_before_cut_off=_default_interaction_solver_settings["percent_decay_before_cut_off"]):
    
            k_0_vec = np.asarray(self.wavenumbers) # Shape: (N_omega,)
            N_omega = k_0_vec.shape[0]
            M = self.truncation_order
            N_bodies = self.num_bodies
            K = 2 * M + 1
    
            # Geometry and interaction mask (True = Include Coupling, False = Distance >= Cutoff or Self-Interaction)
            L_mat, alpha_mat, interaction_mask = self.compute_interaction_mask(cut_off_distance, percent_decay_before_cut_off)
    
            # Bodies coupled at any frequency, in either direction (used to skip MBE groups beyond the cut-off)
            if cut_off_distance is not None or percent_decay_before_cut_off is not None:
                coupled_bodies = interaction_mask.any(axis=2)
                self.coupled_bodies = coupled_bodies | coupled_bodies.T
            else:
                self.coupled_bodies = None

            # Initialize full zero array
            T_global = np.zeros((N_bodies, N_bodies, K, K, N_omega), dtype=np.complex128)
    
            # If no pairs are within cutoff, return all-zeros matrix immediately
            if not np.any(interaction_mask):
                self.T_global = T_global
                return
    
            # 4. Compute modes diff_mat: (K, K) where K = 2M+1
            m_vals = np.arange(-M, M + 1)
            diff_mat = m_vals[None, :] - m_vals[:, None]  # (n - m)

            # Active interacting indices
            i_idx, j_idx, k_idx = np.where(interaction_mask)

            L_vals = L_mat[i_idx, j_idx]          
            alpha_vals = alpha_mat[i_idx, j_idx]  
            k0_vals = k_0_vec[k_idx]             

            kL_vals = k0_vals * L_vals           

   
            # Transposed difference operator: (m - n) = -diff_mat
            diff_T_3d = (-diff_mat)[:, :, None]  # Shape: (K, K, 1)

            # --- OPTIMIZED HANKEL EVALUATION WITH NEGATIVE REFLECTION ---
            # 1. Non-negative orders only: [0, 1, ..., 2M] (Length: 2M + 1)
            pos_orders = np.arange(0, 2 * M + 1)  # Shape: (2M+1,)
            
            # 2. Compute Hankel values ONLY for non-negative orders: (2M+1, P)
            H_pos = BesselFunctions.H1e(pos_orders[:, None], kL_vals[None, :])
            
            # 3. Reflect for negative orders: H_{-n}(z) = (-1)^n * H_n(z)
            # Orders 1 to 2M flipped with alternating signs for orders -1 to -2M
            sign_factors = np.power(-1.0, pos_orders[1:])[:, None]  # Shape: (2M, 1)
            H_neg = H_pos[1:] * sign_factors                        # Shape: (2M, P)
            
            # 4. Concatenate to build full range [-2M, ..., 0, ..., +2M] (Length: 4M + 1)
            # H_neg[::-1] flips -1..-2M into order -2M..-1. Need 4M+1 since diffeence spans this many vals.
            H_unique = np.concatenate((H_neg[::-1], H_pos), axis=0)  # Shape: (4M+1, P)

            # 5. Map (-diff_mat) values in [-2M, 2M] to indices in [0, 4M]
            lookup_indices = (-diff_mat) + 2 * M  # Shape: (K, K)
            
            # 6. Gather Hankel values to (K, K, P) matrix structure
            H_vals = H_unique[lookup_indices, :]

            # Graf's addition theorem. T_global[i,j][m,n] maps outgoing mode n of source body j to
            # incident mode m at receiver body i (the transpose of T_ij in the paper):
            #   T_global[i,j][m,n] = H_{n-m}(k L_ij) e^{i(n-m) alpha_ij}
            #                      = H_{m-n}(k L_ij) e^{-i(m-n)(alpha_ij + pi)},
            # with alpha_ij = atan2(Y_i - Y_j, X_i - X_j) pointing from source j to receiver i.
            phase_vals = np.exp(-1j * diff_T_3d * (alpha_vals[None, None, :] + np.pi))

            T_active = H_vals * phase_vals  # Shape: (K, K, P)

            # 5. Scatter active block evaluations back into global matrix
            T_global[i_idx, j_idx, :, :, k_idx] = np.moveaxis(T_active, -1, 0) # push P axis to front for broadcasting

            self.T_global = T_global


    # Effective coordinate transformation matrix for plane wave form
    def assemble_global_E_matrix(self):

        M = self.truncation_order
        N_bodies = self.num_bodies
        X = self.X_locations
        Y = self.Y_locations 
        L_ij_mat, alpha_ij_mat = PlaneWaveApproximation.get_L_ij_and_alpha_ij(X, Y, N_bodies)
        E_global = PlaneWaveApproximation.get_E_global(N_bodies, M, alpha_ij_mat)

        self.E_global = E_global # independnet of frequency, so only has 2 dims


    def assemble_global_D_matrix(self,
                                 relative_tolerance=_default_matrix_settings["D_relative_tolerance_for_zeroing"]):
        # Stack all matrices into shape (N_bodies, K, K, N_omega) and add singleton axis 1 -> (N_bodies, 1, K, K, N_omega)
        D_global = np.stack(
            [body.diffraction_transfer_matrix for body in self.isolatedbody_list],
            axis=0
        )[:, np.newaxis, :, :, :]

        # Zero entries below relative_tolerance * (largest entry of that body's D at that frequency).
        # At low frequency the high-order entries of D are fitting noise (physically they decay like
        # (k r_0)^(2|m|)), and the Hankel functions in T (orders up to 2M at small k L) amplify them
        # by many orders of magnitude, which makes I - D T unstable (e.g. GMRES fails to converge).
        if relative_tolerance is not None and relative_tolerance > 0:
            # (np.stack made a copy, so the isolated bodies' own cached matrices are not modified)
            D_max = np.abs(D_global).max(axis=(2, 3), keepdims=True)
            D_global[np.abs(D_global) < relative_tolerance * D_max] = 0

        self.D_global = D_global

    
    # Effective diffraction transfer matrix for plane wave form
    def assemble_global_D_P_matrix(self,
                                 cut_off_distance=_default_interaction_solver_settings["cut_off_distance"],
                                 percent_decay_before_cut_off=_default_interaction_solver_settings["percent_decay_before_cut_off"]):
        N = self.num_bodies
        K = 2*self.truncation_order+1
        N_omega = len(self.wavenumbers)

        if self.D_global is None:
            self.assemble_global_D_matrix()

        L_mat, alpha_mat, interaction_mask = self.compute_interaction_mask(cut_off_distance, percent_decay_before_cut_off)
        d = PlaneWaveApproximation.get_d_global(self.wavenumbers, self.truncation_order, L_mat, alpha_mat,
                                                interaction_mask, self.D_global[:, 0])

        # Row vector d[k,i] goes in column block i and row i_ex_k (body i in the list that skips body k)
        # of body k's block: D_P_global[k, i, i_ex_k, :, :]
        D_P_global = np.zeros((N, N, N-1, K, N_omega), dtype=np.complex128)
        k_idx, i_idx = np.nonzero(~np.eye(N, dtype=bool))
        D_P_global[k_idx, i_idx, i_idx - (i_idx > k_idx)] = d[k_idx, i_idx]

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

        # T_global N x N x (2*M+1) x (2*M+1) x N_omega 
        start = time.perf_counter()
        self.assemble_global_T_matrix(cut_off_distance=cut_off_distance,percent_decay_before_cut_off=percent_decay_before_cut_off) 
        end = time.perf_counter()

        # a_A_I_global (2*M+1)*N x N_omega x N_beta
        start = time.perf_counter()
        self.assemble_global_ambient_incident_wave_coefficients() 
        end = time.perf_counter()
        
        # a_A_R_global List of matrices (one per isolatedbody) of size (2*M+1)*N x N_rad_dofs x N_omega, where N_rad_dofs may be different for each isolatedbody
        start = time.perf_counter()
        self.assemble_global_ambient_radiated_wave_coefficients(self.T_global) 
        end = time.perf_counter()

        # A_global and B_global Lists of matrices (one per isolatedbody) of size N_tot_dofs x N_rad_dofs x N_omega, where N_rad_dofs may be different for each isolatedbody and N_tot_dofs is total num of dofs
        start = time.perf_counter()
        self.assemble_global_added_mass_and_radiation_damping()
        end = time.perf_counter()

        if waveform == 'cylindrical': # general cylindrical wave form for scattered and radiaterd waves
            
            # D_global (N_bodies, 1, K, K, N_omega)
            self.assemble_global_D_matrix()
        
        elif waveform == 'plane': # plane wave form for scattered and radiated waves

            # E_global 1 x N x (2*M+1) x (N-1), independent of frequency
            self.assemble_global_E_matrix()

            # D_P_global (N, N, N-1, K, N_omega)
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
            interactionproblems = self._global_data_to_problems(waveform=waveform)
        
        elif MBE_max_order is not None:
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

        # Skip groups that the cut-off leaves uncoupled (their MBE correction is zero)
        list_of_isolated_body_indices = ManyBodyExpansion().generate_list_of_indices_to_solve(MBE_order,
                                                                                              interactionsolver.MBE_max_order,
                                                                                              self.num_bodies,
                                                                                              self.coupled_bodies)

        for isolated_body_indices in list_of_isolated_body_indices:
            global_data = self.assemble_global_data_for_MBE(MBE_order, isolated_body_indices,interactionsolver.waveform)
            list_of_global_data.append(global_data)

        return list_of_global_data   



    # method for generating assemble_global_data_for_MBE(num_bodies, isolated_body_indices)
    def assemble_global_data_for_MBE(self, MBE_order, isolated_body_indices, waveform):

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

        globaldata_MBE_group = GlobalData(isolatedbody_list=isolatedbody_list_new,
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

        # Must slice global data for entire array (contained in self) to be just for each MBE group.
        # Doing this avoids repeating computations (via globaldata.assemble_all_global_data) unnessisarily.
        globaldata_MBE_group.slice_for_MBE_group(self, isolated_body_indices, waveform)

        return globaldata_MBE_group

    

    def slice_for_MBE_group(self, globaldata_full_array, isolated_body_indices, waveform):

        N_omega = len(globaldata_full_array.wave_frequencies)
        N_beta = len(globaldata_full_array.wave_directions)
        M = globaldata_full_array.truncation_order
        block_width = 2 * M + 1
        

        # Full array
        N_inf_dofs_full_array = np.array([len(body.influenced_dofs) for body in globaldata_full_array.isolatedbody_list])
        cum_N_inf_dofs_full_array = np.empty(len(N_inf_dofs_full_array) + 1, dtype=np.intp)
        cum_N_inf_dofs_full_array[0] = 0
        np.cumsum(N_inf_dofs_full_array, out=cum_N_inf_dofs_full_array[1:])

        G_width_full_array = block_width * len(globaldata_full_array.isolatedbody_list)

        # Sub array
        N_inf_dofs_group = np.array([len(body.influenced_dofs) for body in self.isolatedbody_list])
        cum_N_inf_dofs_group = np.empty(len(N_inf_dofs_group) + 1, dtype=np.intp)
        cum_N_inf_dofs_group[0] = 0
        np.cumsum(N_inf_dofs_group, out=cum_N_inf_dofs_group[1:])
        N_group = len(self.isolatedbody_list)
        G_width_group = block_width * N_group
        N_inf_dofs_group_tot = np.sum(N_inf_dofs_group)

        # G_global N_DOF x (2*M+1)*N x N_omega
        G_global_group = np.zeros((N_inf_dofs_group_tot, G_width_group, N_omega), dtype=np.complex128)
        for i, ind in enumerate(isolated_body_indices):
            G_global_group[cum_N_inf_dofs_group[i]:cum_N_inf_dofs_group[i+1],block_width*i:block_width*(i+1),:] = globaldata_full_array.G_global[cum_N_inf_dofs_full_array[ind]:cum_N_inf_dofs_full_array[ind+1],
                                                                 block_width*ind:block_width*(ind+1),:]
        self.G_global = G_global_group

        # T_global N x N x (2*M+1) x (2*M+1) x N_omega 
        T_global_group = np.zeros((N_group, N_group, block_width, block_width, N_omega), dtype=np.complex128)
        for i, ind in enumerate(isolated_body_indices):
            for j, jnd in enumerate(isolated_body_indices):
                if i!=j:
                    T_global_group[i,j,:,:,:] = globaldata_full_array.T_global[ind,jnd,:,:,:]
        self.T_global = T_global_group

        # a_A_I_global (2*M+1)*N x N_omega x N_beta
        a_A_I_global_group = np.zeros((G_width_group, N_omega, N_beta), dtype=np.complex128)
        for i, ind in enumerate(isolated_body_indices):
            a_A_I_global_group[block_width*i:block_width*(i+1),:,:] = globaldata_full_array.a_A_I_global[block_width*ind:block_width*(ind+1),:,:] 
        self.a_A_I_global = a_A_I_global_group
        
        # a_A_R_global List of matrices (one per isolatedbody) of size (2*M+1)*N x N_rad_dofs x N_omega, where N_rad_dofs may be different for each isolatedbody
        a_A_R_global_group = [None] * N_group
        for i, ind in enumerate(isolated_body_indices):
            N_rad_dofs_group = N_inf_dofs_full_array[ind]
            a_A_R_global_group[i] = np.zeros((G_width_group, N_rad_dofs_group, N_omega), dtype=np.complex128)
            for j, jnd in enumerate(isolated_body_indices):
                if i!=j:
                    a_A_R_global_group[i][block_width*j:block_width*(j+1),:,:] = globaldata_full_array.a_A_R_global[ind][block_width*jnd:block_width*(jnd+1),
                                                                                                                        :,
                                                                                                                        :]
        self.a_A_R_global = a_A_R_global_group

        # A_global and B_global Lists of matrices (one per isolatedbody) of size N_tot_dofs x N_rad_dofs x N_omega, where N_rad_dofs may be different for each isolatedbody and N_tot_dofs is total num of dofs
        A_list_group = [None] * N_group
        B_list_group = [None] * N_group
        rad_dofs_group = [None] * N_group
        inf_dofs_group = [None] * N_group
        for i, ind in enumerate(isolated_body_indices):
            N_rad_dofs_group = N_inf_dofs_full_array[ind]
            A_list_group[i] = np.zeros((N_inf_dofs_group_tot, N_rad_dofs_group, N_omega), dtype=np.complex128)
            B_list_group[i] = np.zeros((N_inf_dofs_group_tot, N_rad_dofs_group, N_omega), dtype=np.complex128)

            A_list_group[i][cum_N_inf_dofs_group[i]:cum_N_inf_dofs_group[i+1],:,:] = globaldata_full_array.A_global[ind][cum_N_inf_dofs_full_array[ind]:cum_N_inf_dofs_full_array[ind+1],
                                                                                                                         :,:]
            B_list_group[i][cum_N_inf_dofs_group[i]:cum_N_inf_dofs_group[i+1],:,:] = globaldata_full_array.B_global[ind][cum_N_inf_dofs_full_array[ind]:cum_N_inf_dofs_full_array[ind+1],
                                                                                                                         :,:]
            rad_dofs_group[i] = globaldata_full_array.radiating_dofs[ind]
            inf_dofs_group[i] = globaldata_full_array.influenced_dofs[ind]

        self.A_global = A_list_group
        self.B_global = B_list_group
        self.radiating_dofs = rad_dofs_group
        self.influenced_dofs = inf_dofs_group

        if waveform == 'cylindrical': # general cylindrical wave form for scattered and radiaterd waves
            
            # D_global (N_bodies, 1, K, K, N_omega)
            D_global_group = np.zeros((N_group, 1, block_width, block_width, N_omega), dtype=np.complex128)
            for i, ind in enumerate(isolated_body_indices):
                D_global_group[i,:,:,:,:] = globaldata_full_array.D_global[ind,:,:,:,:]
            self.D_global = D_global_group
        
        elif waveform == 'plane': # plane wave form for scattered and radiated waves

            # E_global 1 x N x (2*M+1) x (N-1), independent of frequency
            E_global_group = np.zeros((1, N_group, block_width, N_group-1), dtype=np.complex128)
            for i, ind in enumerate(isolated_body_indices):
                for j, jnd in enumerate(isolated_body_indices):
                    if ind!=jnd:
                        if jnd>ind:
                            jnd_mod = jnd-1
                        else:
                            jnd_mod = jnd
                        if j>i:
                            j_mod = j-1
                        else:
                            j_mod = j
                        E_global_group[:,i,:,j_mod] = globaldata_full_array.E_global[:,ind,:,jnd_mod]

            self.E_global = E_global_group



            # D_P_global (N, N, N-1, K, N_omega)
            D_P_global_group = np.zeros((N_group, N_group, N_group-1, block_width, N_omega), dtype=np.complex128)
            for i, ind in enumerate(isolated_body_indices):
                for j, jnd in enumerate(isolated_body_indices):
                    if ind!=jnd:
                        if jnd>ind:
                            jnd_mod = jnd-1
                        else:
                            jnd_mod = jnd
                        if j>i:
                            j_mod = j-1
                        else:
                            j_mod = j
                        D_P_global_group[i,j,j_mod,:,:] = globaldata_full_array.D_P_global[ind,jnd,jnd_mod,:,:]

            self.D_P_global = D_P_global_group


