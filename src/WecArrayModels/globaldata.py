import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import lu_factor, lu_solve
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
        N_bodies = self.num_bodies
        G_width = (2*M+1)*N_bodies
        N_omega = len(self.isolatedbody_list[0].wave_frequencies)
        N_inf_dofs_list = []
        for isolatedbody in self.isolatedbody_list:
            N_inf_dofs_list.append(len(isolatedbody.influenced_dofs))
        N_inf_dofs = np.sum(N_inf_dofs_list)
        
        G_global = np.zeros((N_inf_dofs,G_width,N_omega),dtype=np.complex128)
        dof_count = 0
        for i, isolatedbody in enumerate(self.isolatedbody_list):
            G_global[dof_count:dof_count+N_inf_dofs_list[i],i*(2*M+1):(i+1)*(2*M+1),:] = isolatedbody.force_transfer_matrix
            dof_count += N_inf_dofs_list[i]
        
        self.G_global = G_global
        
    
    # Coordinate transformation matrix for general cylindrical wave form
    def assemble_global_T_matrix(self,
                                 cut_off_distance=_default_interaction_solver_settings["cut_off_distance"],
                                 percent_decay_before_cut_off=_default_interaction_solver_settings["percent_decay_before_cut_off"]):

        # Get cut-off information
        cutoff = cut_off_distance
        percent_decay = percent_decay_before_cut_off

        k_0_vec = self.wavenumbers 
        N_omega = len(k_0_vec)
        
        r_0_list = []
        for isolatedbody in self.isolatedbody_list:
            r_0_list.append(isolatedbody.maximum_radial_distance)

   
        X = self.X_locations
        Y = self.Y_locations

        M = self.truncation_order
        N_bodies = self.num_bodies

        size = N_bodies * (2*M+1)
        T_global = np.zeros((size, size, N_omega), dtype=np.complex128)
        T_global_mask = np.zeros_like(T_global, dtype=bool)
        m_vals = np.arange(-M, M+1)
        
        m_mat = m_vals[:, None, None]     # (2M+1, 1, 1)
        n_mat = m_vals[None, :, None]     # (1, 2M+1, 1)
        diff_mat = m_mat - n_mat    # (2M+1, 2M+1, 1)

        
        for i in range(N_bodies): # influneced
            for j in range(N_bodies): # scattering or radiating from
                for k in range(N_omega):
                    if i != j:
                        L_ij = np.sqrt((X[i] - X[j])**2 + (Y[i] - Y[j])**2)
                        alpha_ij = np.arctan2(Y[i] - Y[j], X[i] - X[j])

                        # Compute or get specified cutoff distance
                        if percent_decay is not None:
                            cut_off_distance = 2/(np.pi*k_0_vec[k] * (percent_decay * BesselFunctions.H2eEnvelope(r_0_list[j]*k_0_vec[k])/100)**2)
                        elif cutoff is not None:
                            cut_off_distance = cutoff
                        else:
                            cut_off_distance = None

                        # Compute block matrix
                        if cut_off_distance is None or L_ij<cut_off_distance: # account for interaction
                            # Compute T_ij with broadcasting
                            T_ij = BesselFunctions.H2e(diff_mat, k_0_vec[k] * L_ij) \
                                    * np.exp(1j * diff_mat * alpha_ij)
                        else: # ignore interaction
                            T_ij = np.zeros_like(diff_mat)                

                        # Assign transposed block
                        T_global[(2*M+1)*i:(2*M+1)*(i+1),
                                (2*M+1)*j:(2*M+1)*(j+1),
                                k] = T_ij.transpose(1, 0, 2).squeeze()

                        # Track dense blocks
                        T_global_mask[(2*M+1)*i:(2*M+1)*(i+1),
                                (2*M+1)*j:(2*M+1)*(j+1),
                                k] = np.ones_like(T_ij.transpose(1, 0, 2).squeeze(), dtype=bool)
        self.T_global = T_global
        self.T_global_mask = T_global_mask


    # Effective coordinate transformation matrix for plane wave form
    def assemble_global_E_matrix(self):

        M = self.truncation_order
        N_bodies = self.num_bodies
        X = self.X_locations
        Y = self.Y_locations 
        L_ij_mat, alpha_ij_mat = PlaneWaveApproximation.get_L_ij_and_alpha_ij(X, Y, N_bodies)
        E_global, E_global_mask = PlaneWaveApproximation.get_E_global(N_bodies, M, alpha_ij_mat)

        self.E_global = E_global # independnet of frequency, so only has 2 dims
        self.E_global_mask = E_global_mask
    

        
    # Diffraction transfer matrix for general cylindrical wave form
    def assemble_global_D_matrix(self):

        M = self.truncation_order
        N_bodies = self.num_bodies
        D_width = (2*M+1)*N_bodies
        N_omega = len(self.isolatedbody_list[0].wave_frequencies)

        D_global = np.zeros((D_width,D_width,N_omega),dtype=np.complex128)
        D_global_mask = np.zeros_like(D_global, dtype=bool)
        for i, isolatedbody in enumerate(self.isolatedbody_list):
            D_global[i*(2*M+1):(i+1)*(2*M+1),i*(2*M+1):(i+1)*(2*M+1),:] = isolatedbody.diffraction_transfer_matrix
            D_global_mask[i*(2*M+1):(i+1)*(2*M+1),i*(2*M+1):(i+1)*(2*M+1),:] = np.ones_like(isolatedbody.diffraction_transfer_matrix, dtype=bool)

        self.D_global = D_global
        self.D_global_mask = D_global_mask
    
    # Effective diffraction transfer matrix for plane wave form
    def assemble_global_D_P_matrix(self,
                                 cut_off_distance=_default_interaction_solver_settings["cut_off_distance"],
                                 percent_decay_before_cut_off=_default_interaction_solver_settings["percent_decay_before_cut_off"]):
        N = self.num_bodies
        M = self.truncation_order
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

        D_P_global = np.zeros((N*(N-1),N*(2*M+1),N_omega), dtype=np.complex128)
        D_P_global_mask = np.zeros_like(D_P_global, dtype=bool)
        for k in range(N): # Note, cut-off distanace is implenented in the function below
            R_k_times_D_k_P_mat, R_k_times_D_k_P_mat_mask = PlaneWaveApproximation.R_k_times_D_k_P(k,
                                                                                        k_0_vec,
                                                                                        M,
                                                                                        X,
                                                                                        Y,
                                                                                        D_global,
                                                                                        r_0_list, 
                                                                                        cut_off_distance=cut_off_distance,
                                                                                        percent_decay_before_cut_off=percent_decay_before_cut_off)
            D_P_global[k*(N-1):(k+1)*(N-1),:,:] = R_k_times_D_k_P_mat
            D_P_global_mask[k*(N-1):(k+1)*(N-1),:,:] = R_k_times_D_k_P_mat_mask
        
        self.D_P_global = D_P_global
        self.D_P_global_mask = D_P_global_mask
        
    
    def assemble_global_ambient_radiated_wave_coefficients(self, global_T_matrix):
        M = self.truncation_order
        N = self.num_bodies
        all_global_ambient_radiated_wave_coefficients = [] # each element is an array corresponding to a radiating WEC
        name_dof_list = [] 
        for i_rad, isolatedbody_rad in enumerate(self.isolatedbody_list): # radiating WEC
            global_radiated_wave_coefficients = np.zeros((N*(2*M+1), len(isolatedbody_rad.radiating_dofs), len(isolatedbody_rad.wave_frequencies)), dtype=np.complex128) 
            for j, radiating_dof in enumerate(isolatedbody_rad.radiating_dofs):
                for k, omega in enumerate(isolatedbody_rad.wave_frequencies):
                    name_dof_list.append((isolatedbody_rad.name, radiating_dof))
                    local_radiated_wave_coefficient = isolatedbody_rad.radiated_wave_coefficients[:,j,k]
                    for i_inf, isolatedbody_inf in enumerate(self.isolatedbody_list): # influenced WEC    
                        if i_rad != i_inf: # otherwise, column of zero                    
                            global_radiated_wave_coefficients[i_inf*(2*M+1):(i_inf+1)*(2*M+1), j, k] = global_T_matrix[(2*M+1)*i_inf:(2*M+1)*(i_inf+1), (2*M+1)*i_rad:(2*M+1)*(i_rad+1), k] @ local_radiated_wave_coefficient
            all_global_ambient_radiated_wave_coefficients.append(global_radiated_wave_coefficients)
        self.a_A_R_global = all_global_ambient_radiated_wave_coefficients
    
    def assemble_global_ambient_incident_wave_coefficients(self):
        betas = self.wave_directions
        M = self.truncation_order
        k_0_vec = self.wavenumbers # assume all isolatedbodies have same omegas
        N = self.num_bodies
        global_ambient_incident_wave_coefficients = np.zeros((N*(2*M+1), len(k_0_vec), len(betas)), dtype=np.complex128) 
        for k, k_0 in enumerate(k_0_vec):
            for j, beta in enumerate(betas):
                for i, isolatedbody in enumerate(self.isolatedbody_list):
                    global_ambient_incident_wave_coefficients[i*(2*M+1):(i+1)*(2*M+1), k, j] = IsolatedBodySolver.compute_plane_wave_coefficients(M=M, beta=beta, a=1, k_0=k_0, X=isolatedbody.X_location, Y=isolatedbody.Y_location)
        self.a_A_I_global = global_ambient_incident_wave_coefficients

    def assemble_global_added_mass_and_radiation_damping(self):

        A_list = []
        B_list = []
        
        num_omegas = len(self.wave_frequencies)
        self.radiating_dofs = [isolatedbody.radiating_dofs for isolatedbody in self.isolatedbody_list]
        self.influenced_dofs = self.radiating_dofs
        tot_dofs = np.sum([len(isolatedbody.radiating_dofs) for isolatedbody in self.isolatedbody_list])  
        cum_dofs = 0
        for isolatedbody in self.isolatedbody_list:
            cur_dofs = len(isolatedbody.radiating_dofs)           
            A_mat = np.zeros((tot_dofs, cur_dofs, num_omegas),dtype=np.complex128)
            A_mat[cum_dofs:cum_dofs+cur_dofs,:,:] = isolatedbody.added_mass
            B_mat = np.zeros((tot_dofs, cur_dofs, num_omegas),dtype=np.complex128)
            B_mat[cum_dofs:cum_dofs+cur_dofs,:,:] = isolatedbody.radiation_damping
            A_list.append(A_mat)
            B_list.append(B_mat)
            cum_dofs += cur_dofs

        self.A_global = A_list
        self.B_global = B_list

    




    def assemble_all_global_data(self,
                                 waveform=_default_interaction_solver_settings["waveform"],
                                 cut_off_distance=_default_interaction_solver_settings["cut_off_distance"],
                                 percent_decay_before_cut_off=_default_interaction_solver_settings["percent_decay_before_cut_off"]
                                 ):

        # G_global N_DOF x (2*M+1)*N x N_omega
        self.assemble_global_force_transfer_matrix() 

        # T_global (2*M+1)*N x (2*M+1)*N x N_omega 
        self.assemble_global_T_matrix(cut_off_distance=cut_off_distance,percent_decay_before_cut_off=percent_decay_before_cut_off) 

        # a_A_I_global (2*M+1)*N x N_omega x N_beta
        self.assemble_global_ambient_incident_wave_coefficients() 
        
        # a_A_R_global List of matrices (one per isolatedbody) of size (2*M+1)*N x N_rad_dofs x N_omega, where N_rad_dofs may be different for each isolatedbody
        self.assemble_global_ambient_radiated_wave_coefficients(self.T_global) 

        # A_global and B_global Lists of matrices (one per isolatedbody) of size N_tot_dofs x N_rad_dofs x N_omega, where N_rad_dofs may be different for each isolatedbody and N_tot_dofs is total num of dofs
        self.assemble_global_added_mass_and_radiation_damping()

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
                            T_global=self.T_global[:,:,k],
                            D_global=self.D_global[:,:,k],
                            T_global_mask=self.T_global_mask[:,:,k],
                            D_global_mask=self.D_global_mask[:,:,k],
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
                            D_P_global=self.D_P_global[:,:,k],
                            E_global_mask=self.E_global_mask, # independent of frequency
                            D_P_global_mask=self.D_P_global_mask[:,:,k],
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
                                T_global=self.T_global[:,:,k],
                                D_global=self.D_global[:,:,k],
                                T_global_mask=self.T_global_mask[:,:,k],
                                D_global_mask=self.D_global_mask[:,:,k],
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
                            D_P_global=self.D_P_global[:,:,k],
                            E_global_mask=self.E_global_mask, # independent of frequency
                            D_P_global_mask=self.D_P_global_mask[:,:,k],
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