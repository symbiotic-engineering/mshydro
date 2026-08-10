import numpy as np
from .besselfunctions import BesselFunctions
from .defaultvalues import (_default_environment_settings,
                            _default_isolated_body_solver_settings,
                            _default_interaction_solver_settings,
                            _default_matrix_settings)


class PlaneWaveApproximation:

    def __init__(self):
        raise NotImplementedError("PlaneWaveApproximation cannot be instanteated since it only contains static methods.")

    @staticmethod
    def get_L_ij_and_alpha_ij(X, Y, N):
        L_ij_mat = np.zeros((N,N))
        alpha_ij_mat = np.zeros((N,N))
        for i in range(N):
            for j in range(N):
                if i != j:
                    L_ij_mat[i,j] = np.sqrt((X[i] - X[j])**2 + (Y[i] - Y[j])**2)
                    alpha_ij_mat[i,j] = np.arctan2(Y[i] - Y[j], X[i] - X[j])

        return L_ij_mat, alpha_ij_mat

    @staticmethod
    def e_ij(M, alpha_ij):
        m_vals = np.arange(-M,M+1)
        e_ij_vec = np.exp(-1j * (alpha_ij + np.pi/2) * m_vals)
        return e_ij_vec
    
    @staticmethod
    def E_i(i, N, M, alpha_ij_mat):
        E_i_mat = np.zeros((2*M+1,N-1), dtype=np.complex128)
        j_ex_i = 0 # index that goes from 0 to N-1 and skips i=j case
        for j in range(N):
            if i!=j:        
                E_i_mat[:,j_ex_i] = PlaneWaveApproximation.e_ij(M, alpha_ij_mat[i,j])
                j_ex_i += 1    

        return E_i_mat
    
    @staticmethod
    def get_E_global(N, M, alpha_ij_mat):
        E_global_mat = np.zeros((N*(2*M+1),N*(N-1)), dtype=np.complex128)
        E_global_mat_mask = np.zeros_like(E_global_mat, dtype=bool)
        for i in range(N):
            E_global_mat[(2*M+1)*i:(2*M+1)*(i+1),(N-1)*i:(N-1)*(i+1)] = PlaneWaveApproximation.E_i(i, N, M, alpha_ij_mat)
            E_global_mat_mask[(2*M+1)*i:(2*M+1)*(i+1),(N-1)*i:(N-1)*(i+1)] = np.ones_like(E_global_mat[(2*M+1)*i:(2*M+1)*(i+1),(N-1)*i:(N-1)*(i+1)], dtype=bool)
        return E_global_mat, E_global_mat_mask
    
    @staticmethod
    def h_ki(k_0, M, L_ki, alpha_ki):
        m_vals = np.arange(-M,M+1)
        h_ki_vec = BesselFunctions.H2e(m_vals, k_0*L_ki) * np.exp(1j*m_vals*alpha_ki)
        return h_ki_vec
    
    @staticmethod
    def d_ki(k_0, M, L_ki, alpha_ki, D_i):
        d_ki_vec = PlaneWaveApproximation.h_ki(k_0, M, L_ki, alpha_ki) @ D_i
        return d_ki_vec

    @staticmethod
    def R_k_times_D_k_P(k, k_0_vec, M, X, Y, D_global, r_0_list,
                                 cut_off_distance=_default_interaction_solver_settings["cut_off_distance"],
                                 percent_decay_before_cut_off=_default_interaction_solver_settings["percent_decay_before_cut_off"]):

        # Get cut-off information
        cutoff = cut_off_distance
        percent_decay = percent_decay_before_cut_off

        N = len(X)
        N_omega = len(k_0_vec)
        R_k_times_D_k_P_mat = np.zeros(((N-1),N*(2*M+1),N_omega), dtype=np.complex128)
        R_k_times_D_k_P_mat_mask = np.zeros_like(R_k_times_D_k_P_mat, dtype=bool)

        for ii in range(len(k_0_vec)):
            i_ex_k = 0 # index that goes from 0 to N-1 and skips i=k case
            L_ij_mat, alpha_ij_mat = PlaneWaveApproximation.get_L_ij_and_alpha_ij(X, Y, N)
            L_ki_mat = L_ij_mat
            alpha_ki_mat = alpha_ij_mat
            for i in range(N):
                if i!=k:
                    D_i = D_global[(2*M+1)*i:(2*M+1)*(i+1),(2*M+1)*i:(2*M+1)*(i+1),ii]

                    # Compute or get specified cutoff distance
                    if percent_decay is not None:
                        cut_off_distance = 2/(np.pi*k_0_vec[ii] * (percent_decay * BesselFunctions.H2eEnvelope(r_0_list[i]*k_0_vec[ii])/100)**2)
                    elif cutoff is not None:
                        cut_off_distance = cutoff
                    else:
                        cut_off_distance = None

                    # Compute block matrix
                    if cut_off_distance is None or L_ki_mat[k,i]<cut_off_distance: # account for interaction
                        d_ki_vec = PlaneWaveApproximation.d_ki(k_0_vec[ii], M, L_ki_mat[k,i], alpha_ki_mat[k,i], D_i.squeeze()) 
                    else: # ignore interaction
                        d_ki_vec = np.zeros(2*M+1) 

                    R_k_times_D_k_P_mat[i_ex_k:(i_ex_k+1),i*(2*M+1):(i+1)*(2*M+1),ii] = d_ki_vec
                    R_k_times_D_k_P_mat_mask[i_ex_k:(i_ex_k+1),i*(2*M+1):(i+1)*(2*M+1),ii] = np.ones_like(d_ki_vec,dtype=bool)
                    i_ex_k += 1

        return R_k_times_D_k_P_mat, R_k_times_D_k_P_mat_mask