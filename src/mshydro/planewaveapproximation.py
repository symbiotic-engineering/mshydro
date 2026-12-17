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
        X = np.asarray(X)
        Y = np.asarray(Y)
        dX = X[:, None] - X[None, :]
        dY = Y[:, None] - Y[None, :]
        L_ij_mat = np.hypot(dX, dY)
        alpha_ij_mat = np.arctan2(dY, dX)

        return L_ij_mat, alpha_ij_mat

    @staticmethod
    def e_ij(M, alpha_ij):
        m_vals = np.arange(-M,M+1)
        # e_ij_vec = np.exp(-1j * (alpha_ij + np.pi/2) * m_vals)
        e_ij_vec = np.exp(1j * (np.pi/2 - alpha_ij) * m_vals)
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
        K = 2*M+1
        E_global_mat = np.zeros((1,N,K,N-1), dtype=np.complex128)
        for i in range(N):
            E_global_mat[0,i,:,:] = PlaneWaveApproximation.E_i(i, N, M, alpha_ij_mat)
        return E_global_mat
    
    @staticmethod
    def h_ki(k_0, M, L_ki, alpha_ki):
        m_vals = np.arange(-M,M+1)
        # h_ki_vec = BesselFunctions.H2e(m_vals, k_0*L_ki) * np.exp(1j*m_vals*alpha_ki)
        h_ki_vec = BesselFunctions.H1e(m_vals, k_0*L_ki) * np.exp(1j*m_vals*alpha_ki)
        return h_ki_vec
    
    @staticmethod
    def get_d_global(k_0_vec, M, L_mat, alpha_mat, interaction_mask, D_global):
        """Row vectors d_ki = h_ki @ D_i for every receiver body k, source body i and frequency.

        L_mat, alpha_mat: (N, N) distance and angle from source i to receiver k. interaction_mask:
        (N, N, N_omega), False where the interaction is ignored (d_ki is zero there). D_global:
        (N, 2M+1, 2M+1, N_omega). Returns an array of shape (N, N, 2M+1, N_omega)."""
        k_0_vec = np.asarray(k_0_vec)
        N = L_mat.shape[0]
        k_idx, i_idx, w_idx = np.nonzero(interaction_mask)

        # Hankel functions for orders 0..M only: H_{-m} = (-1)^m H_m
        orders = np.arange(0, M+1)
        H_pos = BesselFunctions.H1e(orders[:, None], (k_0_vec[w_idx] * L_mat[k_idx, i_idx])[None, :])
        H_neg = H_pos[1:] * ((-1.0)**orders[1:])[:, None]
        H = np.concatenate((H_neg[::-1], H_pos), axis=0) # orders -M..M

        m_vals = np.arange(-M, M+1)
        h = np.zeros((len(k_0_vec), N, N, 2*M+1), dtype=np.complex128) # (omega, source i, receiver k, m)
        h[w_idx, i_idx, k_idx] = (H * np.exp(1j * m_vals[:, None] * alpha_mat[k_idx, i_idx][None, :])).T

        d = h @ D_global.transpose(3, 0, 1, 2) # (omega, i, k, 2M+1)
        return d.transpose(2, 1, 3, 0)
