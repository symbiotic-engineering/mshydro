import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import csr_matrix
import scipy.sparse.linalg as ssl
from scipy.linalg import qr, solve_triangular
from scipy.linalg import svd
from .defaultvalues import (_default_environment_settings,
                            _default_isolated_body_solver_settings,
                            _default_interaction_solver_settings,
                            _default_matrix_settings)



class MatrixOperations:

    def __init__(self, *,
                 last_linear_solve_input=None, # tuple of relavent inputs for a particular method
                 last_linear_solve_output=None, # tuple, vector, or matrix of outputs relavant for a particular method (different methods cache different quantities)
                 last_matrix_product_input=None,
                 last_matrix_product_output=None):
        self.last_linear_solve_input=last_linear_solve_input
        self.last_linear_solve_output=last_linear_solve_output
        self.last_matrix_product_input=last_matrix_product_input
        self.last_matrix_product_output=last_matrix_product_output
    
    # Solve Ax=b for x. If necessary quantities were cached from the last solve, reuse these. 
    def linear_solve(self, A, b,
                     method=_default_matrix_settings["linear_solve_method"],
                     atol=_default_matrix_settings["GMRES_atol"],
                     use_last_output=_default_matrix_settings["linear_solve_use_last_output"],
                     save_input_and_output=_default_matrix_settings["linear_solve_save_input_and_output"]):
        if method=="LU": # only for square A matrices
            if self.last_linear_solve_input==(A, method) and use_last_output:
                LU_factored_A = self.last_linear_solve_output
            else:
                lu, piv = lu_factor(A)
                LU_factored_A = (lu, piv)
                if save_input_and_output:
                    self.last_linear_solve_input=(A, method)                
                    self.last_linear_solve_output=LU_factored_A
            return lu_solve(LU_factored_A, b)
        elif method=="pseudo_inverse":
            if self.last_linear_solve_input==(A, method) and use_last_output:
                A_pinv = self.last_linear_solve_output
            else:
                A_pinv = np.linalg.pinv(A)
                if save_input_and_output:
                    self.last_linear_solve_input=(A, method)
                    self.last_linear_solve_output=A_pinv
            return A_pinv @ b
        elif method=="GMRES":
            if self.last_linear_solve_input==(A, method, atol) and use_last_output:
                x = self.last_linear_solve_output
            else:
                x, info = ssl.gmres(A, b, atol=atol)
                if save_input_and_output:
                    self.last_linear_solve_input=(A, method, atol)
                    self.last_linear_solve_output=x
            return x
        elif method=="QR":
            if self.last_linear_solve_input==(A, method) and use_last_output:
                Q, R = self.last_linear_solve_output
            else:
                Q, R = qr(A, mode='economic')
                if save_input_and_output:
                    self.last_linear_solve_input=(A, method)
                    self.last_linear_solve_output=(Q, R)
            return solve_triangular(R, Q.T @ b)
        elif method=="SVD":
            if self.last_linear_solve_input==(A, method) and use_last_output:
                U, s, Vh = self.last_linear_solve_output
            else:
                U, s, Vh = svd(A, full_matrices=False)
                if save_input_and_output:
                    self.last_linear_solve_input = (A, method)
                    self.last_linear_solve_output = (U, s, Vh)
            tol = 1e-15 * np.max(s)  # Scale tolerance to your matrix values
            s_inv = np.where(s > tol, 1.0 / s, 0.0)
            return Vh.T @ (s_inv[:,None] * (U.T @ b))
           


        

    # Compute A @ B = C. If necessary quantities were cached from the last solve, reuse these. 
    def matrix_product(self, A, B,
                       method=_default_matrix_settings["matrix_product_method"],
                       atol=_default_matrix_settings["absolute_tolerance_for_zeroing"],
                       rtol=_default_matrix_settings["relative_tolerance_for_zeroing"],
                       use_last_output=_default_matrix_settings["matrix_product_use_last_output"],
                       save_input_and_output=_default_matrix_settings["matrix_product_save_input_and_output"]):
        if method=="dense":
            if self.last_matrix_product_input==(A, B, method) and use_last_output:
                C = self.last_matrix_product_output
            else:
                C = A @ B
                if save_input_and_output:
                    self.last_matrix_product_input=(A, B, method)
                    self.last_matrix_product_output = C
        elif method=="sparse":
            if self.last_matrix_product_input==(A, B, method, atol, rtol) and use_last_output:
                C = self.last_matrix_product_output
            else:
                A_sparse = self.zero_out(A, atol=atol, rtol=rtol)
                B_sparse = self.zero_out(B, atol=atol, rtol=rtol)
                A_csr = csr_matrix(A_sparse)
                B_csr = csr_matrix(B_sparse)
                C_csr = A_csr @ B_csr
                C = C_csr.toarray()
                if save_input_and_output:
                    self.last_matrix_product_input=(A, B, method, atol, rtol)
                    self.last_matrix_product_output = C
        return C
    
    # specific matrix product for sparcity pattern of D and T. uses matrix_product for each block
    def D_times_T_matrix_product(self, D, T,
                       method=_default_matrix_settings["matrix_product_method"],
                       atol=_default_matrix_settings["absolute_tolerance_for_zeroing"],
                       rtol=_default_matrix_settings["relative_tolerance_for_zeroing"],
                       block_size=_default_matrix_settings["D_times_T_block_size"],
                       use_last_output=_default_matrix_settings["matrix_product_use_last_output"],
                       save_input_and_output=_default_matrix_settings["matrix_product_save_input_and_output"]):
        
        if self.last_matrix_product_input==(D, T, method, block_size) and use_last_output:
            D_times_T = self.last_matrix_product_output
        else:
            if block_size is None: # ignore inherent block matrix sparsity pattern of D and T
                D_times_T = self.matrix_product(A=D,
                                                B=T,
                                                method=method,
                                                atol=atol,
                                                rtol=rtol,
                                                use_last_output=False,
                                                save_input_and_output=False)
            else: # exploit inherent block matrix sparsity pattern of D and T
                num_rows = np.shape(D)[0]
                N = int(num_rows/block_size) # this must be an integer
                D_times_T = np.zeros((N*block_size,N*block_size), dtype=np.complex128)
                for i in range(N):
                    for j in range(N):
                        if i != j:  # avoid multiplying unecessarily by zero matrices
                            A = D[i*block_size:(i+1)*block_size,i*block_size:(i+1)*block_size]
                            B = T[i*block_size:(i+1)*block_size,j*block_size:(j+1)*block_size]
                            D_times_T[i*block_size:(i+1)*block_size, j*block_size:(j+1)*block_size] = self.matrix_product(A, B,
                                                                                                                    method=method,
                                                                                                                    atol=atol,
                                                                                                                    rtol=rtol,
                                                                                                                    use_last_output=False,
                                                                                                                    save_input_and_output=False) # do not cache since do not expect the same inputs

            if save_input_and_output:
                self.last_matrix_product_input=(D, T, method, block_size)
                self.last_matrix_product_output = D_times_T
        return D_times_T

    # def D_times_vector_matrix_product(self, D, a_A,
    #                                   method=_default_matrix_settings["matrix_product_method"],
    #                                   atol=_default_matrix_settings["absolute_tolerance_for_zeroing"],
    #                                   rtol=_default_matrix_settings["relative_tolerance_for_zeroing"],
    #                                   block_size=_default_matrix_settings["D_times_T_block_size"]):
    #     # ensure it is a vector
    #     if a_A.ndim==1: # vector
    #         a_A_vec = a_A
    #     elif a_A.ndim==2: # matrix
    #         a_A_vec = a_A.flatten()
            
    #     if block_size is None:
    #         a_D = self.matrix_product(A=D,
    #                                 B=a_A_vec[:,None],
    #                                 method=method,
    #                                 atol=atol,
    #                                 rtol=rtol,
    #                                 use_last_output=False,
    #                                 save_input_and_output=False).flatten()
    #     else:
    #         num_rows = np.shape(D)[0]
    #         N = int(num_rows/block_size) # this must be an integer
    #         a_D = np.zeros((N*block_size), dtype=np.complex128)
    #         for i in range(N):
    #             D_block = D[i*block_size:(i+1)*block_size,i*block_size:(i+1)*block_size]
    #             a_A_block = a_A_vec[i*block_size:(i+1)*block_size]
    #             a_D[i*block_size:(i+1)*block_size] = self.matrix_product(A=D_block,
    #                                                 B=a_A_block[:,None],
    #                                                 method=method,
    #                                                 atol=atol,
    #                                                 rtol=rtol,
    #                                                 use_last_output=False,
    #                                                 save_input_and_output=False).flatten()

    #     return a_D

    def zero_out(self,
                 A,
                 atol=_default_matrix_settings["absolute_tolerance_for_zeroing"],
                 rtol=_default_matrix_settings["relative_tolerance_for_zeroing"]):
        max_A = np.max(np.abs(A))
        if atol is not None:
            atol_bool_array = np.abs(A)<(atol*max_A)
        if rtol is not None:
            rtol_bool_array = np.abs(A)<rtol
        bool_array = atol_bool_array | rtol_bool_array # if either are true, the result is true
        A[bool_array]=0
        return A