import numpy as np
import numba as nb
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import csr_matrix
import scipy.sparse.linalg as ssl
from scipy.linalg import qr, solve_triangular
from scipy.linalg import svd
from .defaultvalues import (_default_environment_settings,
                            _default_isolated_body_solver_settings,
                            _default_interaction_solver_settings,
                            _default_matrix_settings)
import scipy.sparse as sp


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
                     GMRES_settings=_default_matrix_settings["GMRES_settings"],
                     use_last_output=_default_matrix_settings["linear_solve_use_last_output"],
                     save_input_and_output=_default_matrix_settings["linear_solve_save_input_and_output"]):
        if method=="LU": # only for square A matrices
            if is_same_input(self.last_linear_solve_input, (A, method)) and use_last_output:
                LU_factored_A = self.last_linear_solve_output
            else:
                lu, piv = lu_factor(A)
                LU_factored_A = (lu, piv)
                if save_input_and_output:
                    self.last_linear_solve_input=(A, method)                
                    self.last_linear_solve_output=LU_factored_A
            return lu_solve(LU_factored_A, b)
        elif method=="pseudo_inverse":
            if is_same_input(self.last_linear_solve_input, (A, method)) and use_last_output:
                A_pinv = self.last_linear_solve_output
            else:
                A_pinv = np.linalg.pinv(A)
                if save_input_and_output:
                    self.last_linear_solve_input=(A, method)
                    self.last_linear_solve_output=A_pinv
            return A_pinv @ b
        elif method=="GMRES":
            if is_same_input(self.last_linear_solve_input, (A, method, GMRES_settings)) and use_last_output:
                A, M = self.last_linear_solve_output
                x, info = ssl.gmres(
                                    A, 
                                    b, 
                                    M=M, 
                                    restart=GMRES_settings["restart"], 
                                    rtol=GMRES_settings["rtol"], 
                                    atol=GMRES_settings["atol"], 
                                    maxiter=GMRES_settings["maxiter"]
                                )
            else:
                if GMRES_settings["precondition"]:
                    A=sp.csc_matrix(A)
                    # analyze_matrix(A)
                    ilu = ssl.spilu(
                                    A, 
                                    drop_tol=GMRES_settings["drop_tol"], 
                                    fill_factor=GMRES_settings["fill_factor"], 
                                    permc_spec='COLAMD', 
                                    diag_pivot_thresh=GMRES_settings["diag_pivot_thresh"]
                                )
                    M = ssl.LinearOperator(A.shape, ilu.solve)
                else:
                    M = None
                x, info = ssl.gmres(
                                    A, 
                                    b, 
                                    M=M, 
                                    restart=GMRES_settings["restart"], 
                                    rtol=GMRES_settings["rtol"], 
                                    atol=GMRES_settings["atol"], 
                                    maxiter=GMRES_settings["maxiter"]
                                )
                if info > 0:
                    raise RuntimeError(f"GMRES failed to converge after {info} iterations.")
                elif info < 0:
                    raise ValueError(f"GMRES failed due to illegal input or parameter (info={info}).")
                if save_input_and_output:
                    self.last_linear_solve_input=(A, method, GMRES_settings)
                    self.last_linear_solve_output=(A, M)
            return x
        elif method=="QR":
            if is_same_input(self.last_linear_solve_input, (A, method)) and use_last_output:
                Q, R = self.last_linear_solve_output
            else:
                Q, R = qr(A, mode='economic')
                if save_input_and_output:
                    self.last_linear_solve_input=(A, method)
                    self.last_linear_solve_output=(Q, R)
            return solve_triangular(R, Q.T @ b)
        elif method=="SVD":
            if is_same_input(self.last_linear_solve_input, (A, method)) and use_last_output:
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
                       A_mask=None,
                       B_mask=None,
                       method=_default_matrix_settings["matrix_product_method"],
                       atol=_default_matrix_settings["absolute_tolerance_for_zeroing"],
                       rtol=_default_matrix_settings["relative_tolerance_for_zeroing"],
                       use_last_output=_default_matrix_settings["matrix_product_use_last_output"],
                       save_input_and_output=_default_matrix_settings["matrix_product_save_input_and_output"]):
        if method=="dense":
            if is_same_input(self.last_matrix_product_input, (A, B, method)) and use_last_output:
                C = self.last_matrix_product_output
            else:
                C = A @ B
                if save_input_and_output:
                    self.last_matrix_product_input=(A, B, method)
                    self.last_matrix_product_output = C

        elif method=="arbitrary sparse":
            if is_same_input(self.last_matrix_product_input, (A, B, method, atol, rtol)) and use_last_output:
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

        elif method=="structured sparse":
            if is_same_input(self.last_matrix_product_input, (A, B, method)) and use_last_output:
                C = self.last_matrix_product_output
            else:
                pairs = precompute_sparsity_pairs(A_mask, B_mask)
                n_rows = len(A[:,0])
                n_cols = len(B[0,:])
                C_dummy = np.zeros((n_rows,n_cols), dtype=np.complex128)
                C = custom_sparse_matmul(A, B, pairs, C_dummy)
                if save_input_and_output:
                    self.last_matrix_product_input=(A, B, method)
                    self.last_matrix_product_output = C
        
        return C
    
    
    # specific matrix product for sparsity pattern of D and T. uses matrix_product for each block
    # (Note, number of FLOPs is the same with and without cut-off applied. Instead, should use method="structured sparse")
    def D_times_T_matrix_product(self, D, T,
                       method=_default_matrix_settings["matrix_product_method"],
                       atol=_default_matrix_settings["absolute_tolerance_for_zeroing"],
                       rtol=_default_matrix_settings["relative_tolerance_for_zeroing"],
                       block_size=_default_matrix_settings["D_times_T_block_size"],
                       use_last_output=_default_matrix_settings["matrix_product_use_last_output"],
                       save_input_and_output=_default_matrix_settings["matrix_product_save_input_and_output"]):
        
        if is_same_input(self.last_matrix_product_input, (D, T, method, block_size)) and use_last_output:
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


# def precompute_sparsity_pairs(A_mask, B_mask):
#     active_pairs = A_mask[:, None, :] & B_mask.T[None, :, :]
#     rows, cols, inner = np.where(active_pairs)
    
#     pairs = np.column_stack((rows, cols, inner)).astype(np.int32)
#     return pairs

def precompute_sparsity_pairs(A_mask, B_mask):
    """
    Finds active (row, col, inner) multiplication pairs without 
    allocating an O(N^3) dense 3D tensor.
    """
    # 1. Convert 2D boolean masks to SciPy sparse structures
    A_sp = sp.csr_matrix(A_mask)
    B_sp = sp.csc_matrix(B_mask)

    # 2. Extract COO coordinates from A
    A_coo = A_sp.tocoo()

    rows_list, cols_list, inner_list = [], [], []

    # Iterate ONLY over active non-zero elements of A (O(nnz_A))
    for r, k in zip(A_coo.row, A_coo.col):
        # Retrieve column indices 'c' in B where B[k, c] is True
        c_indices = B_sp.getrow(k).indices
        if len(c_indices) > 0:
            n_matches = len(c_indices)
            rows_list.append(np.full(n_matches, r, dtype=np.int32))
            inner_list.append(np.full(n_matches, k, dtype=np.int32))
            cols_list.append(c_indices.astype(np.int32))

    if not rows_list:
        return np.empty((0, 3), dtype=np.int32)

    # 3. Combine into a single int32 array (no intermediate int64 allocations)
    pairs = np.column_stack((
        np.concatenate(rows_list),
        np.concatenate(cols_list),
        np.concatenate(inner_list)
    )).astype(np.int32)

    return pairs


@nb.njit(fastmath=True)
def custom_sparse_matmul(A, B, pairs, C_out):
    C_out.fill(0.0 + 0.0j)
    for idx in range(len(pairs)):
        i = pairs[idx, 0]
        j = pairs[idx, 1]
        k = pairs[idx, 2]
        C_out[i, j] += A[i, k] * B[k, j]
    return C_out

def is_same_input(cached, current):

    # Handle None / Uninitialized state
    if cached is None or current is None:
        return False
    
    # Length check
    if len(cached) != len(current):
        return False

    for item1, item2 in zip(cached, current):
        # Handle NumPy Arrays
        if isinstance(item1, np.ndarray) or isinstance(item2, np.ndarray):
            if not (isinstance(item1, np.ndarray) and isinstance(item2, np.ndarray)):
                return False
            if not np.array_equal(item1, item2):
                return False

        # Handle Floats (using np.isclose to safely tolerate machine precision noise)
        elif isinstance(item1, float) and isinstance(item2, float):
            if not np.isclose(item1, item2):
                return False

        # Standard Python types (str, int, bool, None, etc.)
        else:
            if item1 != item2:
                return False

    return True


def analyze_matrix(A_csc):

    N = A_csc.shape[0]
    nnz = A_csc.nnz
    density = (nnz / (N * N)) * 100

    print("=== 1. STRUCTURAL DIAGNOSTICS ===")
    print(f"Shape:               {N} x {N}")
    print(f"Non-zeros (nnz):     {nnz:,}")
    print(f"Sparsity Density:    {density:.4f}%")
    print(
        f"Avg nnz per row:     {nnz / N:.2f}"
    )  # Helps choose drop_tol & fill_factor

    print("\n=== 2. NUMERICAL & DIAGONAL DIAGNOSTICS ===")
    diag_vals = A_csc.diagonal()
    abs_diag = np.abs(diag_vals)

    # Check for near-zero or small diagonal entries (causes ILU instability / NaN overflow)
    min_diag = abs_diag.min()
    max_diag = abs_diag.max()
    zero_diags = np.sum(abs_diag < 1e-12)

    print(f"Min |diag|:          {min_diag:.2e}")
    print(f"Max |diag|:          {max_diag:.2e}")
    print(f"Near-zero diags:     {zero_diags}")

    # Check Diagonal Dominance
    # Row sum of non-diagonal absolute values
    abs_A = abs(A_csc)
    row_sums = np.array(abs_A.sum(axis=1)).flatten() - abs_diag
    diag_dominant_rows = np.sum(abs_diag > row_sums)
    print(
        f"Diag dominant rows:  {diag_dominant_rows}/{N} ({100 * diag_dominant_rows / N:.1f}%)"
    )

    print("\n=== 3. MATRIX SYMMETRY & CONDITION ESTIMATES ===")
    # Symmetry check (A == A.T or A == A.H)
    diff_T = (A_csc != A_csc.T).nnz
    diff_H = (A_csc != A_csc.conj().T).nnz
    print(f"Symmetric (A == A.T): {diff_T == 0}")
    print(f"Hermitian (A == A.H): {diff_H == 0}")

    # Estimate matrix norm and fast 1-norm condition number estimate
    norm_A = ssl.onenormest(A_csc)
    print(f"Estimated ||A||_1:   {norm_A:.2e}")

    # Estimate condition number using a few largest/smallest singular values
    try:
        # Get largest singular value
        s_max = ssl.svds(A_csc, k=1, which="LM", return_singular_vectors=False)[
            0
        ]
        # Get smallest singular value
        s_min = ssl.svds(A_csc, k=1, which="SM", return_singular_vectors=False)[
            0
        ]
        cond_est = s_max / s_min
        print(f"Est. Condition Num:  {cond_est:.2e}")
    except Exception as e:
        print("Condition number estimation skipped (matrix too ill-conditioned or singular).")


