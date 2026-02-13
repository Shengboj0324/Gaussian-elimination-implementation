import math
import copy
import random
from typing import List, Tuple, Union

# Type Alias for clarity
Matrix = List[List[float]]
Vector = List[float]


class EigenSolver:
    """
    A professional-grade solver for Eigenvalues and Eigenvectors using the
    QR Algorithm and Inverse Iteration.

    Attributes:
        matrix (Matrix): The input square matrix.
        rows (int): Dimension N.
        cols (int): Dimension N.
        tolerance (float): Convergence threshold.
        max_iterations (int): Safety limit for iterative solvers.
    """

    def __init__(self, matrix: Matrix, tolerance: float = 1e-10, max_iterations: int = 1000):
        """
        Initializes the solver.

        Args:
            matrix: A square list of lists (NxN).
            tolerance: Threshold for considering a value 'converged' or 'zero'.
            max_iterations: Maximum loops for the QR algorithm.
        """
        if not matrix or len(matrix) != len(matrix[0]):
            raise ValueError("Input must be a non-empty Square Matrix.")

        self.matrix = copy.deepcopy(matrix)
        self.rows = len(matrix)
        self.cols = len(matrix[0])
        self.tolerance = tolerance
        self.max_iterations = max_iterations

    # --- Matrix Utility Operations ---

    def _identity(self, n: int) -> Matrix:
        """Generates an NxN identity matrix."""
        return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    def _matmul(self, A: Matrix, B: Matrix) -> Matrix:
        """Performs matrix multiplication A * B."""
        n = len(A)
        C = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for k in range(n):
                if abs(A[i][k]) > self.tolerance:  # Optimization for sparse regions
                    for j in range(n):
                        C[i][j] += A[i][k] * B[k][j]
        return C

    def _transpose(self, A: Matrix) -> Matrix:
        """Returns the transpose of A."""
        return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]

    def _vector_norm(self, v: Vector) -> float:
        """Euclidean norm (L2) of a vector."""
        return math.sqrt(sum(x * x for x in v))

    def _normalize_vector(self, v: Vector) -> Vector:
        """Returns a unit vector."""
        norm = self._vector_norm(v)
        if norm < self.tolerance:
            return v
        return [x / norm for x in v]

    # --- QR Decomposition (Modified Gram-Schmidt) ---

    def qr_decomposition(self, A: Matrix) -> Tuple[Matrix, Matrix]:
        """
        Decomposes matrix A into Q (Orthogonal) and R (Upper Triangular)
        using the Modified Gram-Schmidt process for numerical stability.

        Returns:
            (Q, R) tuple.
        """
        n = len(A)
        # Initialize Q as columns of A (to be orthogonalized)
        Q = [[A[row][col] for row in range(n)] for col in range(n)]  # Transposed for easier column access
        R = [[0.0] * n for _ in range(n)]

        for i in range(n):
            # R[i, i] = ||v_i||
            R[i][i] = self._vector_norm(Q[i])

            # Q[:, i] = v_i / R[i, i]
            if R[i][i] > self.tolerance:
                Q[i] = [x / R[i][i] for x in Q[i]]
            else:
                Q[i] = [0.0] * n  # Handle rank-deficient case safely

            for j in range(i + 1, n):
                # R[i, j] = q_i^T * v_j
                R[i][j] = sum(Q[i][k] * Q[j][k] for k in range(n))

                # v_j = v_j - R[i, j] * q_i
                for k in range(n):
                    Q[j][k] -= R[i][j] * Q[i][k]

        # Transpose Q back to standard form
        Q_standard = [[Q[col][row] for col in range(n)] for row in range(n)]
        return Q_standard, R

    # --- Eigenvalue Algorithm (QR Algorithm) ---

    def get_eigenvalues(self) -> List[float]:
        """
        Computes eigenvalues using the Iterative QR Algorithm.
        A_k+1 = R_k * Q_k

        Note: This implementation is optimized for Real eigenvalues.
        Complex conjugate pairs in non-symmetric matrices may appear as
        2x2 blocks on the diagonal (Schur form).
        """
        A_k = copy.deepcopy(self.matrix)

        for _ in range(self.max_iterations):
            Q, R = self.qr_decomposition(A_k)
            A_next = self._matmul(R, Q)

            # Check for convergence (off-diagonal elements close to zero)
            off_diagonal_sum = 0.0
            for i in range(self.rows):
                for j in range(i):  # Lower triangle
                    off_diagonal_sum += A_next[i][j] ** 2

            A_k = A_next
            if math.sqrt(off_diagonal_sum) < self.tolerance:
                break

        # Extract diagonal elements
        return [A_k[i][i] for i in range(self.rows)]

    # --- Eigenvector Algorithm (Inverse Iteration) ---

    def solve_linear_system(self, A: Matrix, b: Vector) -> Vector:
        """
        Solves Ax = b using Gaussian Elimination with partial pivoting.
        Used internally by Inverse Iteration.
        """
        n = len(A)
        # Augment A with b
        M = [row[:] + [b[i]] for i, row in enumerate(A)]

        # Forward Elimination
        for i in range(n):
            # Pivot
            pivot = i
            for j in range(i + 1, n):
                if abs(M[j][i]) > abs(M[pivot][i]):
                    pivot = j
            M[i], M[pivot] = M[pivot], M[i]

            if abs(M[i][i]) < self.tolerance:
                continue  # Skip near-singular columns

            for j in range(i + 1, n):
                factor = M[j][i] / M[i][i]
                for k in range(i, n + 1):
                    M[j][k] -= factor * M[i][k]

        # Back Substitution
        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            if abs(M[i][i]) < self.tolerance:
                x[i] = 0.0
                continue
            sum_ax = sum(M[i][j] * x[j] for j in range(i + 1, n))
            x[i] = (M[i][n] - sum_ax) / M[i][i]
        return x

    def get_eigenvectors(self, eigenvalues: List[float]) -> List[Vector]:
        """
        Computes the eigenvector for each provided eigenvalue using Inverse Iteration.
        Solves (A - lambda*I)v_new = v_old

        Args:
            eigenvalues: A list of already computed eigenvalues.

        Returns:
            List of normalized eigenvectors corresponding to input eigenvalues.
        """
        eigenvectors = []
        n = self.rows
        I = self._identity(n)

        for lambda_val in eigenvalues:
            # Start with a random vector (avoids orthogonality to the true eigenvector)
            v = [random.random() for _ in range(n)]
            v = self._normalize_vector(v)

            # Matrix (A - lambda*I)
            # We add a tiny perturbation to lambda to avoid singular matrix if lambda is exact
            # This makes the matrix invertible for the solver.
            perturbed_lambda = lambda_val + self.tolerance

            shifted_A = [[self.matrix[r][c] - (perturbed_lambda if r == c else 0)
                          for c in range(n)] for r in range(n)]

            # Iterate to converge on eigenvector
            # Usually converges very fast (5-10 iterations)
            for _ in range(10):
                try:
                    # Solve (A - lambda*I)y = v
                    y = self.solve_linear_system(shifted_A, v)
                    v_new = self._normalize_vector(y)

                    # Check convergence (v_new parallel to v)
                    dot = sum(v_new[k] * v[k] for k in range(n))
                    if abs(abs(dot) - 1.0) < self.tolerance:
                        v = v_new
                        break
                    v = v_new
                except ZeroDivisionError:
                    break

            eigenvectors.append(v)

        return eigenvectors


# --- Usage Example ---

if __name__ == "__main__":
    # Example Matrix (Symmetric for real eigenvalues)
    # [ 4  1 ]
    # [ 1  3 ]
    test_matrix = [
        [4.0, 1.0],
        [1.0, 3.0]
    ]

    solver = EigenSolver(test_matrix)

    print("--- Input Matrix ---")
    for row in test_matrix:
        print(row)

    print("\n--- Computing Eigenvalues (QR Algorithm) ---")
    eigenvalues = solver.get_eigenvalues()
    print(f"Eigenvalues: {[round(e, 4) for e in eigenvalues]}")

    print("\n--- Computing Eigenvectors (Inverse Iteration) ---")
    eigenvectors = solver.get_eigenvectors(eigenvalues)

    for i, vec in enumerate(eigenvectors):
        formatted_vec = [round(x, 4) for x in vec]
        print(f"Eigenvector for lambda={round(eigenvalues[i], 4)}: {formatted_vec}")

    # Verification: A*v = lambda*v
    # Check first pair
    if eigenvalues:
        val = eigenvalues[0]
        vec = eigenvectors[0]
        # A * v
        Av = solver._matmul(test_matrix, [[x] for x in vec])
        Av_flat = [row[0] for row in Av]
        # lambda * v
        Lv = [val * x for x in vec]

        print("\n--- Verification (A*v vs lambda*v) ---")
        print(f"A*v:      {[round(x, 4) for x in Av_flat]}")
        print(f"lambda*v: {[round(x, 4) for x in Lv]}")