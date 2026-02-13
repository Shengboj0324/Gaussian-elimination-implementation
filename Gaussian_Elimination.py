import copy
from typing import List, Optional, Tuple, Union


class GaussianSolver:
    """
    A strict and comprehensive implementation of Gaussian Elimination and
    Gauss-Jordan Elimination.

    Attributes:
        matrix (List[List[float]]): The working matrix (augmented or coefficient).
        rows (int): Number of rows.
        cols (int): Number of columns.
        epsilon (float): Threshold for floating point comparisons.
    """

    def __init__(self, matrix: List[List[float]], epsilon: float = 1e-10):
        """
        Initializes the solver with a deep copy of the input matrix to preserve original data.

        Args:
            matrix: A list of lists representing the matrix (e.g., Augmented Matrix [A|b]).
            epsilon: Small value to handle floating point errors (treats values < epsilon as 0).
        """
        if not matrix or not matrix[0]:
            raise ValueError("Matrix cannot be empty.")

        # Validation: Ensure strict rectangular shape
        cols_len = len(matrix[0])
        if any(len(row) != cols_len for row in matrix):
            raise ValueError("All rows in the matrix must have the same length.")

        self.matrix = copy.deepcopy(matrix)
        self.rows = len(matrix)
        self.cols = cols_len
        self.epsilon = epsilon

    def _is_zero(self, value: float) -> bool:
        """Helper to check if a value is effectively zero."""
        return abs(value) < self.epsilon

    # --- Elementary Row Operations ---

    def swap_rows(self, row1_idx: int, row2_idx: int) -> None:
        """
        Operation 1: Swap two rows.
        R_i <-> R_j
        """
        if row1_idx != row2_idx:
            self.matrix[row1_idx], self.matrix[row2_idx] = \
                self.matrix[row2_idx], self.matrix[row1_idx]
            # print(f"Swapped R{row1_idx} and R{row2_idx}")

    def multiply_row(self, row_idx: int, scalar: float) -> None:
        """
        Operation 2: Multiply a row by a non-zero scalar.
        R_i = k * R_i
        """
        if self._is_zero(scalar):
            raise ValueError("Scalar for row multiplication cannot be zero.")

        self.matrix[row_idx] = [x * scalar for x in self.matrix[row_idx]]
        # print(f"Multiplied R{row_idx} by {scalar:.4f}")

    def add_scaled_row(self, source_row_idx: int, target_row_idx: int, scalar: float) -> None:
        """
        Operation 3: Add a multiple of one row to another.
        R_target = R_target + (k * R_source)
        """
        if self._is_zero(scalar):
            return

        source_row = self.matrix[source_row_idx]
        target_row = self.matrix[target_row_idx]

        new_row = []
        for s_val, t_val in zip(source_row, target_row):
            new_row.append(t_val + (scalar * s_val))

        self.matrix[target_row_idx] = new_row
        # print(f"Added {scalar:.4f} * R{source_row_idx} to R{target_row_idx}")

    # --- Algorithms ---

    def gaussian_elimination(self) -> None:
        """
        Converts the matrix to Row Echelon Form (REF) using partial pivoting.
        Partial pivoting swaps rows to place the largest absolute value in the pivot
        position, ensuring numerical stability.
        """
        pivot_row = 0

        for col in range(self.cols):
            if pivot_row >= self.rows:
                break

            # 1. Partial Pivoting: Find row with max absolute value in current column
            max_row_idx = pivot_row
            current_max = abs(self.matrix[pivot_row][col])

            for k in range(pivot_row + 1, self.rows):
                val = abs(self.matrix[k][col])
                if val > current_max:
                    current_max = val
                    max_row_idx = k

            # If the column is all zeros from pivot down, skip to next column
            if self._is_zero(self.matrix[max_row_idx][col]):
                continue

            # Swap current pivot row with max row
            self.swap_rows(pivot_row, max_row_idx)

            # 2. Elimination: Make entries below pivot zero
            pivot_val = self.matrix[pivot_row][col]

            for k in range(pivot_row + 1, self.rows):
                factor = self.matrix[k][col] / pivot_val
                # R_k = R_k - factor * R_pivot
                self.add_scaled_row(pivot_row, k, -factor)
                self.matrix[k][col] = 0.0  # Force strict zero to avoid float artifacts

            pivot_row += 1

    def gauss_jordan_elimination(self) -> None:
        """
        Converts the matrix to Reduced Row Echelon Form (RREF).
        1. Perform Gaussian Elimination to get REF.
        2. Normalize pivots to 1.
        3. Eliminate entries above pivots.
        """
        # Step 1: Forward Elimination (REF)
        self.gaussian_elimination()

        # Step 2: Back Substitution (RREF)
        pivot_row = self.rows - 1

        # Iterate backwards from the last row
        for i in range(self.rows - 1, -1, -1):
            # Find the first non-zero entry (pivot) in this row
            pivot_col = -1
            for j in range(self.cols):
                if not self._is_zero(self.matrix[i][j]):
                    pivot_col = j
                    break

            if pivot_col == -1:
                continue  # Row of zeros

            # Normalize pivot row so pivot is 1
            pivot_val = self.matrix[i][pivot_col]
            self.multiply_row(i, 1.0 / pivot_val)
            self.matrix[i][pivot_col] = 1.0  # Force strict 1.0

            # Eliminate entries above this pivot
            for k in range(i):
                factor = self.matrix[k][pivot_col]
                self.add_scaled_row(i, k, -factor)
                self.matrix[k][pivot_col] = 0.0  # Force strict zero

    def get_solution(self) -> Union[List[float], str]:
        """
        Extracts the solution for a system Ax = b, assuming the matrix is an
        augmented matrix [A|b] in RREF.

        Returns:
            List[float]: The solution vector x.
            str: Error message if no solution or infinite solutions.
        """
        # Note: This assumes the last column is 'b' and 0 to N-1 are variables.
        # This is a simplified extraction for distinct solutions.

        n_vars = self.cols - 1
        solution = [0.0] * n_vars

        # Check for inconsistency (0 = non-zero)
        for i in range(self.rows):
            is_row_all_zeros = all(self._is_zero(self.matrix[i][j]) for j in range(n_vars))
            last_val = self.matrix[i][-1]

            if is_row_all_zeros and not self._is_zero(last_val):
                return "No Solution (Inconsistent System)"

        # Extract variables
        pivot_cols = []
        for i in range(self.rows):
            for j in range(n_vars):
                if not self._is_zero(self.matrix[i][j]):
                    pivot_cols.append(j)
                    solution[j] = self.matrix[i][-1]
                    break

        if len(pivot_cols) < n_vars:
            return "Infinite Solutions (Underdetermined System)"

        return solution

    def __str__(self):
        """String representation for visualization."""
        rows_str = []
        for row in self.matrix:
            rows_str.append(" | ".join(f"{val:8.4f}" for val in row))
        return "\n".join(rows_str)


# --- Usage Example ---

if __name__ == "__main__":
    # System of equations:
    # 2x + 1y - 1z = 8
    # -3x - 1y + 2z = -11
    # -2x + 1y + 2z = -3

    # Augmented Matrix format
    augmented_matrix = [
        [2.0, 1.0, -1.0, 8.0],
        [-3.0, -1.0, 2.0, -11.0],
        [-2.0, 1.0, 2.0, -3.0]
    ]

    solver = GaussianSolver(augmented_matrix)

    print("--- Initial Matrix ---")
    print(solver)

    print("\n--- After Gaussian Elimination (REF) ---")
    solver.gaussian_elimination()
    print(solver)

    print("\n--- After Gauss-Jordan Elimination (RREF) ---")
    # Note: We re-initialize or continue. Since GE modifies in place,
    # and Gauss-Jordan usually starts from scratch or continues from REF.
    # Our implementation handles REF -> RREF continuation.
    solver.gauss_jordan_elimination()
    print(solver)

    print("\n--- Solution ---")
    result = solver.get_solution()
    print(f"Result Vector: {result}")