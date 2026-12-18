import math
import numpy as np
from numba import cuda, float32

ROW_THREADS = 256

@cuda.jit
def compute_statistics(values, statistics, row_size, epsilon):
    row = cuda.blockIdx.x
    thread = cuda.threadIdx.x
    row_start = row * row_size

    sums = cuda.shared.array(ROW_THREADS, float32)
    squares = cuda.shared.array(ROW_THREADS, float32)

    total = float32(0.0)
    total_of_squares = float32(0.0)
    for column in range(thread, row_size, cuda.blockDim.x):
        value = values[row_start + column]
        total += value
        total_of_squares += value * value

    sums[thread] = total
    squares[thread] = total_of_squares
    cuda.syncthreads()

    stride = cuda.blockDim.x // 2
    while stride > 0:
        if thread < stride:
            sums[thread] += sums[thread + stride]
            squares[thread] += squares[thread + stride]
        cuda.syncthreads()
        stride //= 2

    if thread == 0:
        mean = sums[0] / float32(row_size)
        variance = squares[0] / float32(row_size) - mean * mean
        if variance < float32(0.0):
            variance = float32(0.0)
        statistics[row, 0] = mean
        statistics[row, 1] = float32(1.0) / math.sqrt(variance + epsilon)

@cuda.jit
def normalize_elements(values, gamma, beta, statistics, row_size):
    index = cuda.grid(1)
    if index < values.size:
        row = index // row_size
        column = index % row_size
        centered = values[index] - statistics[row, 0]
        values[index] = centered * statistics[row, 1] * gamma[column] + beta[column]

def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """
    Apply Layer Normalization to each row of the input matrix.

    Parameters
    ----------
    input : list or numpy.ndarray of float
        Flattened matrix in row-major order. Its length must be divisible by row_size.
    gamma, beta : list or numpy.ndarray of float
        Scale / shift parameters, length = row_size.
    row_size : int
        Number of features per row.
    eps : float, optional
        Small constant for numerical stability.

    Returns
    -------
    numpy.ndarray
        Flattened matrix of the same shape as input, containing the row-wise
        normalized results.
    """
    values = np.ascontiguousarray(np.asarray(input, dtype=np.float32)).reshape(-1)
    gamma_values = np.ascontiguousarray(np.asarray(gamma, dtype=np.float32)).reshape(-1)
    beta_values = np.ascontiguousarray(np.asarray(beta, dtype=np.float32)).reshape(-1)

    if row_size <= 0 or values.size % row_size:
        raise ValueError(f"input length must be divisible by row_size, got {values.size} / {row_size}")
    if gamma_values.size != row_size or beta_values.size != row_size:
        raise ValueError("gamma and beta must have length equal to row_size")
    if values.size == 0:
        return values.copy()

    row_count = values.size // row_size

    device_values = cuda.to_device(values)
    device_gamma = cuda.to_device(gamma_values)
    device_beta = cuda.to_device(beta_values)
    statistics = cuda.device_array((row_count, 2), dtype=np.float32)

    compute_statistics[row_count, ROW_THREADS](device_values, statistics, row_size, np.float32(eps))

    block_count = (values.size + ROW_THREADS - 1) // ROW_THREADS
    normalize_elements[block_count, ROW_THREADS](device_values, device_gamma, device_beta, statistics, row_size)

    result = device_values.copy_to_host()
    if isinstance(input, np.ndarray) and input.ndim > 1:
        result = result.reshape(input.shape)
    return result
