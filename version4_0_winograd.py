import numpy as np
from numba import njit, prange
import cProfile
import pstats


# --- auxiliary function: Pad Image for Winograd ---
@njit
def pad_image_winograd(image, block_size=4):
    """
    Pad image to make height and width divisible by block_size (4 for F(2x2, 3x3)).
    We assume stride=1 and padding=0 is handled externally if needed for standard conv.
    Here we pad to ensure tiling works correctly.
    """
    i_h, i_w, i_c = image.shape

    # Winograd F(2x2, 3x3) uses 4x4 input tiles.
    # The image must be padded such that (H - 2) and (W - 2) are divisible by 2.
    # A simpler requirement is padding H and W to be divisible by the tile step,
    # which is often handled by a surrounding buffer. For simplicity, we pad to make
    # the output map size divisible by 2.

    target_h = ((i_h + block_size - 1) // 2) * 2 + 2
    target_w = ((i_w + block_size - 1) // 2) * 2 + 2

    # The actual padding required
    pad_h = target_h - i_h
    pad_w = target_w - i_w

    # Simplification: pad only at the bottom/right for now (zero padding)
    new_h = i_h + pad_h
    new_w = i_w + pad_w

    if new_h == i_h and new_w == i_w:
        return image

    padded_image = np.zeros((new_h, new_w, i_c), dtype=np.float32)
    padded_image[:i_h, :i_w, :] = image
    return padded_image


# --- core Winograd Matrices ---
def get_winograd_matrices():
    """
    Define the constant transformation matrices for F(2x2, 3x3)
    """
    # G (Kernel Transform) is 4x3
    G = np.array([
        [1.0, 0.0, 0.0],
        [-2.0 / 3.0, -2.0 / 3.0, -2.0 / 3.0],
        [-2.0 / 3.0, 2.0 / 3.0, -2.0 / 3.0],
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    ], dtype=np.float32)

    # BT (Input Transform) is 4x4
    BT = np.array([
        [1.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 1.0, 0.0],
        [0.0, -1.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 1.0]
    ], dtype=np.float32)

    # AT (Output Transform) is 2x4
    AT = np.array([
        [1.0, 1.0, 1.0, 0.0],
        [0.0, 1.0, -1.0, -1.0]
    ], dtype=np.float32)

    return G, BT, AT


# --- step 1: pre-transform kernels ---
@njit
def transform_kernel_U(kernels, G):
    """
    Pre-calculate U = G * W * G.T for all kernels W.
    Input: kernels (F, 3, 3, C_in)
    Output: U_transformed (F, 4, 4, C_in)
    """
    num_filters, k_h, k_w, i_c = kernels.shape
    assert k_h == 3 and k_w == 3

    GT = G.T
    U_transformed = np.zeros((num_filters, 4, 4, i_c), dtype=np.float32)

    for f in prange(num_filters):
        for c in range(i_c):
            W = np.ascontiguousarray(kernels[f, :, :, c])
            U_temp = G @ W
            U_transformed[f, :, :, c] = U_temp @ GT

    return U_transformed


# --- step 2: Winograd Convolution ---
@njit(parallel=True)
def conv2d_winograd_F2x2_K3x3(image, U_transformed, G, BT, AT, bias=None, activation=None):
    """
    Perform 2D convolution using Winograd F(2x2, 3x3).
    G, BT, AT are passed in (NumPy arrays compiled into Numba types).
    """
    # 1. Get dimensions
    num_filters, _, _, i_c = U_transformed.shape
    i_h, i_w, _ = image.shape

    # Output map size (O_h, O_w)
    o_h = (i_h - 2) // 2
    o_w = (i_w - 2) // 2

    final_output = np.zeros((o_h, o_w, num_filters), dtype=np.float32)

    # Use passed matrices; compute transposes
    B = BT.T  # 4x4
    A = AT.T  # 4x2

    # Number of tiles
    num_tiles_h = o_h // 2
    num_tiles_w = o_w // 2

    # pre-allocate temporary arrays to avoid repeated allocations
    V_temp = np.zeros((4, 4), dtype=np.float32)
    V = np.zeros((4, 4), dtype=np.float32)
    Z = np.zeros((4, 4), dtype=np.float32)
    Y_temp = np.zeros((2, 4), dtype=np.float32)
    Y = np.zeros((2, 2), dtype=np.float32)
    X = np.zeros((4, 4), dtype=np.float32)

    for tile_idx in prange(num_tiles_h * num_tiles_w):
        tile_i = tile_idx // num_tiles_w
        tile_j = tile_idx % num_tiles_w
        Tile_Y_accumulated = np.zeros((num_filters, 2, 2), dtype=np.float32)
        start_i = tile_i * 2
        start_j = tile_j * 2

        for c in range(i_c):
            # 1. Extract 4x4 input tile X
            for r in range(4):
                for col in range(4):
                    X[r, col] = image[start_i + r, start_j + col, c]

            # 1. V_temp = BT @ X
            matmul_4x4_4x4(BT, X, V_temp)

            # 2. V = V_temp @ B
            matmul_4x4_4x4(V_temp, B, V)

            # 3. Z = U * V
            U = U_transformed[:, :, :, c]  # U_transformed size: (F, 4, 4, C_in)

            # calculate Z for all filters
            for f in range(num_filters):

                # Z = U * V
                U_f = U[f]  # size of (4, 4)
                # direct element-wise multiplication
                for r in range(4):
                    for col in range(4):
                        Z[r, col] = U_f[r, col] * V[r, col]

                # 4. Y_temp = AT @ Z
                matmul_2x4_4x4(AT, Z, Y_temp)

                # 5. Y = Y_temp @ A
                matmul_2x4_4x2(Y_temp, A, Y)

                # accumulate over input channels
                Tile_Y_accumulated[f, :, :] += Y


        # write back
        for f in range(num_filters):
            final_output[start_i:start_i + 2, start_j:start_j + 2, f] = Tile_Y_accumulated[f, :, :]

            if bias is not None:
                final_output[start_i:start_i + 2, start_j:start_j + 2, f] += bias[f]

            if activation == "relu":
                for r in range(2):
                    for col in range(2):
                        final_output[start_i + r, start_j + col, f] = max(
                            0.0, final_output[start_i + r, start_j + col, f])
    return final_output


@njit(fastmath=True)
def matmul_2x4_4x2(M1, M2, result):
    """
    2x4 * 4x2 matrix multiplication expansion
    M1: 2x4
    M2: 4x2
    result: 2x2
    """
    for i in range(2):
        for j in range(2):
            # C[i, j] = sum(M1[i, k] * M2[k, j]) for k=0 to 3
            res = 0.0
            for k in range(4):
                res += M1[i, k] * M2[k, j]
            result[i, j] = res


@njit(fastmath=True)
def matmul_2x4_4x4(M1, M2, result):
    """
    2x4 * 4x4 matrix multiplication expansion
    M1: 2x4
    M2: 4x4
    result: 2x4
    """
    for i in range(2):
        for j in range(4):
            # C[i, j] = sum(M1[i, k] * M2[k, j]) for k=0 to 3
            res = 0.0
            for k in range(4):
                res += M1[i, k] * M2[k, j]
            result[i, j] = res


@njit(fastmath=True)
def matmul_4x4_4x4(M1, M2, result):
    """
    4x4 * 4x4 matrix multiplication expansion
    M1: 4x4
    M2: 4x4
    result: 4x4
    """
    for i in range(4):
        for j in range(4):
            # C[i, j] = sum(M1[i, k] * M2[k, j]) for k=0 to 3
            res = 0.0
            for k in range(4):
                res += M1[i, k] * M2[k, j]
            result[i, j] = res

# --- Example Usage (Non-Numba code for testing) ---
def main():
    # Setup dummy data (Simulating a single layer)
    H, W, C_in = 10000, 10000, 3
    F = 16
    K = 3

    image = np.random.rand(H, W, C_in).astype(np.float32)
    kernels = np.random.rand(F, K, K, C_in).astype(np.float32)
    bias = np.random.rand(F).astype(np.float32)

    # Get matrices (non-njit)
    G, BT, AT = get_winograd_matrices()

    # Force C-contiguous and correct dtype before calling njit functions
    image = np.array(image, dtype=np.float32, order='C')
    kernels = np.array(kernels, dtype=np.float32, order='C')
    G = np.array(G, dtype=np.float32, order='C')
    BT = np.array(BT, dtype=np.float32, order='C')
    AT = np.array(AT, dtype=np.float32, order='C')
    bias = np.array(bias, dtype=np.float32, order='C')

    # Pre-transform kernels (will compile transform_kernel_U)
    U_transformed = transform_kernel_U(kernels, G)

    # Execute the Winograd pipeline (this will call the njit conv function)
    output = conv2d_winograd_F2x2_K3x3(image, U_transformed, G, BT, AT, bias, "relu")

    print("\n--- Winograd Execution Summary ---")
    print(f"Original Image Size: {image.shape}")
    print(f"Output Feature Map Size: {output.shape}")
    print(f"Total time complexity reduction for a single 3x3 convolution: 9 Multiplications -> 4 Multiplications.")


def conv_winograd(image, kernels, bias=None, stride=1, padding=0, activation=None):
    # Get matrices
    G, BT, AT = get_winograd_matrices()

    # Force C-contiguous and correct dtype before calling njit functions
    image = np.array(image, dtype=np.float32, order='C')
    kernels = np.array(kernels, dtype=np.float32, order='C')
    G = np.array(G, dtype=np.float32, order='C')
    BT = np.array(BT, dtype=np.float32, order='C')
    AT = np.array(AT, dtype=np.float32, order='C')
    bias = np.array(bias, dtype=np.float32, order='C')

    # Pre-transform kernels (will compile transform_kernel_U)
    U_transformed = transform_kernel_U(kernels, G)

    # Execute the Winograd pipeline (this will call the njit conv function)
    return conv2d_winograd_F2x2_K3x3(image, U_transformed, G, BT, AT, bias, activation)
