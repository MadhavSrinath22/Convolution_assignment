import numpy as np
from numba import njit, prange


# --- 辅助函数：填充 (与 Winograd 要求的块大小对齐) ---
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


# --- 核心 Winograd 变换矩阵 ---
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


# --- 步骤 1: 预计算 Kernel 变换 (U) ---
# 这一步是计算密集型的，但只在初始化时进行一次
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


# --- 步骤 2, 3, 4: 核心卷积函数 (Winograd) ---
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


    for tile_i in prange(num_tiles_h):
        for tile_j in range(num_tiles_w):
            Tile_Y_accumulated = np.zeros((num_filters, 2, 2), dtype=np.float32)
            start_i = tile_i * 2
            start_j = tile_j * 2

            for c in range(i_c):
                X = np.ascontiguousarray(image[start_i:start_i + 4, start_j:start_j + 4, c])

                # Input transform
                V_temp = BT @ X
                V = V_temp @ B

                for f in range(num_filters):
                    U = U_transformed[f, :, :, c]
                    Z = U * V
                    Y_temp = AT @ Z
                    Y = Y_temp @ A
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


# --- Example Usage (Non-Numba code for testing) ---
def main():
    # Setup dummy data (Simulating a single layer)
    H, W, C_in = 34, 34, 3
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


if __name__ == '__main__':
    main()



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
