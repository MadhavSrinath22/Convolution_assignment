import cProfile
import pstats

import numpy as np


def pad_image_with_zeros(image, padding):
    """
    辅助函数：对图像进行零填充
    """
    if padding <= 0:
        return image

    # 填充大小为 (padding, padding)
    pad_h = ((padding, padding),) * 2  # (padding, padding) for H, (padding, padding) for W

    # 对于通道维度，不填充
    pad_c = (0, 0)

    # 堆叠填充元组
    pads = pad_h + (pad_c,)

    # 使用 np.pad 进行零填充
    padded_image = np.pad(image, pads, mode='constant', constant_values=0)
    return padded_image


def conv2d_fft(image, kernels, bias=None, stride=1, padding=0, activation=None):
    """
    使用傅里叶变换（FFT）进行 2D 卷积，支持 Padding 和 Stride。

    Args:
        image (np.ndarray): 输入图像 (i_h, i_w, i_c)。
        kernels (np.ndarray): 卷积核 (num_filters, k_h, k_w, k_c)。
        bias (np.ndarray): 偏置项 (num_filters,)。
        stride (int): 步长 S。
        padding (int): 零填充 P。
        activation (str): 激活函数 ("relu", "sigmoid", "tanh")。

    Returns:
        np.ndarray: 卷积结果 (o_h, o_w, num_filters)。
    """
    i_h, i_w, i_c = image.shape
    num_filters, k_h, k_w, k_c = kernels.shape
    assert i_c == k_c, "通道数必须匹配"

    # --- 步骤 0: 填充 (Padding) ---
    # FFT 卷积的 padding 是在 FFT 之前对输入图像进行零填充
    if padding > 0:
        image_padded = pad_image_with_zeros(image, padding)
    else:
        image_padded = image

    p_h, p_w, _ = image_padded.shape  # 填充后的尺寸

    # --- 1. 确定输出和 FFT 尺寸 ---

    # a) 计算期望的输出尺寸 (o_h, o_w) - 你的朴素代码公式
    # 注意：这个输出尺寸是 *步长采样后* 的最终尺寸
    o_h = (p_h - k_h) // stride + 1
    o_w = (p_w - k_w) // stride + 1

    # b) 计算 Full Convolution 的尺寸 (即 FFT 运算所需的尺寸)
    # Full Convolution 的尺寸是 (P_H + K_H - 1) x (P_W + K_W - 1)
    fft_h = p_h + k_h - 1
    fft_w = p_w + k_w - 1

    # 初始化 Full 卷积结果的存储空间
    full_output = np.zeros((fft_h, fft_w, num_filters), dtype=np.float32)

    # --- 2. FFT 核心运算 ---

    # 预先计算一次 Kernel 的中心移位和 FFT (在循环外更高效)
    kernel_center_h = k_h // 2
    kernel_center_w = k_w // 2

    kernels_fft = np.zeros((num_filters, i_c, fft_h, fft_w), dtype=np.complex64)

    for f in range(num_filters):
        for c in range(i_c):
            kernel_channel = kernels[f, :, :, c]

            # 将核卷绕 (roll)，使其中心点 (center_h, center_w) 位于 (0, 0)
            kernel_shifted = np.roll(np.roll(kernel_channel, -kernel_center_h, axis=0), -kernel_center_w, axis=1)

            # FFT2 到 (fft_h, fft_w) 尺寸
            kernels_fft[f, c] = np.fft.fft2(kernel_shifted, s=(fft_h, fft_w))

    # 预先计算一次 Image 的 FFT
    image_padded_fft = np.zeros((i_c, fft_h, fft_w), dtype=np.complex64)
    for c in range(i_c):
        image_padded_fft[c] = np.fft.fft2(image_padded[:, :, c], s=(fft_h, fft_w))

    # 核心乘法和 IFFT
    for f in range(num_filters):
        conv_result_f = np.zeros((fft_h, fft_w), dtype=np.complex64)

        for c in range(i_c):
            # 频域乘法 (互相关)
            conv_result_f += image_padded_fft[c] * kernels_fft[f, c]

        # 逆 FFT (IFFT)
        result_spatial = np.fft.ifft2(conv_result_f)
        full_output[:, :, f] = np.real(result_spatial)

        # 添加偏置 (Bias)
        if bias is not None:
            full_output[:, :, f] += bias[f]

    # --- 3. 裁剪和步长采样 (Stride) ---

    # K_H/2 (向下取整) 是核的中心偏移量。这是需要从 Full 结果的左上角跳过的行数/列数。
    # 假设 k_h=3, k_w=3，则 offset = 1。
    offset_h = k_h // 2
    offset_w = k_w // 2

    # 裁剪 Full Convolution 结果的中心 i_h x i_w 区域
    # 裁剪的区域应该从 offset 处开始，长度为 i_h 和 i_w。
    cropped_valid = full_output[:p_h - k_h + 1, :p_w - k_w + 1, :]

    # 进行步长采样
    final_output = cropped_valid[::stride, ::stride, :]

    # 再次检查尺寸，确保与预期 o_h, o_w 匹配
    assert final_output.shape[0] == o_h and final_output.shape[1] == o_w, \
        f"输出尺寸不匹配! 期望 ({o_h}, {o_w}), 实际 {final_output.shape[:2]}"

    # --- 4. 激活函数 ---
    if activation is not None:
        if activation == "relu":
            np.maximum(0, final_output, out=final_output)  # 使用 inplace 操作
        elif activation == "sigmoid":
            # 必须创建一个新的数组，因为 sigmoid 不是 inplace 操作
            final_output = 1 / (1 + np.exp(-final_output))
        elif activation == "tanh":
            # 必须创建一个新的数组
            final_output = np.tanh(final_output)
        else:
            raise ValueError(f"未知激活函数: {activation}")

    return final_output


def main_profiler():
    # 禁用 print 输出以获得清晰的性能数据
    print("Starting profiler...")
    image_rgb = np.random.randint(0, 256, (5000, 5000, 3)).astype(np.float32)
    # kernel_rgb 是 (num_filters, k_h, k_w, k_c) = (3, 3, 3, 3)
    kernel_rgb = np.ones((3, 3, 3, 3), dtype=np.float32) / 27
    bias = np.zeros(3, dtype=np.float32)


    # 核心：使用 cProfile 运行你的代码
    # 将结果写入文件 'profile_output.prof'
    conv2d_fft(image_rgb, kernel_rgb, bias=bias, activation="relu")

    cProfile.runctx('conv2d_fft(image_rgb, kernel_rgb, bias=bias, activation="relu")',
    globals(),
    locals(),
    'profile_output.prof')

    print("Profiling finished. Analyzing results...")

    # 打印分析结果 (按总时间排序)
    p = pstats.Stats('profile_output.prof')
    p.strip_dirs().sort_stats('tottime').print_stats(20) # 打印前 20 个最耗时的函数

if __name__ == '__main__':
    main_profiler()