import cProfile
import pstats

import numpy as np
from scipy.fft import next_fast_len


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

    # --- 2. FFT 核心运算 ---
    # 1. 确定 FFT 尺寸
    p_h, p_w, i_c = image_padded.shape
    num_filters, k_h, k_w, k_c = kernels.shape
    fft_h = next_fast_len(p_h + k_h - 1)
    fft_w = next_fast_len(p_w + k_w - 1)

    # 预先计算 Kernel 的中心移位
    kernel_center_h = k_h // 2
    kernel_center_w = k_w // 2

    # A) 优化 Kernel 的 FFT (批量处理)
    # ---------------------------------
    # 将 kernels 从 (num_filters, k_h, k_w, i_c) 重塑/转置为 (num_filters * i_c, k_h, k_w)
    # 这样可以对第一维的所有元素进行批处理。

    # 1. 卷绕 (Shift) 操作：需要对每个 k_h x k_w 平面进行独立卷绕
    # 使用 np.reshape 将 (Nf, Kh, Kw, Ic) 变为 (Nf * Ic, Kh, Kw) 的视图
    # 使用 np.transpose 调整轴顺序，以便于操作

    # 形状 (Nf, Kh, Kw, Ic) -> (Nf, Ic, Kh, Kw)
    kernels_transposed = np.transpose(kernels, (0, 3, 1, 2))

    # 形状 (Nf, Ic, Kh, Kw) -> (Nf * Ic, Kh, Kw)
    kernels_reshaped = kernels_transposed.reshape(-1, k_h, k_w)

    num_kernel_batches = num_filters * i_c

    # 对所有 K_h x K_w 平面进行卷绕
    kernels_shifted = np.zeros_like(kernels_reshaped, dtype=np.float32)
    for i in range(num_kernel_batches):
        kernel_channel = kernels_reshaped[i]
        # 卷绕 (roll)，使其中心点位于 (0, 0)
        kernels_shifted[i] = np.roll(np.roll(kernel_channel, -kernel_center_h, axis=0), -kernel_center_w, axis=1)

    # 2. 批量 FFT
    # 对轴 1 (k_h) 和 轴 2 (k_w) 进行 FFT
    # kernels_shifted 的形状是 (Nf * Ic, k_h, k_w)
    # s=(fft_h, fft_w) 确保了零填充到正确尺寸
    kernels_fft_batched = np.fft.fftn(kernels_shifted,
                                      s=(fft_h, fft_w),
                                      axes=(1, 2))

    # 3. 恢复形状以便后续乘法 (Nf, Ic, fft_h, fft_w)
    kernels_fft = kernels_fft_batched.reshape(num_filters, i_c, fft_h, fft_w)

    # B) 优化 Image 的 FFT (批量处理)
    # ---------------------------------
    # image_padded 的形状是 (p_h, p_w, i_c)
    # 对轴 0 (p_h) 和 1 (p_w) 进行 2D FFT，轴 2 (i_c) 保持不变。
    # s=(fft_h, fft_w) 确保了零填充到正确尺寸。

    image_padded_fft = np.fft.fftn(image_padded,
                                   s=(fft_h, fft_w),
                                   axes=(0, 1))
    # image_padded_fft 的形状现在是 (fft_h, fft_w, i_c)

    # C) 核心乘法和 IFFT (使用批量操作)
    # ---------------------------------

    # kernels_fft 形状: (Nf, Ic, fft_h, fft_w)
    # image_padded_fft 形状: (fft_h, fft_w, Ic)

    # 为了广播和求和，我们需要调整形状：
    # Image: (fft_h, fft_w, Ic) -> (1, fft_h, fft_w, Ic) (为了与 Kernel 广播)
    # Kernel: (Nf, Ic, fft_h, fft_w) -> (Nf, fft_h, fft_w, Ic) (为了与 Image 广播)

    # 调整 Kernel 的轴：将 Ic 移到最后
    kernels_fft_adjusted = np.transpose(kernels_fft, (0, 2, 3, 1))  # (Nf, fft_h, fft_w, Ic)

    # conv_result_f 形状 (Nf, fft_h, fft_w)
    # einsum: 对于每个滤波器 f，对所有输入通道 c 求和 (Sum_c (Kernel[f, c, h, w] * Image[c, h, w]))
    conv_result_f = np.einsum('fhwc, hwc -> fhw', kernels_fft_adjusted, image_padded_fft)

    # D) 批量 IFFT
    # 对轴 1 (fft_h) 和轴 2 (fft_w) 进行 IFFT
    # conv_result_f 形状: (Nf, fft_h, fft_w)

    result_spatial_batched = np.fft.ifftn(conv_result_f, axes=(1, 2))

    # 将 IFFT 结果存储到 full_output
    # full_output 形状: (fft_h, fft_w, num_filters)
    # result_spatial_batched 形状: (num_filters, fft_h, fft_w)

    # 1. 取实部
    # 2. 轴转置 (Nf, H, W) -> (H, W, Nf)
    full_output = np.real(np.transpose(result_spatial_batched, (1, 2, 0)))

    # 添加偏置 (Bias) - 现已向量化
    if bias is not None:
        # 使用广播机制
        full_output += bias[np.newaxis, np.newaxis, :]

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