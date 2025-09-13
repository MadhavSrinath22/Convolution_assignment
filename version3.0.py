'''
3.0
1.accept multiple channel input(RGB image)
2.support multiple channel output
3.support bias and activate function
'''
import numpy as np

def conv2d(image, kernels, bias=None, stride=1, padding=0, activation=None):
    """
    image: shape (H, W, C)
    kernels: shape (num_filters, kH, kW, C)
    bias: shape (num_filters,) or None
    activation: None, 'relu', 'sigmoid', 'tanh'
    """
    i_h, i_w, i_c = image.shape
    num_filters, k_h, k_w, k_c = kernels.shape
    assert i_c == k_c, "channel number must be match"

    # padding
    if padding > 0:
        image = np.pad(image, ((padding, padding), (padding, padding), (0, 0)), 
                       mode='constant', constant_values=0)

    # out size
    o_h = (i_h + 2 * padding - k_h) // stride + 1
    o_w = (i_w + 2 * padding - k_w) // stride + 1
    output = np.zeros((o_h, o_w, num_filters))

    # convolution
    for f in range(num_filters):
        kernel = kernels[f]
        for i in range(o_h):
            for j in range(o_w):
                start_i = i * stride
                start_j = j * stride
                region = image[start_i:start_i + k_h, start_j:start_j + k_w, :]
                val = np.sum(region * kernel)
                if bias is not None:
                    val += bias[f]
                output[i, j, f] = val

    # activate function
    if activation is not None:
        if activation == "relu":
            output = np.maximum(0, output)
        elif activation == "sigmoid":
            output = 1 / (1 + np.exp(-output))
        elif activation == "tanh":
            output = np.tanh(output)
        else:
            raise ValueError(f"get unknown activate function: {activation}")

    return output