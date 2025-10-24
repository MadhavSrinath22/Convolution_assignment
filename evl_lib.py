"""Throughput evaluation script for different conv2d implementations on various datasets.
This script loads datasets from torchvision, applies different conv2d functions to each image,
and measures the throughput in images per second.
"""

import numpy as np
import time
import torchvision
import torchvision.transforms as transforms
import constants


# load dataset function
def load_dataset(dataset_name, root='./data'):
    """based on dataset_name, load the corresponding dataset from torchvision.datasets"""
    # common transform to convert PIL images to tensors
    transform = transforms.Compose([transforms.ToTensor()])

    # based on dataset_name, load the corresponding dataset
    if dataset_name == 'CIFAR10':
        dataset = torchvision.datasets.CIFAR10(root=root, train=True,
                                               download=True, transform=transform)
    elif dataset_name == 'CIFAR100':
        dataset = torchvision.datasets.CIFAR100(root=root, train=True,
                                                download=True, transform=transform)
    elif dataset_name == 'STL10':
        dataset = torchvision.datasets.STL10(root=root, split='train',
                                             download=True, transform=transform)
    elif dataset_name == 'SVHN':
        dataset = torchvision.datasets.SVHN(root=root, split='train',
                                            download=True, transform=transform)
    elif dataset_name == 'Places365':
        dataset = torchvision.datasets.Places365(root=root, split='train-standard',
                                                 download=True, transform=transform)
    elif dataset_name == 'CelebA':
        dataset = torchvision.datasets.CelebA(root=root, split='train',
                                              download=True, transform=transform)
    elif dataset_name == 'PCAM':
        dataset = torchvision.datasets.PCAM(root=root, split='train',
                                           download=True, transform=transform)
    elif dataset_name == 'Food101':
        dataset = torchvision.datasets.Food101(root=root, split='train',
                                               download=True, transform=transform)
    elif dataset_name == 'DTD':
        dataset = torchvision.datasets.DTD(root=root, split='train',
                                           download=True, transform=transform)
    elif dataset_name == 'ImageNet1000Mini':
        dataset_dir = f"{root}/imagenet-mini/train"
        dataset = torchvision.datasets.ImageFolder(root=dataset_dir, transform=transform)
        print(f"Loaded ImageNet1000Mini from {dataset_dir} with {len(dataset)} images.")
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    return dataset


# iterate over versions
def iterate_by_version(dataset_name, image_h_w_c_warmup, train_set, total_images, kernel_rgb, bias):
    for version_name, function_name in constants.VERSION_FUNCTIONS.items():

        print(f"\n--- Testing Version: {version_name} on {dataset_name} ---")

        # 1. warm-up Numba compilation
        print("preparing JIT compilation...")
        function_to_call = return_method_by_name(function_name)
        function_to_call(image_h_w_c_warmup, kernel_rgb, bias=bias, stride=1, padding=1, activation="relu")
        print("compilation done.")

        # 2. start performance test
        print(f"starting throughput evaluation on {total_images} images...")
        start_time = time.time()

        # 3.process each image in the dataset
        for idx in range(total_images):
            # get idx-th image from dataset
            image_tensor, _ = train_set[idx]

            # convert to HWC format
            image_numpy_chw = image_tensor.numpy()
            image_h_w_c = np.transpose(image_numpy_chw, (1, 2, 0))

            # convolution operation
            _ = function_to_call(image_h_w_c, kernel_rgb, bias=bias, stride=1, padding=1, activation="relu")

        end_time = time.time()
        total_duration = end_time - start_time

        # 4. print results
        print("\n---------------------- RESULTS -----------------------")
        print(f"Dataset: {dataset_name}")
        print(f"Total images processed: {total_images}")
        print(f"Image size (HxW): {image_h_w_c.shape[0]}x{image_h_w_c.shape[1]}")
        print(f"Total time taken: {total_duration:.4f} seconds")
        print(f"Throughput: {total_images / total_duration:.2f} images/second")
        print("------------------------------------------------------")


def main_eval(kernel_rgb=None, bias=None, dataset_list=None):
    # define a simple 3x3 averaging kernel for RGB images
    # shape: (out_channels, kernel_height, kernel_width, in_channels)
    if kernel_rgb is None:
        kernel_rgb = np.ones((3, 3, 3, 3), dtype=np.float32) / 27
        print("Using default averaging kernel.")
    if bias is None:
        bias = np.zeros(3, dtype=np.float32)
        print("Using default zero bias.")
    if dataset_list is None:
        dataset_list = constants.THROUGHPUT_EVAL_DATASET
        print("Using default dataset list.")

    # iterate over datasets
    for dataset_name in dataset_list:
        print(f"\n==================== Running on {dataset_name} ====================")

        # 1. load dataset
        train_set = load_dataset(dataset_name)
        total_images = len(train_set)

        # get one sample image for JIT warm-up
        image_tensor, _ = train_set[0]
        # convert to HWC format for our conv2d functions
        image_h_w_c_warmup = np.transpose(image_tensor.numpy(), (1, 2, 0))

        # iterate over versions
        iterate_by_version(dataset_name, image_h_w_c_warmup, train_set, total_images, kernel_rgb, bias)

def return_method_by_name(version_name):
    if version_name == "conv2d":
        import version3_0 as v_module
        return v_module.conv2d
    elif version_name == "conv2d_im2col":
        import version4_0_im2col as v_module
        return v_module.conv2d_im2col
    elif version_name == "im2col_lib_baseline":
        import version4_0_im2col_lib_baseline as v_module
        return v_module.im2col_lib_baseline
    else:
        raise ValueError(f"Unknown version: {version_name}")