"""
as the thread num could only be set via environment variables before Numba is imported,
you should invoke thread_scalability_evaluation.sh script to run this test.
"""

import sys

import numpy as np
import time
import os
import constants
import evl_lib

# --- configuration ---
IMAGE_SIZE = 2048  # use a large image for performance testing
NUM_FILTERS = 64
KERNEL_SIZE = 3
NUM_RUNS = 5  # run multiple times and take average


def run_performance_test(function_to_call):
    """
    run performance test for a given conv2d function
    """
    # ... initialize random image and kernels
    np.random.seed(42)
    image = np.random.rand(IMAGE_SIZE, IMAGE_SIZE, 3).astype(np.float32)
    kernels = np.random.rand(NUM_FILTERS, KERNEL_SIZE, KERNEL_SIZE, 3).astype(np.float32)
    bias = np.zeros(NUM_FILTERS, dtype=np.float32)

    # 2. just-in-time compilation warm-up
    function_to_call(image, kernels, bias=bias, stride=1, padding=1, activation="relu")

    # 3. performance measurement
    total_time = 0.0
    for _ in range(NUM_RUNS):
        start_time = time.time()
        function_to_call(image, kernels, bias=bias, stride=1, padding=1, activation="relu")
        end_time = time.time()
        total_time += (end_time - start_time)

    return total_time / NUM_RUNS


if __name__ == '__main__':
    # 1.check command line arguments
    if len(sys.argv) < 2:
        print("Error: Missing version argument (e.g., v3_0 or v4_0)", file=sys.stderr)
        sys.exit(1)

    version_name = sys.argv[1] # get version from command line
    if version_name not in constants.VERSION_FUNCTIONS:
        print(f"Error: Unknown version {version_name}", file=sys.stderr)
        sys.exit(1)

    function_name = constants.VERSION_FUNCTIONS[version_name]
    function_to_call = evl_lib.return_method_by_name(function_name)
    current_threads = os.environ.get('NUMBA_NUM_THREADS', '1')

    # run performance test
    avg_runtime = run_performance_test(function_to_call)

    # print results
    print(f"{version_name}, {current_threads}, {avg_runtime:.6f}")