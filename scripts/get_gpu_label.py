import torch
from triton.runtime.driver import driver


def get_gpu_label():
    target = driver.active.get_current_target()
    device = torch.cuda.current_device()
    num_cu = torch.cuda.get_device_properties(device).multi_processor_count
    return f"{target.arch}_cu{num_cu}"


def main():
    print(get_gpu_label())


if __name__ == "__main__":
    main()
