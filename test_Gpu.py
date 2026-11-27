import torch

# 1. 查看 PyTorch 版本
print("PyTorch version:", torch.__version__)

# 2. 检查 CUDA 是否可用
print("CUDA available:", torch.cuda.is_available())

# 3. 查看 GPU 名称
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

    # 4. 创建一个 GPU 张量
    x = torch.rand(3, 3).cuda()

    print("Tensor device:", x.device)
    print("Tensor result:")
    print(x)

    print("\nGPU test successful!")
else:
    print("GPU is not available!")