# import torch
# print("PyTorch 版本:", torch.__version__)
# print("XPU 是否可用:", torch.xpu.is_available())
# print("当前设备:", torch.device("xpu" if torch.xpu.is_available() else "cpu"))

# import torch
# import torch.nn as nn
# import time
#
# # 定义设备（和你现在的环境兼容）
# device = torch.device("xpu")
#
# # 定义一个简单的模型
# model = nn.Sequential(
#     nn.Linear(1024, 512),
#     nn.ReLU(),
#     nn.Linear(512, 10)
# ).to(device)
#
# # 生成随机数据
# data = torch.randn(1024, 1024).to(device)
# labels = torch.randint(0, 10, (1024,)).to(device)
#
# # 测试前向传播速度
# start = time.time()
# for _ in range(100):
#     output = model(data)
# end = time.time()
#
# print(f"XPU 加速完成，100 次前向传播耗时: {end - start:.2f} 秒")


# import torch
# import torch.nn as nn
# import time
#
# # ======================
# # 1. 测试设备：XPU（你的显卡）
# # ======================
# device_xpu = "xpu"
# model = nn.Sequential(
#     nn.Linear(2048, 1024),
#     nn.ReLU(),
#     nn.Linear(1024, 512),
#     nn.ReLU(),
#     nn.Linear(512, 10)
# ).to(device_xpu)
#
# data_xpu = torch.randn(2048, 2048).to(device_xpu)
#
# start = time.time()
# for _ in range(100):
#     out = model(data_xpu)
# torch.xpu.synchronize()  # 等待显卡完成计算
# time_xpu = time.time() - start
#
# # ======================
# # 2. 测试设备：CPU
# # ======================
# device_cpu = "cpu"
# model_cpu = nn.Sequential(
#     nn.Linear(2048, 1024),
#     nn.ReLU(),
#     nn.Linear(1024, 512),
#     nn.ReLU(),
#     nn.Linear(512, 10)
# ).to(device_cpu)
#
# data_cpu = torch.randn(2048, 2048).to(device_cpu)
#
# start = time.time()
# for _ in range(100):
#     out = model_cpu(data_cpu)
# time_cpu = time.time() - start
#
# # ======================
# # 3. 输出对比结果
# # ======================
# print("="*50)
# print(f"PyTorch 版本: {torch.__version__}")
# print(f"XPU 是否可用: {torch.xpu.is_available()}")
# print("="*50)
# print(f"XPU (Intel Arc 140T) 耗时: {time_xpu:.2f} 秒")
# print(f"CPU  耗时: {time_cpu:.2f} 秒")
# print("="*50)
# print(f"显卡 XPU 比 CPU 快: {time_cpu / time_xpu:.1f} 倍 🚀")



#
# import torch
#
# # ==============================================
# # 工程化标准写法：自动识别 GPU 类型，无需修改代码
# # ==============================================
# def get_device():
#     """
#     自动检测设备优先级：CUDA → XPU → CPU
#     你的电脑：自动走 XPU
#     NVIDIA 机器：自动走 CUDA
#     """
#     if torch.cuda.is_available():
#         return "cuda"
#     elif hasattr(torch, 'xpu') and torch.xpu.is_available():
#         return "xpu"
#     else:
#         return "cpu"
#
# # 全局设备
# DEVICE = get_device()
#
# # 打印当前环境（方便调试）
# print(f"✅ 自动选择设备: {DEVICE}")
# print(f"CUDA 可用: {torch.cuda.is_available()}")
# if hasattr(torch, 'xpu'):
#     print(f"XPU 可用: {torch.xpu.is_available()}")

# import torch
# import torch.nn as nn
#
# device = torch.device("xpu")
#
# model = nn.Linear(10, 2).to(device)
#
# x = torch.randn(4, 10).to(device)
#
# y = model(x)
#
# print(y)

import os

from datasets import load_dataset
from huggingface_hub import snapshot_download

data_dir = snapshot_download(repo_id="gaia-benchmark/GAIA", repo_type="dataset")
dataset = load_dataset(data_dir, "2023_level1", split="test")
for example in dataset:
    question = example["Question"]
    file_path = os.path.join(data_dir, example["file_path"])
