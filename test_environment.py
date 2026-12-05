# 作者: 橙流苏
# 2026年12月03日20时24分22秒
# 强扭的瓜不甜，但解渴


import torch
import transformers
import datasets

print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("Datasets:", datasets.__version__)

print("CUDA available:", torch.cuda.is_available())
# MPS(Metal Performance Shaders)：让PyTorch等程序能够调用苹果M芯片GPU来加速计算
print("MPS available:", torch.backends.mps.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))