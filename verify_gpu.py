import torch
import sys

print("-" * 30)
print(f"Python Version: {sys.version}")
print(f"PyTorch Version: {torch.__version__}")
print("-" * 30)

if torch.cuda.is_available():
    print("✅ GPU (CUDA) is AVAILABLE!")
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")
else:
    print("❌ GPU is NOT available.")
    print("Installing PyTorch with CUDA support is required.")
print("-" * 30)
