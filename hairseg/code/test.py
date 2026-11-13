import torch

print(f"CUDA 사용 가능: {torch.cuda.is_available()}")
print(f"GPU 이름: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else '없음'}")
print(f"torch 버전: {torch.__version__} / CUDA 버전: {torch.version.cuda}")
print(f"bf16 지원: {torch.cuda.is_available() and torch.cuda.is_bf16_supported()}")
print(f"전체 VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB" if torch.cuda.is_available() else "전체 VRAM: -")