import torch

print("torch version:", torch.__version__)
print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())

x = torch.randn(2048, 2048, device="mps")
y = x @ x
torch.mps.synchronize()          # MPS runs async; wait for it to finish
print("float32 matmul ok, mean =", round(y.mean().item(), 4))

try:
    b = torch.ones(4, 4, dtype=torch.bfloat16, device="mps")
    print("bfloat16 ok:", (b @ b).sum().item())
except Exception as e:
    print("bfloat16 NOT supported:", e)