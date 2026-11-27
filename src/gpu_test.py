import torch, time
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
x = torch.randn(2000, 2000, device='cuda')
torch.cuda.synchronize(); t = time.time()
for _ in range(20):
    y = x @ x
torch.cuda.synchronize()
print('20 matrix products on the GPU:', round(time.time() - t, 2), 's; result finite:', bool(torch.isfinite(y).all()))