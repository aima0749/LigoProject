import sys, importlib

print('python', sys.version.split()[0])
for m in ['numpy', 'scipy', 'pandas', 'sklearn', 'matplotlib', 'gwpy', 'gwosc', 'torch']:
    try:
        mod = importlib.import_module(m)
        print(f'{m:12s} OK  {getattr(mod, "__version__", "")}')
    except Exception as ex:
        print(f'{m:12s} MISSING  ({str(ex)[:60]})')
try:
    import torch
    print('cuda available:', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('gpu:', torch.cuda.get_device_name(0))
except Exception:
    pass