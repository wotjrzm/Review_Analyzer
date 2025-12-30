
import sys
print(f"Python Version: {sys.version}")
try:
    import torch
    print(f"Torch Version: {torch.__version__}")
    print("Torch import successful!")
except Exception as e:
    print(f"Torch import failed: {e}")
except OSError as e:
    print(f"Torch import failed (OSError): {e}")
