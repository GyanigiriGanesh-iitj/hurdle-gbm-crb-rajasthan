"""
Utility functions: Logging, Reproducibility seeds, Windows PyTorch DLLs, and Device Management.
"""

import os
import sys
import random
import logging
from typing import Optional
import numpy as np


def ensure_torch_dll():
    """
    Ensure PyTorch DLL directory is registered on Windows to prevent DLL load errors (c10.dll).
    Safe to call multiple times or on non-Windows platforms.
    """
    if sys.platform == "win32":
        try:
            python_site = os.path.join(
                os.path.dirname(sys.executable), "Lib", "site-packages", "torch", "lib"
            )
            if os.path.exists(python_site):
                os.add_dll_directory(python_site)
        except Exception:
            pass


# Automatically register DLLs before torch import
ensure_torch_dll()


def setup_logger(name: str = "PM25_Pipeline", log_file: Optional[str] = None) -> logging.Logger:
    """
    Configure clean, structured logging to console and optional log file.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def set_seed(seed: int = 42):
    """
    Set deterministic seeds across Python, NumPy, and PyTorch for exact reproducibility.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_device(logger: Optional[logging.Logger] = None):
    """
    Check and return the optimal PyTorch device (CUDA or CPU) with diagnostic logging.
    """
    ensure_torch_dll()
    import torch
    
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_count = torch.cuda.device_count()
        if logger:
            logger.info(f"CUDA Hardware Acceleration Active: {gpu_name} (Total GPUs: {gpu_count})")
    else:
        device = torch.device("cpu")
        if logger:
            logger.info("CUDA not detected. Utilizing Optimized Multi-threaded CPU device.")
            
    return device
