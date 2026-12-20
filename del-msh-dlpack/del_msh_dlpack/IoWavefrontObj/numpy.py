from pathlib import Path

import numpy as np

from . import _load_arrays


def load(path_file: str | Path):
    """Return the 12 fields of IoWavefrontObj.load with writable float32 and uint32 arrays."""
    return _load_arrays(path_file, lambda obj: np.from_dlpack(obj).copy())
