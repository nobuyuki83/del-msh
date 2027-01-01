class _CapsuleAsDLPack:
    def __init__(self, cap):
        self._cap = cap
        self._used = False

    def __dlpack__(self, *, max_version=None, stream=None):
        if self._used:
            raise RuntimeError("DLPack capsule already consumed")
        self._used = True
        return self._cap

    def __dlpack_device__(self):
        # CPU: (kDLCPU=1, device_id=0)
        return (1, 0)


def get_cuda_driver_version():
    from .del_msh_dlpack import get_cuda_driver_version

    return get_cuda_driver_version()


def get_ptx_compiler_version():
    from .del_msh_dlpack import get_ptx_compiler_version

    return get_ptx_compiler_version()


def is_metal_supported() -> bool:
    """Whether this package is built with the `metal` feature on macOS"""
    from .del_msh_dlpack import is_metal_supported

    return is_metal_supported()
