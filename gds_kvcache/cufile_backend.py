"""CuFileBackend: GPUDirect Storage via ctypes -> libcufile.so.

Linux + NVIDIA GPU + nvidia-fs required. Pointers must be device pointers
(allocated by cudaMalloc / torch.tensor(..., device='cuda').data_ptr()). The
file is opened with O_DIRECT; page offsets/sizes are 4KiB-aligned in typical
configs (page_bytes is 4KiB-aligned, and layer_bytes is 4KiB-aligned whenever
64 * num_kv_heads * head_dim * dtype_bytes is a multiple of 4096). Sub-page
layer tiles that are not 4KiB-aligned will raise; the store should fall back
to whole-page reads/writes for such configs (future task).
"""
from __future__ import annotations

import ctypes
import os

from gds_kvcache.errors import GDSIOError

try:
    _libcufile = ctypes.CDLL("libcufile.so.0", mode=ctypes.RTLD_GLOBAL)
    _HAS_CUFILE = True
except OSError:
    _libcufile = None
    _HAS_CUFILE = False


# cuFile opaque handle is a pointer-sized typedef.
if _HAS_CUFILE:
    class _CUfileHandle(ctypes.Structure):
        _fields_ = [("_opaque", ctypes.c_void_p)]

    # CUfileDescr_t: public fields are magic (0), handle (int = fd), type.
    class _CUfileDescr(ctypes.Structure):
        _fields_ = [
            ("magic", ctypes.c_uint),
            ("type", ctypes.c_int),   # CU_FILE_DEVICE_TYPE = 0 (regular fs/UFILE)
            ("handle", ctypes.c_int),  # file descriptor
            ("fs_type", ctypes.c_int),
            ("reserved", ctypes.c_char * 56),
        ]

    CU_FILE_TYPE_FS = 0

    _libcufile.cuFileHandleRegister.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),  # CUfileHandle_t* (we pass &ptr)
        ctypes.c_void_p,                  # const CUfileDescr_t*
    ]
    _libcufile.cuFileHandleRegister.restype = ctypes.c_int  # CUfileError_t

    _libcufile.cuFileHandleDeregister.argtypes = [ctypes.c_void_p]
    _libcufile.cuFileHandleDeregister.restype = ctypes.c_int

    _libcufile.cuFileRead.argtypes = [
        ctypes.c_void_p,  # handle
        ctypes.c_void_p,  # devPtr_base
        ctypes.c_size_t,  # size
        ctypes.c_int64,   # file_offset (off_t)
        ctypes.c_int64,   # devPtr_offset
    ]
    _libcufile.cuFileRead.restype = ctypes.c_ssize_t

    _libcufile.cuFileWrite.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    _libcufile.cuFileWrite.restype = ctypes.c_ssize_t

    _libcufile.cuFileBufRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    _libcufile.cuFileBufRegister.restype = ctypes.c_int
    _libcufile.cuFileBufDeregister.argtypes = [ctypes.c_void_p]
    _libcufile.cuFileBufDeregister.restype = ctypes.c_int

    # Human-readable error decoding (CUfileError_t -> const char *).
    # These symbols exist in some libcufile versions and are inline-only (absent
    # from the .so) in others, so resolve defensively.
    def _resolve(name, restype, *argtypes):
        try:
            f = getattr(_libcufile, name)
            f.restype = restype
            f.argtypes = list(argtypes)
            return f
        except (AttributeError, TypeError):
            return None

    _cufileGetErrorString = _resolve("cufileGetErrorString", ctypes.c_char_p, ctypes.c_int)
    _cufileGetErrorDescription = _resolve("cufileGetErrorDescription", ctypes.c_char_p, ctypes.c_int)
    # cufileInit(): initialize the cuFile library. MUST be called once before
    # cuFileHandleRegister/BufRegister in GDS; without it, registration fails.
    _cufileInit = _resolve("cufileInit", ctypes.c_int)

_CUFILE_INIT_DONE = False


def _ensure_cufile_init() -> None:
    """Call cufileInit() once (idempotent)."""
    global _CUFILE_INIT_DONE
    if _CUFILE_INIT_DONE or not _HAS_CUFILE:
        return
    _CUFILE_INIT_DONE = True
    if _cufileInit is None:
        return  # older libcufile auto-inits; nothing to call
    err = _cufileInit()
    if err != 0:
        raise GDSIOError(f"cufileInit failed: {cufile_error_string(err)}")


def has_cufile() -> bool:
    return _HAS_CUFILE


def cufile_error_string(err: int) -> str:
    """Decode a CUfileError_t. Falls back to 'status=0x..' if the decoder
    symbols aren't exported by this libcufile version."""
    get_str = _cufileGetErrorString if _HAS_CUFILE and _cufileGetErrorString else None
    get_desc = _cufileGetErrorDescription if _HAS_CUFILE and _cufileGetErrorDescription else None
    name = desc = None
    if get_str is not None:
        try:
            s = get_str(err)
            name = s.decode() if s else None
        except Exception:
            name = None
    if get_desc is not None:
        try:
            s = get_desc(err)
            desc = s.decode() if s else None
        except Exception:
            desc = None
    parts = [f"status=0x{err:x}"]
    if name:
        parts.append(name)
    if desc:
        parts.append(f"({desc})")
    return " ".join(parts)


class CuFileHandle:
    """Wraps a registered cuFile handle bound to an open fd."""

    def __init__(self, fd, cu_handle_ptr):
        self.fd = fd
        self.cu_handle = cu_handle_ptr  # c_void_p value (int)


class CuFileBackend:
    def __init__(self):
        # cuFile library must be initialized before any handle/buf registration.
        _ensure_cufile_init()

    def open(self, path: str):
        if not _HAS_CUFILE:
            raise GDSIOError("libcufile.so not available; cannot use CuFileBackend")
        # O_DIRECT value is 0x40000 on Linux x86_64.
        try:
            O_DIRECT = os.O_DIRECT
        except AttributeError:
            O_DIRECT = 0x40000
        fd = os.open(path, os.O_RDWR | os.O_CREAT | O_DIRECT, 0o644)
        descr = _CUfileDescr()
        descr.magic = 0x43554649  # "CUFI"
        descr.type = CU_FILE_TYPE_FS
        descr.handle = fd
        cu_ptr = ctypes.c_void_p()
        err = _libcufile.cuFileHandleRegister(ctypes.byref(cu_ptr), ctypes.byref(descr))
        if err != 0:
            os.close(fd)
            raise GDSIOError(f"cuFileHandleRegister failed: {cufile_error_string(err)} "
                             f"(fd={fd}, path={path!r})")
        return CuFileHandle(fd, cu_ptr.value)

    def read(self, handle, file_offset, dst_ptr, size):
        n = _libcufile.cuFileRead(ctypes.c_void_p(handle.cu_handle), ctypes.c_void_p(dst_ptr),
                                  size, file_offset, 0)
        if n < 0:
            raise GDSIOError(f"cuFileRead failed: {cufile_error_string(n)} "
                             f"(file_offset={file_offset}, size={size})")
        if n != size:
            raise GDSIOError(f"cuFileRead short read: got {n} want {size}")

    def write(self, handle, file_offset, src_ptr, size):
        n = _libcufile.cuFileWrite(ctypes.c_void_p(handle.cu_handle), ctypes.c_void_p(src_ptr),
                                   size, file_offset, 0)
        if n < 0:
            raise GDSIOError(f"cuFileWrite failed: {cufile_error_string(n)} "
                             f"(file_offset={file_offset}, size={size})")
        if n != size:
            raise GDSIOError(f"cuFileWrite short write: wrote {n} want {size}")

    def register_buf(self, ptr, size):
        err = _libcufile.cuFileBufRegister(ctypes.c_void_p(ptr), size, 0)
        if err != 0:
            raise GDSIOError(f"cuFileBufRegister failed: {cufile_error_string(err)} "
                             f"(ptr=0x{ptr:x}, size={size})")
        return ("cufile", ptr, size)

    def deregister_buf(self, handle):
        _ptr = handle[1] if isinstance(handle, tuple) else handle
        _libcufile.cuFileBufDeregister(ctypes.c_void_p(_ptr))

    def close(self, handle):
        _libcufile.cuFileHandleDeregister(ctypes.c_void_p(handle.cu_handle))
        os.close(handle.fd)
