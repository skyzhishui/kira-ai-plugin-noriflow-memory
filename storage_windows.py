"""Windows-only file guards for SQLite publication on local NTFS volumes."""

import ctypes
from contextlib import contextmanager
from ctypes import wintypes as wt

_GENERIC_READ = 0x80000000
_DELETE = 0x00010000
_FILE_SHARE_DELETE = 4
_OPEN_EXISTING = 3
_FILE_RENAME_INFO_EX = 22
_REPLACE_IF_EXISTS = 1
_POSIX_SEMANTICS = 2

_kernel = ctypes.WinDLL("kernel32", use_last_error=True)
_open = _kernel.CreateFileW
_open.argtypes = [
    wt.LPCWSTR,
    wt.DWORD,
    wt.DWORD,
    wt.LPVOID,
    wt.DWORD,
    wt.DWORD,
    wt.HANDLE,
]
_open.restype = wt.HANDLE
_close = _kernel.CloseHandle
_close.argtypes = [wt.HANDLE]
_close.restype = wt.BOOL
_set_info = _kernel.SetFileInformationByHandle
_set_info.argtypes = [wt.HANDLE, ctypes.c_int, wt.LPVOID, wt.DWORD]
_set_info.restype = wt.BOOL
_read = _kernel.ReadFile
_read.argtypes = [wt.HANDLE, wt.LPVOID, wt.DWORD, wt.LPDWORD, wt.LPVOID]
_read.restype = wt.BOOL


class _RenameInfo(ctypes.Structure):
    _fields_ = [
        ("Flags", wt.DWORD),
        ("RootDirectory", wt.HANDLE),
        ("FileNameLength", wt.DWORD),
        ("FileName", wt.WCHAR * 1),
    ]


@contextmanager
def _handle(path, access):
    # Deny concurrent readers and writers, including handles already open.
    # Sharing DELETE lets the guarded rename retire the old directory entry.
    handle = _open(str(path), access, _FILE_SHARE_DELETE, None, _OPEN_EXISTING, 0, None)
    if handle == wt.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield handle
    finally:
        _close(handle)


@contextmanager
def guard(path):
    """Read the SQLite header through the same handle that blocks writers."""
    with _handle(path, _GENERIC_READ) as handle:
        header = ctypes.create_string_buffer(100)
        size = wt.DWORD()
        if not _read(handle, header, len(header), ctypes.byref(size), None):
            raise ctypes.WinError(ctypes.get_last_error())
        yield header.raw[: size.value]


def replace(source, target):
    """Atomically replace a guarded file without closing its last handle."""
    # MoveFileEx (os.replace) rejects even a delete-sharing destination handle.
    # FileRenameInfoEx supports POSIX replacement on modern Windows. Fail closed
    # on unsupported filesystems instead of unlinking the destination first.
    name = str(target.absolute()).encode("utf-16-le")
    buffer = ctypes.create_string_buffer(ctypes.sizeof(_RenameInfo) + len(name))
    info = _RenameInfo.from_buffer(buffer)
    info.Flags = _REPLACE_IF_EXISTS | _POSIX_SEMANTICS
    info.FileNameLength = len(name)
    ctypes.memmove(
        ctypes.addressof(buffer) + _RenameInfo.FileName.offset, name, len(name)
    )
    with _handle(source, _DELETE) as handle:
        if not _set_info(handle, _FILE_RENAME_INFO_EX, buffer, len(buffer)):
            raise ctypes.WinError(ctypes.get_last_error())
