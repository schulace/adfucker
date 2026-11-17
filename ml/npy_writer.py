"""Sequential writer for large .npy files (numpy only).

Multi-GB arrays on the Windows cache disk must not be written through a writable memory map:
flushing a 6 GB np.lib.format.open_memmap crashed Windows twice (bugcheck, no dump). This writes
the .npy header and then the rows in order with plain f.write calls, fsyncing every ~256 MB, so
the dirty data in flight stays small. Reading the result with np.load(..., mmap_mode="r") is fine.

    with NpyWriter(path, (n, 128, 128, 3), np.uint8) as w:
        w.write(rows)  # rows in order; leading dimension adds up to n
"""
import os

import numpy as np


class NpyWriter:
    def __init__(self, path, shape, dtype, sync_bytes=256 << 20):
        self.path, self.shape, self.dtype = path, tuple(shape), np.dtype(dtype)
        self.row_bytes = int(np.prod(self.shape[1:], dtype=np.int64)) * self.dtype.itemsize
        self.rows = 0
        self.sync_bytes, self.unsynced = sync_bytes, 0
        self.f = open(path, "wb")
        np.lib.format.write_array_header_1_0(
            self.f, {"descr": np.lib.format.dtype_to_descr(self.dtype), "fortran_order": False, "shape": self.shape})

    def write(self, rows):
        rows = np.ascontiguousarray(rows, dtype=self.dtype)
        if rows.shape[1:] != self.shape[1:] or self.rows + len(rows) > self.shape[0]:
            raise ValueError(f"rows {rows.shape} do not fit {self.shape} at row {self.rows}")
        # chunked so one write never hands the OS more than sync_bytes at once
        step = max(1, self.sync_bytes // max(1, self.row_bytes))
        for i in range(0, len(rows), step):
            part = rows[i:i + step]
            self.f.write(part.data)
            self.rows += len(part)
            self.unsynced += part.nbytes
            if self.unsynced >= self.sync_bytes:
                self.sync()

    def sync(self):
        self.f.flush()
        os.fsync(self.f.fileno())
        self.unsynced = 0

    def close(self):
        if self.f is None:
            return
        self.sync()
        self.f.close()
        self.f = None
        if self.rows != self.shape[0]:
            raise ValueError(f"{self.path}: wrote {self.rows} of {self.shape[0]} rows")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        elif self.f is not None:
            self.f.close()
            self.f = None
