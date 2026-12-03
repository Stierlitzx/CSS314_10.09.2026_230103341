"""2D periodic stencil shared by Task 2 (Pool.map + pickle) and Task 3 (SharedMemory + Barrier).

new[r][c] = (3*c + up + down + left + right + 7) & 255 on a flat bytearray/bytes grid of H rows x W columns.
Both tasks use this exact function and the same fixed config, so final SHA-256 digests match bit for bit.
"""
import hashlib

import kf_common as kf

W = 2048
H = 256
STEPS = 300


def init_grid(seed, h, w):
    return hashlib.shake_256(seed + b"|grid|" + f"{h}x{w}".encode()).digest(h * w)


def step_rows(mid, top, bot, n, w):
    """Yield the n new rows for `mid` (n rows) with ghost rows `top` and `bot`."""
    mv = mid if isinstance(mid, memoryview) else memoryview(mid)
    for i in range(n):
        ce = mv[i * w:(i + 1) * w]
        up = mv[(i - 1) * w:i * w] if i else top
        dn = mv[(i + 1) * w:(i + 2) * w] if i < n - 1 else bot
        lf = bytes(ce[-1:]) + bytes(ce[:-1])
        rt = bytes(ce[1:]) + bytes(ce[:1])
        yield bytes([(3 * c + u + d + l + r + 7) & 255 for u, d, l, r, c in zip(up, dn, lf, rt, ce)])


def digest_grid(buf):
    return hashlib.sha256(bytes(buf)).hexdigest()
