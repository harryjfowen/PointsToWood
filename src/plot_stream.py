"""Whole-plot prediction in one streaming pass.

A plot is read in blocks and thinned to the brightest return per cell.
Cells are cut into 1 m cubes (50 cells, 8 cells of margin) and packed into
slots of 16384 points. Numba does the per-point work; Python only loops
over blocks, layers and batches.
"""
import math
import os
import queue
import threading
import time
import types
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from numba import njit
from tqdm.auto import tqdm

from src.io import load_file

J = dict(nogil=True, cache=True, boundscheck=False)
CAP = 16384          # points per slot (= per cube capacity)
CORE = 50            # cells per cube side: 1 m at 2 cm
MARGIN = 8           # cells of margin: 16 cm at 2 cm
YB, ZB = 17, 13      # cell key = x-in-layer | y | z
YO, ZO = 1 << 16, 1 << 12
NBIN = 1 << 20       # reflectance histogram bins (top 20 bits of the sortable float32 key)

PLY_TYPES = {'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1',
             'short': 'i2', 'int16': 'i2', 'ushort': 'u2', 'uint16': 'u2',
             'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4',
             'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8'}


# ---------------------------------------------------------------- numba kernels

@njit(**J)
def _cells(x, y, z, o, inv, core, key, lay, s, e):
    """Cell key and layer (cell x // core) of points s..e-1. Returns 1 + index of a bad point, or 0."""
    for i in range(s, e):
        a = int(np.floor((x[i] - o[0]) * inv))
        b = int(np.floor((y[i] - o[1]) * inv))
        c = int(np.floor((z[i] - o[2]) * inv))
        l = a // core
        if not (-YO <= b < YO and -ZO <= c < ZO and -30000 < l < 30000):
            return i + 1
        lay[i] = l
        key[i] = ((a - l * core) << (YB + ZB)) | ((b + YO) << ZB) | (c + ZO)
    return 0


@njit(**J)
def _split(lay, lo, n):
    """Stable group of point indices by layer. Returns order and group starts."""
    c = np.zeros(n + 1, np.int64)
    for v in lay:
        c[v - lo + 1] += 1
    for i in range(n):
        c[i + 1] += c[i]
    p = c[:-1].copy()
    od = np.empty(len(lay), np.int32)
    for i in range(len(lay)):
        k = lay[i] - lo
        od[p[k]] = i
        p[k] += 1
    return od, c


@njit(inline='always')
def _slot(k, sh):
    # neighbours along z share a cache line: hash the column block, keep the low bits
    return np.int64(((np.uint64(k >> 4) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(sh)) << np.uint64(4)) | (k & 15)


@njit(**J)
def _insert(od, key, x, y, z, r, lab, o, tab, sh, K, P, R, Lb, n):
    """Keep the brightest point per cell (ties: first in file)."""
    m = len(tab) - 1
    for i in od:
        k = key[i]
        h = _slot(k, sh)
        while True:
            j = tab[h]
            if j < 0:
                tab[h] = n
                K[n] = k
                P[n, 0] = x[i] - o[0]
                P[n, 1] = y[i] - o[1]
                P[n, 2] = z[i] - o[2]
                R[n] = r[i]
                Lb[n] = lab[i]
                n += 1
                break
            if K[j] == k:
                if r[i] > R[j]:
                    P[j, 0] = x[i] - o[0]
                    P[j, 1] = y[i] - o[1]
                    P[j, 2] = z[i] - o[2]
                    R[j] = r[i]
                    Lb[j] = lab[i]
                break
            h = (h + 1) & m
    return n


@njit(**J)
def _rehash(tab, sh, K, n):
    m = len(tab) - 1
    for j in range(n):
        h = _slot(K[j], sh)
        while tab[h] >= 0:
            h = (h + 1) & m
        tab[h] = j


@njit(**J)
def _find(key, tab, sh, K, od, base, G, out):
    """out[i] = G[base + j] for the kept cell j that holds point i. Returns the number of misses."""
    m = len(tab) - 1
    bad = 0
    for i in od:
        k = key[i]
        h = _slot(k, sh)
        while True:
            j = tab[h]
            if j < 0:
                bad += 1
                break
            if K[j] == k:
                out[i] = G[base + j]
                break
            h = (h + 1) & m
    return bad


@njit(**J)
def _near(K, n, lo, hi):
    """Positions of cells whose layer-x (local) lies in [lo, hi)."""
    c = 0
    for i in range(n):
        a = K[i] >> (YB + ZB)
        if lo <= a < hi:
            c += 1
    q = np.empty(c, np.int32)
    c = 0
    for i in range(n):
        a = K[i] >> (YB + ZB)
        if lo <= a < hi:
            q[c] = i
            c += 1
    return q


@njit(**J)
def _unkey(K, dx, cx, cy, cz):
    for i in range(len(K)):
        k = K[i]
        cx[i] = (k >> (YB + ZB)) + dx
        cy[i] = ((k >> ZB) & ((1 << YB) - 1)) - YO
        cz[i] = (k & ((1 << ZB) - 1)) - ZO


@njit(**J)
def _dice(cx, cy, cz, core, mar, cap):
    """Cut points into cubes with margins. cx is relative to the layer (may lie in the margins).
    Returns point lists, starts and core boxes (layer-local x, shifted y and z)."""
    n = len(cx)
    y0 = cy.min() // core
    z0 = cz.min() // core
    ny = cy.max() // core - y0 + 1
    nz = cz.max() // core - z0 + 1
    cnt = np.zeros(ny * nz + 1, np.int64)
    own = np.zeros(ny * nz, np.int64)
    for ps in range(2):
        if ps == 1:
            for g in range(ny * nz):
                cnt[g + 1] += cnt[g]
            pos = cnt[:-1].copy()
            lst = np.empty(cnt[-1], np.int32)
        for i in range(n):
            a = cy[i] // core - y0
            u = cy[i] - (a + y0) * core
            b = cz[i] // core - z0
            v = cz[i] - (b + z0) * core
            a0 = a - 1 if u < mar and a > 0 else a
            a1 = a + 1 if u >= core - mar and a < ny - 1 else a
            b0 = b - 1 if v < mar and b > 0 else b
            b1 = b + 1 if v >= core - mar and b < nz - 1 else b
            for p in range(a0, a1 + 1):
                for q in range(b0, b1 + 1):
                    g = p * nz + q
                    if ps == 0:
                        cnt[g + 1] += 1
                    else:
                        lst[pos[g]] = i
                        pos[g] += 1
            if ps == 0 and 0 <= cx[i] < core:
                own[a * nz + b] += 1
    big = 0
    tot = 0
    for g in range(ny * nz):
        c = cnt[g + 1] - cnt[g]
        if own[g]:
            tot += c
            big = max(big, c)
    S = np.empty(24 * big + 16 if big > cap else 16, np.int32)
    st = np.empty((64, 8), np.int64)
    out = np.empty(int(tot * 1.2) + 1024, np.int32)
    ptr = [0]
    box = [(0, 0, 0, 0, 0, 0)]
    m = 0
    for g in range(ny * nz):
        if own[g] == 0:
            continue
        a = cnt[g]
        c = cnt[g + 1] - a
        Y = (g // nz + y0) * core
        Z = (g % nz + z0) * core
        if m + 4 * c > len(out):
            t = np.empty(int(len(out) * 1.5) + 4 * c, np.int32)
            t[:m] = out[:m]
            out = t
        if c <= cap:
            out[m:m + c] = lst[a:a + c]
            m += c
            ptr.append(m)
            box.append((0, core, Y, Y + core, Z, Z + core))
            continue
        S[:c] = lst[a:a + c]
        top = 1
        st[0] = np.array([0, c, 0, core, Y, Y + core, Z, Z + core])
        while top:
            top -= 1
            s, e = st[top, 0], st[top, 1]
            bx = st[top, 2:8].copy()
            if e - s <= cap:
                if m + (e - s) > len(out):
                    t = np.empty(int(len(out) * 1.5) + (e - s), np.int32)
                    t[:m] = out[:m]
                    out = t
                out[m:m + e - s] = S[s:e]
                m += e - s
                ptr.append(m)
                box.append((bx[0], bx[1], bx[2], bx[3], bx[4], bx[5]))
                continue
            d = 0
            for k in (1, 2):
                if bx[2 * k + 1] - bx[2 * k] > bx[2 * d + 1] - bx[2 * d]:
                    d = k
            if bx[2 * d + 1] - bx[2 * d] < 2:
                raise ValueError('cube cannot be halved')
            mid = (bx[2 * d] + bx[2 * d + 1]) // 2
            w = e
            C = cx if d == 0 else (cy if d == 1 else cz)
            for h in range(2):
                b0 = bx.copy()
                b0[2 * d + 1 - h] = mid
                f = w
                oc = 0
                for t0 in range(s, e):
                    i = S[t0]
                    v = C[i]
                    if b0[2 * d] - mar <= v < b0[2 * d + 1] + mar:
                        S[w] = i
                        w += 1
                        oc += (b0[0] <= cx[i] < b0[1] and b0[2] <= cy[i] < b0[3] and b0[4] <= cz[i] < b0[5])
                if oc:
                    st[top, 0] = f
                    st[top, 1] = w
                    st[top, 2:8] = b0
                    top += 1
                else:
                    w = f
    return out[:m], np.array(ptr), np.array(box)[1:]


@njit(**J)
def _core_flags(lst, ptr, box, cx, cy, cz):
    """True where a cube entry is a core point of its cube."""
    out = np.zeros(len(lst), np.bool_)
    for c in range(len(ptr) - 1):
        b = box[c]
        for q in range(ptr[c], ptr[c + 1]):
            i = lst[q]
            out[q] = (b[0] <= cx[i] < b[1]) and (b[2] <= cy[i] < b[3]) and (b[4] <= cz[i] < b[5])
    return out


@njit(**J)
def _pack(cnt, cap):
    """Largest cube first into the fullest slot with room. Returns slot and place of each cube."""
    od = np.argsort(-cnt)
    head = np.full(cap + 1, -1, np.int64)
    nxt = np.full(len(cnt), -1, np.int64)
    W = np.zeros((cap >> 6) + 1, np.uint64)
    slot = np.empty(len(cnt), np.int64)
    at = np.empty(len(cnt), np.int64)
    ns = 0
    for i in od:
        c = cnt[i]
        w = c >> 6
        v = (W[w] >> np.uint64(c & 63)) << np.uint64(c & 63)
        r = -1
        while True:
            if v:
                b = 0
                while not (v >> np.uint64(b)) & np.uint64(1):
                    b += 1
                r = (w << 6) + b
                break
            w += 1
            if w >= len(W):
                break
            v = W[w]
        if r < 0:
            s = ns
            ns += 1
            r = cap
        else:
            s = head[r]
            head[r] = nxt[s]
            if head[r] < 0:
                W[r >> 6] &= ~(np.uint64(1) << np.uint64(r & 63))
        slot[i] = s
        at[i] = cap - r
        r -= c
        if r > 0:
            nxt[s] = head[r]
            head[r] = s
            W[r >> 6] |= np.uint64(1) << np.uint64(r & 63)
    return slot, at, ns


@njit(**J)
def _fill(lst, ptr, box, slot, at, ns, cap, P, R, cx, cy, cz, x0, sp, pos, refl, idx, cube):
    """Write cube points into slots, relative to each cube centre. idx = layer-local index for core points, else -1."""
    idx[:] = -1
    cube[:] = -1
    for c in range(len(slot)):
        s = slot[c]
        t = at[c]
        b = box[c]
        m0 = (x0 + (b[0] + b[1]) * .5) * sp
        m1 = (b[2] + b[3]) * .5 * sp
        m2 = (b[4] + b[5]) * .5 * sp
        for q in range(ptr[c], ptr[c + 1]):
            i = lst[q]
            pos[s, t, 0] = P[i, 0] - m0
            pos[s, t, 1] = P[i, 1] - m1
            pos[s, t, 2] = P[i, 2] - m2
            refl[s, t] = R[i]
            cube[s, t] = c
            if b[0] <= cx[i] < b[1] and b[2] <= cy[i] < b[3] and b[4] <= cz[i] < b[5]:
                idx[s, t] = i
            t += 1


@njit(**J)
def _runs(c):
    """Cube number inside the slot for each point (0, 1, 2, ...) and the count."""
    out = np.empty(len(c), np.int64)
    k = -1
    for i in range(len(c)):
        if i == 0 or c[i] != c[i - 1]:
            k += 1
        out[i] = k
    return out, k + 1


@njit(**J)
def _radius(pos, bid, sf):
    """Largest distance from the cube centre per cube."""
    for i in range(len(bid)):
        d = math.sqrt(float(pos[i, 0]) ** 2 + float(pos[i, 1]) ** 2 + float(pos[i, 2]) ** 2)
        if d > sf[bid[i]]:
            sf[bid[i]] = d


@njit(**J)
def _hist(r, bits, hist):
    """Count finite values per sortable-key bin. Returns count, min and max of the finite values."""
    n = 0
    lo = np.inf
    hi = -np.inf
    for i in range(len(r)):
        b = np.int64(bits[i])
        if (b & 0x7F800000) == 0x7F800000:
            continue
        v = r[i]
        if v < lo:
            lo = v
        if v > hi:
            hi = v
        if b == 0x80000000:
            b = 0
        if b & 0x80000000:
            k = (~b) & 0xFFFFFFFF
        else:
            k = b | 0x80000000
        hist[k >> 12] += 1
        n += 1
    return n, lo, hi


@njit(**J)
def _rank_of(bits, lut, out):
    """Average rank of each value's bin. Non-finite values get 0."""
    for i in range(len(bits)):
        b = np.int64(bits[i])
        if (b & 0x7F800000) == 0x7F800000:
            out[i] = 0.0
            continue
        if b == 0x80000000:
            b = 0
        if b & 0x80000000:
            k = (~b) & 0xFFFFFFFF
        else:
            k = b | 0x80000000
        out[i] = lut[k >> 12]


@njit(**J)
def _glue(src, segs, dst, pred, pw):
    """Copy the kept byte ranges of each row, then prediction and pwood."""
    po = dst.shape[1] - 5
    for i in range(src.shape[0]):
        for q in range(segs.shape[0]):
            so = segs[q, 0]
            do = segs[q, 1]
            for j in range(segs[q, 2]):
                dst[i, do + j] = src[i, so + j]
        dst[i, po] = pred[i]
        for j in range(4):
            dst[i, po + 1 + j] = pw[i, j]


# ---------------------------------------------------------------- input

def _ply_header(path):
    """Header of a binary little-endian PLY, or None for other files."""
    with open(path, 'rb') as f:
        head = f.read(1 << 16)
    end = head.find(b'end_header')
    if not head.startswith(b'ply') or end < 0:
        return None
    hdr = head[:head.index(b'\n', end) + 1]
    fmt = None
    n = None
    elems = 0
    props, comments = [], []
    for ln in hdr.decode('latin-1').splitlines():
        t = ln.split()
        if not t:
            continue
        if t[0] == 'format':
            fmt = t[1]
        elif t[0] == 'element':
            elems += 1
            if t[1] == 'vertex':
                n = int(t[2])
        elif t[0] in ('comment', 'obj_info'):
            comments.append(ln.strip())
        elif t[0] == 'property':
            if t[1] == 'list':
                raise ValueError(f'{path}: list properties are not supported')
            if t[1] not in PLY_TYPES:
                raise ValueError(f'{path}: unknown PLY type {t[1]}')
            props.append((t[2], t[1], PLY_TYPES[t[1]]))
    if fmt is None or fmt == 'ascii':
        return None
    if fmt != 'binary_little_endian':
        raise ValueError(f'{path}: only binary little-endian PLY is read directly (found {fmt})')
    if n is None or elems != 1:
        raise ValueError(f'{path}: a PLY file must hold one vertex element')
    return hdr, n, props, comments


def _roles(names):
    """Which columns hold x, y, z, reflectance and label (naming as preprocess_point_cloud_data)."""
    clean = [nm.lower().replace('scalar_', '') for nm in names]

    def find(test):
        for nm, c in zip(names, clean):
            if test(c):
                return nm
        return None

    xyz = [find(lambda c, k=k: c == k) for k in 'xyz']
    if None in xyz:
        raise ValueError(f'point cloud needs x, y and z columns, found: {names}')
    label = find(lambda c: 'label' in c) or find(lambda c: 'truth' in c)
    # an extra 'refl' dimension wins over the standard intensity
    refl = find(lambda c: 'refl' in c) or find(lambda c: 'intensity' in c)
    return dict(x=xyz[0], y=xyz[1], z=xyz[2], refl=refl, label=label)


def _source(path, block):
    """One input as a dict: row dtype, column list, header lines, roles and a loader(start, count)."""
    ply = _ply_header(path)
    if ply is not None:
        hdr, n, props, comments = ply
        dt = np.dtype([(nm, '<' + code) for nm, _, code in props])
        if os.path.getsize(path) < len(hdr) + n * dt.itemsize:
            raise ValueError(f'{path}: file is shorter than its header says ({n} points)')

        def load(a, m):
            b = np.empty(m, dt)
            mv = memoryview(b.view(np.uint8))
            off = len(hdr) + a * dt.itemsize
            g = 0
            with open(path, 'rb') as f:
                fd = f.fileno()
                while g < len(mv):
                    got = os.preadv(fd, [mv[g:]], off + g)
                    if got == 0:
                        raise EOFError(f'{path}: file ended early')
                    g += got
            return b

        return dict(n=n, dt=dt, props=props, comments=comments, roles=_roles([p[0] for p in props]), load=load)

    # any other format: load the table in memory, then use the same code
    df, _ = load_file(path, additional_headers=True, all_dims=True)
    names = [str(c) for c in df.columns]
    dt = np.dtype([(nm, '<f8') for nm in names])
    arr = np.empty(len(df), dt)
    for nm in names:
        arr[nm] = df[nm].to_numpy(dtype=np.float64)
    props = [(nm, 'double', 'f8') for nm in names]
    return dict(n=len(df), dt=dt, props=props, comments=[], roles=_roles(names),
                load=lambda a, m: arr[a:a + m])


def _xyz(b, roles):
    out = []
    for nm in (roles['x'], roles['y'], roles['z']):
        v = b[nm]
        out.append(v if v.dtype.kind == 'f' else v.astype(np.float64))
    return out


# ---------------------------------------------------------------- thinning and ranks

def _new_layer():
    return dict(n=0, K=np.empty(0, np.int64), P=np.empty((0, 3), np.float32), R=np.empty(0, np.float32),
                Lb=np.empty(0, np.float32), tab=np.full(1024, -1, np.int32), sh=64 - 6)


def _add(st, od, key, x, y, z, r, lab, o):
    need = st['n'] + len(od)
    if need > len(st['K']):
        c = max(int(st['n'] * 1.3) + len(od), 1024)
        for q in ('K', 'P', 'R', 'Lb'):
            a = st[q]
            b = np.empty((c,) + a.shape[1:], a.dtype)
            b[:st['n']] = a[:st['n']]
            st[q] = b
    if need * 1.6 > len(st['tab']):
        b = int(np.ceil(np.log2(max(st['n'] * 1.6 + len(od), need * 1.05, 1024))))
        if (1 << b) > len(st['tab']):
            st['tab'] = np.full(1 << b, -1, np.int32)
            st['sh'] = 64 - (b - 4)
            _rehash(st['tab'], st['sh'], st['K'], st['n'])
    st['n'] = _insert(od, key, x, y, z, r, lab, o, st['tab'], st['sh'], st['K'], st['P'], st['R'], st['Lb'], st['n'])


def _cells_block(pool, threads, x, y, z, origin, inv):
    """Cell keys of a block, and its layers as (first layer, order, group starts)."""
    m = len(x)
    key = np.empty(m, np.int64)
    lay = np.empty(m, np.int32)
    e = np.linspace(0, m, threads + 1).astype(np.int64)
    errs = list(pool.map(lambda k: _cells(x, y, z, origin, inv, CORE, key, lay, e[k], e[k + 1]),
                         range(threads)))
    if any(errs):
        raise ValueError('plot too large for the cell numbers (coordinates span too far)')
    lo = int(lay.min())
    od, c = _split(lay, lo, int(lay.max()) - lo + 1)
    return key, lo, od, c


def _rank_table(hist, n, vmin, vmax):
    """Bin -> average rank scaled to -1..1 (as quantile_normalize_reflectance). Zeros if all equal."""
    if n <= 1 or not (vmax - vmin >= 1e-8):
        return np.zeros(NBIN, np.float32)
    before = np.cumsum(hist) - hist
    avg = before + (hist - 1) / 2.0
    return (avg / (n - 1) * 2.0 - 1.0).astype(np.float32)


def _refl_block(b, roles, no_refl, m):
    """Reflectance of a block as a new float32 array; non-finite values become -inf."""
    if no_refl or roles['refl'] is None:
        return np.zeros(m, np.float32)
    r = np.array(b[roles['refl']], np.float32)   # always a copy: the block may be a view of the input
    bad = ~np.isfinite(r)
    if bad.any():
        r[bad] = -np.inf
    return r


def _thin(src, spacing, no_refl, threads, block):
    """Read the plot in blocks, keep the brightest return per cell, then turn reflectance into rank values.
    Reflectance is ranked over all points with finite coordinates and finite reflectance."""
    roles = src['roles']
    n = src['n']
    inv = 1.0 / spacing
    pool = ThreadPoolExecutor(threads)
    io = ThreadPoolExecutor(1)
    L = {}
    hist = np.zeros(NBIN, np.int64)
    nfin, vmin, vmax = 0, np.inf, -np.inf
    origin = None
    skipped = 0
    try:
        nx = io.submit(src['load'], 0, min(block, n)) if n else None
        for a in range(0, n, block):
            b = nx.result()
            if a + block < n:
                nx = io.submit(src['load'], a + block, min(block, n - a - block))
            x, y, z = _xyz(b, roles)
            r = _refl_block(b, roles, no_refl, len(b))
            lab = np.array(b[roles['label']], np.float32) if roles['label'] else np.zeros(len(b), np.float32)
            good = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            if not good.all():
                skipped += int(good.size - good.sum())
                x, y, z, r, lab = x[good], y[good], z[good], r[good], lab[good]
            m = len(x)
            if m == 0:
                continue
            if origin is None:
                origin = np.floor([float(x[0]), float(y[0]), float(z[0])])
            if not no_refl:
                k, lo_, hi_ = _hist(r, r.view(np.uint32), hist)
                nfin += k
                vmin = min(vmin, lo_)
                vmax = max(vmax, hi_)
            key, lo, od, c = _cells_block(pool, threads, x, y, z, origin, inv)
            jobs = [(lo + k, od[c[k]:c[k + 1]]) for k in range(len(c) - 1) if c[k + 1] > c[k]]
            for l, _ in jobs:
                L.setdefault(l, _new_layer())
            list(pool.map(lambda j: _add(L[j[0]], j[1], key, x, y, z, r, lab, origin), jobs))
        if origin is None:
            origin = np.zeros(3)
        lut = _rank_table(hist, nfin, vmin, vmax) if not no_refl else np.zeros(NBIN, np.float32)
        for st in L.values():
            out = np.empty(len(st['R']), np.float32)
            _rank_of(st['R'].view(np.uint32), lut, out)
            st['R'] = out
    finally:
        pool.shutdown()
        io.shutdown()
    has_refl = (not no_refl) and roles['refl'] is not None and vmax - vmin >= 1e-8
    return dict(L=L, origin=origin, skipped=skipped, refl=bool(has_refl))


def read_plot(path, spacing=0.02, no_refl=False, threads=None, block=4_000_000):
    """Thinned cells of a plot as numpy arrays (no network). Used for training."""
    src = _source(path, block)
    th = _thin(src, spacing, no_refl, threads or os.cpu_count() or 1, block)
    cells, xyz, refl, lab = [], [], [], []
    for l in sorted(th['L']):
        st = th['L'][l]
        n = st['n']
        cx = np.empty(n, np.int32)
        cy = np.empty(n, np.int32)
        cz = np.empty(n, np.int32)
        _unkey(st['K'][:n], l * CORE, cx, cy, cz)
        cells.append(np.stack([cx, cy, cz], 1))
        xyz.append(st['P'][:n])
        refl.append(st['R'][:n])
        lab.append(st['Lb'][:n])
    if not cells:
        cells, xyz, refl, lab = [np.zeros((0, 3), np.int32)], [np.zeros((0, 3), np.float32)], [np.zeros(0, np.float32)], [np.zeros(0, np.float32)]
    return dict(cell=np.concatenate(cells), xyz=np.concatenate(xyz), origin=th['origin'],
                refl=np.concatenate(refl),
                label=np.concatenate(lab) if src['roles']['label'] else None)


def cut_cubes(cell, offset=(0, 0, 0), core=CORE, margin=MARGIN, capacity=CAP):
    """Cubes of a small plot held in memory.
    Returns point (indices into cell), ptr (starts, len C+1), is_core (per entry) and box (C x 6 cell bounds)."""
    cell = np.asarray(cell)
    n = len(cell)
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(1, np.int64), np.zeros(0, bool), np.zeros((0, 6), np.int64)
    o = np.asarray(offset, np.float64)
    xs = [np.ascontiguousarray(cell[:, i], np.float64) for i in range(3)]
    key = np.empty(n, np.int64)
    lay = np.empty(n, np.int32)
    if _cells(xs[0], xs[1], xs[2], o, 1.0, core, key, lay, 0, n):
        raise ValueError('cell coordinates out of range')
    lo = int(lay.min())
    od, c = _split(lay, lo, int(lay.max()) - lo + 1)
    pts, ptrs, flags, boxes = [], [], [], []
    total = 0
    nl = len(c) - 1
    for k in range(nl):
        if c[k + 1] == c[k]:
            continue
        parts = [(od[c[k]:c[k + 1]], 0)]
        if k > 0 and c[k] > c[k - 1]:
            prev = od[c[k - 1]:c[k]]
            q = _near(key[prev], len(prev), core - margin, core)
            parts.append((prev[q], -core))
        if k + 1 < nl and c[k + 2] > c[k + 1]:
            nxt = od[c[k + 1]:c[k + 2]]
            q = _near(key[nxt], len(nxt), 0, margin)
            parts.append((nxt[q], core))
        idx = np.concatenate([p for p, _ in parts])
        C = np.empty((3, len(idx)), np.int32)
        a = 0
        for p, d in parts:
            m = len(p)
            _unkey(key[p], d, C[0, a:a + m], C[1, a:a + m], C[2, a:a + m])
            a += m
        lst, ptr, box = _dice(C[0], C[1], C[2], core, margin, capacity)
        pts.append(idx[lst].astype(np.int64))
        flags.append(_core_flags(lst, ptr, box, C[0], C[1], C[2]))
        ptrs.append(ptr[1:] + total)
        total += len(lst)
        bx = box.astype(np.int64)
        l = lo + k
        bx[:, 0:2] += l * core + int(o[0])
        bx[:, 2:4] += int(o[1])
        bx[:, 4:6] += int(o[2])
        boxes.append(bx)
    point = np.concatenate(pts)
    ptr = np.concatenate([np.zeros(1, np.int64)] + ptrs)
    return point, ptr, np.concatenate(flags), np.concatenate(boxes)


# ---------------------------------------------------------------- network pass

def _angles(n):
    """Rotations about z, as in src/predicter.py."""
    if n <= 1:
        return [0.0]
    if n == 2:
        return [0.0, math.radians(16.23)]
    return [2.0 * math.pi * i / n for i in range(n)]


def _layer_slots(L, l, sp):
    """Dice one layer: its own cells plus the margins of both neighbours, packed into slots."""
    A = L[l]
    n = A['n']
    P = [A['P'][:n]]
    R = [A['R'][:n]]
    K = [(A['K'][:n], 0)]
    for d, lo, hi in ((-1, CORE - MARGIN, CORE), (1, 0, MARGIN)):
        N = L.get(l + d)
        if N is not None:
            q = _near(N['K'], N['n'], lo, hi)
            P.append(N['P'][q])
            R.append(N['R'][q])
            K.append((N['K'][q], d * CORE))
    P = np.concatenate(P)
    R = np.concatenate(R)
    C = np.empty((3, len(P)), np.int32)
    a = 0
    for k, d in K:
        m = len(k)
        _unkey(k, d, C[0, a:a + m], C[1, a:a + m], C[2, a:a + m])
        a += m
    lst, ptr, box = _dice(C[0], C[1], C[2], CORE, MARGIN, CAP)
    slot, at, ns = _pack(np.diff(ptr), CAP)
    z = dict(pos=np.empty((ns, CAP, 3), np.float32), refl=np.empty((ns, CAP), np.float32),
             idx=np.empty((ns, CAP), np.int32), cube=np.empty((ns, CAP), np.int32))
    _fill(lst, ptr, box, slot, at, ns, CAP, P, R, C[0], C[1], C[2], l * CORE, sp,
          z['pos'], z['refl'], z['idx'], z['cube'])
    return z


_END = object()      # end-of-stream mark between the background threads


class _Stopped(Exception):
    """Raised in a background thread when the main thread has stopped the pipeline."""


def _put(q, item, stop):
    while True:
        if stop.is_set():
            raise _Stopped()
        try:
            q.put(item, timeout=0.05)
            return
        except queue.Full:
            pass


def _get(q, stop, errs):
    while True:
        if errs:
            raise errs[0]
        if stop.is_set():
            raise _Stopped()
        try:
            return q.get(timeout=0.05)
        except queue.Empty:
            pass


def _start(fn, args, stop, errs):
    """Run fn in a background thread. An error is kept in errs and stops the pipeline."""
    def body():
        try:
            fn(*args)
        except _Stopped:
            pass
        except BaseException as e:
            errs.append(e)
            stop.set()
    t = threading.Thread(target=body, daemon=True)
    t.start()
    return t


def _free(st):
    """Drop points and brightness of a layer. Its keys and hash table stay for the writing."""
    st['P'] = np.empty((0, 3), np.float32)
    st['R'] = np.empty(0, np.float32)
    st['Lb'] = np.empty(0, np.float32)


def _cut(L, layers, spacing, out, stop):
    """Background: slice layers, at most 2 ahead. A layer's points are freed once no later layer needs them."""
    pool = ThreadPoolExecutor(2)
    pending = deque()
    nxt = 0
    try:
        while nxt < len(layers) or pending:
            while nxt < len(layers) and len(pending) < 2:
                pending.append((nxt, pool.submit(_layer_slots, L, layers[nxt], spacing)))
                nxt += 1
            i, fut = pending.popleft()
            z = fut.result()
            if i >= 1:
                _free(L[layers[i - 1]])   # layers[i] has used its margin; no later layer needs layers[i-1]
            _put(out, (layers[i], z, (z['cube'] >= 0).sum(1)), stop)
        _put(out, _END, stop)
    finally:
        pool.shutdown(wait=True)


def _build(slots, base, spacing, cuda):
    """Everything before the network for a list of slots (layer, slot dict, slot number, points used):
    points, cube numbers, radii and core indices. Pinned memory on CUDA."""
    pos_p, refl_p, bid_p, cpos_p, cg_p = [], [], [], [], []
    nb = 0
    nc = 0
    for l, z, s, u in slots:
        run, k = _runs(z['cube'][s, :u])
        bid_p.append(run + nc)
        nc += k
        pos_p.append(z['pos'][s, :u])
        refl_p.append(z['refl'][s, :u])
        idx = z['idx'][s, :u]
        sel = np.flatnonzero(idx >= 0)
        cpos_p.append(sel + nb)
        cg_p.append(base[l] + idx[sel].astype(np.int64))
        nb += u
    arr = dict(pos=np.concatenate(pos_p), refl=np.concatenate(refl_p),
               bid=np.concatenate(bid_p).astype(np.int64), cpos=np.concatenate(cpos_p))
    cg = np.concatenate(cg_p)
    sf = np.zeros(nc, np.float32)
    _radius(arr['pos'], arr['bid'], sf)
    arr['sf'] = np.maximum(sf, 1e-8).astype(np.float32)
    t = {}
    for k, a in arr.items():
        t[k] = torch.from_numpy(np.ascontiguousarray(a))
        if cuda:
            t[k] = t[k].pin_memory()
    return dict(slots=slots, cg=cg, t=t)


def _batch(slot_q, batch_q, base, spacing, state, cuda, stop, errs):
    """Background: put the slots together into batches of state['S'] slots, at most 3 ahead."""
    cur = []
    while True:
        item = _get(slot_q, stop, errs)
        if item is _END:
            break
        l, z, used = item
        cur += [(l, z, s, int(used[s])) for s in range(len(used))]
        while True:
            S = state['S']          # read once: the main thread may halve it
            if len(cur) < S:
                break
            _put(batch_q, _build(cur[:S], base, spacing, cuda), stop)
            cur = cur[S:]
    if cur:
        _put(batch_q, _build(cur, base, spacing, cuda), stop)
    _put(batch_q, _END, stop)


def _forward(model, bt, ctx):
    """Network answers of one built batch, on the device: mean over the rotations, per core point."""
    dev = ctx['device']
    d = {k: v.to(dev, non_blocking=True) for k, v in bt['t'].items()}
    vt = torch.tensor([100.0 * ctx['spacing']], dtype=torch.float32, device=dev)
    acc = torch.zeros(len(d['pos']), dtype=torch.float32, device=dev)
    with torch.inference_mode():
        for th in ctx['angles']:
            p = d['pos']
            if th != 0.0:
                c, s_ = math.cos(th), math.sin(th)
                R = torch.tensor([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device=dev)
                p = d['pos'] @ R.T
            data = types.SimpleNamespace(pos=p, batch=d['bid'], reflectance=d['refl'], sf=d['sf'], voxel_size=vt)
            with torch.amp.autocast(dev.type, enabled=ctx['amp'], dtype=ctx['adt']):
                out = model(data)
            acc.add_(torch.sigmoid(torch.nan_to_num(out.float().reshape(-1))))
        return acc[d['cpos']] / len(ctx['angles'])


def _answers(model, bt, ctx):
    """(batch, answers) pairs for a built batch. On out-of-memory the slots per batch are halved
    and the batch is redone in parts; the smaller size is kept for the rest of the plot."""
    try:
        return [(bt, _forward(model, bt, ctx))]
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        slots = bt['slots']
        if len(slots) <= 1:
            raise RuntimeError('out of memory on the device with one slot per batch: '
                               'use a smaller model or a device with more memory') from None
        new = max(1, len(slots) // 2)
        ctx['state']['S'] = min(ctx['state']['S'], new)
        print(f'  out of memory: slots per batch {len(slots)} -> {new}', flush=True)
        out = []
        for i in range(0, len(slots), new):
            sub = _build(slots[i:i + new], ctx['base'], ctx['spacing'], ctx['cuda'])
            out += _answers(model, sub, ctx)
        return out


def _done(item, G):
    """Wait for one copy back from the device and store its answers."""
    ev, host, cg, _ = item
    ev.synchronize()
    G[cg] = host.numpy()


def _store(bt, vals, G, T, cuda, inflight):
    """Keep the answers. On CUDA the copy back is async, with at most 4 batches in flight.
    The batch is held until its copy is done, because its pinned memory is still in use."""
    cg = bt['cg']
    T[cg] += 1
    if not cuda:
        G[cg] = vals.numpy()
        return
    while inflight and inflight[0][0].query():
        _done(inflight.popleft(), G)
    while len(inflight) >= 4:
        _done(inflight.popleft(), G)
    host = torch.empty(len(vals), dtype=torch.float32, pin_memory=True)
    host.copy_(vals, non_blocking=True)
    ev = torch.cuda.Event()
    ev.record()
    inflight.append((ev, host, cg, bt))


def _is_pred(name):
    low = name.lower()
    return 'prediction' in low or 'pwood' in low


def _write(src, out_path, L, origin, base, G, spacing, is_wood, block, threads):
    """Write every input point with its cell's answer. Returns (skipped, wood points).
    Blocks are read one ahead; lookups and row copies run over the threads; at most 3 blocks wait for the disk."""
    dt = src['dt']
    n = src['n']
    roles = src['roles']
    inv = 1.0 / spacing
    kept = [p for p in src['props'] if not _is_pred(p[0])]
    lines = ['ply', 'format binary_little_endian 1.0'] + src['comments'] + [f'element vertex {n}']
    lines += [f'property {t} {nm}' for nm, t, _ in kept]
    lines += ['property uchar prediction', 'property float pwood', 'end_header']
    hdr = ('\n'.join(lines) + '\n').encode('latin-1')
    segs, dst = [], 0
    for nm, _, _ in kept:
        off, fdt = dt.fields[nm][1], dt.fields[nm][0]
        segs.append((off, dst, fdt.itemsize))
        dst += fdt.itemsize
    segs = np.array(segs, np.int64).reshape(-1, 3)
    outlen = dst + 5
    rb = dt.itemsize
    part = out_path + '.part'
    pool = ThreadPoolExecutor(threads)   # lookups and row copies
    io = ThreadPoolExecutor(1)           # reads one block ahead
    wr = ThreadPoolExecutor(1)           # writes behind
    skipped, wood = 0, 0
    try:
        with open(part, 'wb') as fo:
            fo.write(hdr)
            writes = deque()
            nx = io.submit(src['load'], 0, min(block, n)) if n else None
            for a in range(0, n, block):
                m = min(block, n - a)
                b = nx.result()
                if a + block < n:
                    nx = io.submit(src['load'], a + block, min(block, n - a - block))
                x, y, z = _xyz(b, roles)
                good = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
                gi = None if good.all() else np.flatnonzero(good)
                if gi is not None:
                    skipped += m - len(gi)
                    x, y, z = x[gi], y[gi], z[gi]
                pg = np.zeros(len(x), np.float32)
                if len(x):
                    key, lo, od, c = _cells_block(pool, threads, x, y, z, origin, inv)
                    jobs = [(lo + k, od[c[k]:c[k + 1]]) for k in range(len(c) - 1) if c[k + 1] > c[k]]
                    # each point belongs to one layer, so the jobs write to separate entries of pg
                    miss = sum(pool.map(lambda j: _find(key, L[j[0]]['tab'], L[j[0]]['sh'], L[j[0]]['K'],
                                                        j[1], base[j[0]], G, pg), jobs))
                    if miss:
                        raise RuntimeError('a point has no kept cell; this should not happen')
                if gi is None:
                    pw = pg
                else:
                    pw = np.zeros(m, np.float32)
                    pw[gi] = pg
                pred = (pw >= is_wood).astype(np.uint8)
                wood += int(pred.sum())
                raw = np.empty((m, outlen), np.uint8)
                bv = b.view(np.uint8).reshape(m, rb)
                pb = pw.view(np.uint8).reshape(m, 4)
                e = np.linspace(0, m, threads + 1).astype(np.int64)
                list(pool.map(lambda k: _glue(bv[e[k]:e[k + 1]], segs, raw[e[k]:e[k + 1]],
                                              pred[e[k]:e[k + 1]], pb[e[k]:e[k + 1]]), range(threads)))
                writes.append(wr.submit(fo.write, raw.reshape(-1)))
                while len(writes) > 3:
                    writes.popleft().result()
            while writes:
                writes.popleft().result()
        os.replace(part, out_path)
    except BaseException:
        if os.path.exists(part):
            os.remove(part)
        raise
    finally:
        pool.shutdown()
        io.shutdown()
        wr.shutdown()
    return skipped, wood


def predict_plot(path, out_path, model, device, spacing=0.02, rotations=2, points_per_batch=32768,
                 no_refl=False, is_wood=0.5, threads=None, block=4_000_000, info=None):
    """Predict one plot: read, thin, cut, run the network, write one PLY.
    Cutting, batching and the network run as a pipeline of background threads.
    info: optional function for short messages (e.g. print).
    Returns a dict with points, kept cells, slots, seconds for read, network and write, wood share, skipped, refl."""
    from src.trainer import _resolve_amp_config

    device = torch.device(device)
    threads = max(1, threads or os.cpu_count() or 1)
    if hasattr(model, 'eval'):
        model.eval()
    amp, adt, _ = _resolve_amp_config(device, 'auto')
    cuda = device.type == 'cuda'

    t0 = time.perf_counter()
    src = _source(path, block)
    th = _thin(src, spacing, no_refl, threads, block)
    L = th['L']
    layers = sorted(L)
    base = {}
    total = 0
    for l in layers:
        base[l] = total
        total += L[l]['n']
    G = np.zeros(total, np.float32)
    T = np.zeros(total, np.uint8)
    if info is not None and not th['refl']:
        info('  no reflectance in this plot: the result is based on shape alone')
    t1 = time.perf_counter()

    ctx = dict(device=device, amp=amp, adt=adt, spacing=spacing, base=base, cuda=cuda,
               angles=_angles(rotations), state=dict(S=max(1, points_per_batch // CAP)))
    stop = threading.Event()
    errs = []
    slot_q = queue.Queue(2)     # at most 2 layers ahead
    batch_q = queue.Queue(3)    # at most 3 batches ahead
    ths = [_start(_cut, (L, layers, spacing, slot_q, stop), stop, errs),
           _start(_batch, (slot_q, batch_q, base, spacing, ctx['state'], cuda, stop, errs), stop, errs)]
    inflight = deque()
    nslots = 0
    bar = tqdm(unit='slot', desc='Predict')
    try:
        while True:
            bt = _get(batch_q, stop, errs)
            if bt is _END:
                break
            for part, vals in _answers(model, bt, ctx):
                _store(part, vals, G, T, cuda, inflight)
            nslots += len(bt['slots'])
            bar.update(len(bt['slots']))
        while inflight:
            _done(inflight.popleft(), G)
    finally:
        stop.set()
        for t in ths:
            t.join()
        bar.close()
    if (T != 1).any():
        raise RuntimeError(f'{int((T != 1).sum())} kept cells were not answered exactly once')
    t2 = time.perf_counter()

    skipped, wood = _write(src, out_path, L, th['origin'], base, G, spacing, is_wood, block, threads)
    t3 = time.perf_counter()
    return dict(points=src['n'], kept=total, slots=nslots, read_s=t1 - t0, net_s=t2 - t1,
                write_s=t3 - t2, wood=wood / max(1, src['n']), skipped=skipped, refl=th['refl'])
