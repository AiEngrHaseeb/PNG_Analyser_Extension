from collections import Counter
import math
import numpy as np
from .chunk_parser import ihdr_values, inflate, MAX_DECOMPRESSED_BYTES
ADAM7 = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
]

# calculate row sizes for normal and Adam7 images
def scanline_layout(header):
    w, h = (header['width'], header['height'])
    bpp = {
        0: 1,
        2: 3,
        3: 1,
        4: 2,
        6: 4,
    }[header['png_color_type']] * header['bit_depth']
    if header['interlace']:
        passes = ADAM7
    else:
        passes = [(0, 0, 1, 1)]
    layout = []
    for x, y, dx, dy in passes:
        pw = max(0, (w - x + dx - 1) // dx)
        ph = max(0, (h - y + dy - 1) // dy)
        if pw and ph:
            layout.append((ph, (pw * bpp + 7) // 8))
    return layout

# read IDAT sizes, compression settings and scanline filters
def analyse_idat(chunks):
    payloads = [p for n, _, p in chunks if n == 'IDAT']
    lengths = [len(p) for p in payloads]
    if not lengths or not sum(lengths):
        raise ValueError('Missing/empty IDAT data stream')
    h = ihdr_values(chunks)
    layout = scanline_layout(h)
    expected = sum((rows * (nbytes + 1) for rows, nbytes in layout))
    if expected > MAX_DECOMPRESSED_BYTES:
        raise ValueError('Expected scanline stream exceeds configured limit')
    stream = b''.join(payloads)
    if len(stream) < 2:
        raise ValueError('Truncated zlib header')
    cmf, flg = stream[:2]
    if cmf & 15 != 8 or cmf >> 4 > 7 or ((cmf << 8) + flg) % 31 or flg & 32:
        raise ValueError('Invalid PNG zlib header')
    raw = inflate(stream, expected)
    if len(raw) != expected:
        raise ValueError(f'Scanline size mismatch: expected {expected}, received {len(raw)}')
    filters = []
    transitions = 0
    adjacency = 0
    pos = 0
    for rows, nbytes in layout:
        sequence = []
        for _ in range(rows):
            f = raw[pos]
            if f > 4:
                raise ValueError(f'Invalid scanline filter {f}')
            sequence.append(f)
            pos += nbytes + 1
        filters.extend(sequence)
        transitions += sum((a != b for a, b in zip(sequence, sequence[1:])))
        adjacency += max(0, len(sequence) - 1)
    counts = Counter(filters)
    frequencies = [counts[i] / len(filters) for i in range(5)]
    size_counts = Counter(lengths)
    mode_size = min(size_counts, key=lambda x: (-size_counts[x], x))
    result = {
        'Total IDAT chunks': len(lengths),
        'Total Bytes': sum(lengths),
        'Average size': float(np.mean(lengths)),
        'Max': max(lengths),
        'Min': min(lengths),
        'last idat smaller?': bool(lengths[-1] < lengths[-2]) if len(lengths) > 1 else None,
        'idat_median_size': float(np.median(lengths)),
        'idat_size_cv': float(np.std(lengths) / np.mean(lengths)),
        'idat_mode_size': mode_size,
        'idat_mode_fraction': size_counts[mode_size] / len(lengths),
        'idat_last_previous_ratio': lengths[-1] / lengths[-2] if len(lengths) > 1 and lengths[-2] else None,
        'idat_compressed_raw_ratio': sum(lengths) / expected,
        'scanline_raw_bytes': expected,
        'filter_scanlines': len(filters),
        'filter_transition_rate': transitions / adjacency if adjacency else 0.0,
        'filter_entropy_bits': -sum((p * math.log2(p) for p in frequencies if p)),
        'zlib_window_bits': (cmf >> 4) + 8,
        'zlib_flevel': flg >> 6,
        **h,
    }
    result.update({f'filter_{i}_fraction': p for i, p in enumerate(frequencies)})
    return result
