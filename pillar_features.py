"""The 26 added features in four pillars, and the code that extracts them from PNG files."""
import hashlib
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "thesis"))
from modules.chunk_parser import chunk_parser, ihdr_values, inflate  # noqa: E402
from modules.idat import scanline_layout  # noqa: E402

PILLARS = {
    # P1 Metadata: resolution, text and EXIF size
    "P1": ["dpi_x", "dpi_y", "phys_aspect_ratio", "text_chunk_count", "text_total_bytes",
           "exif_present", "exif_byte_length"],
    # P2 Sub-pixel: colour differences at edges
    "P2": ["subpixel_rg_edge_corr", "subpixel_gb_edge_corr", "subpixel_chroma_edge_mean",
           "subpixel_chroma_edge_p95", "subpixel_horiz_vert_edge_ratio", "subpixel_edge_density"],
    # P3 IDAT + zlib: entropy and zlib header bytes
    "P3": ["zlib_cmf", "zlib_flg", "zlib_fcheck", "idat_stream_entropy_bits",
           "idat_raw_entropy_bits", "idat_entropy_gap", "idat_chunk_entropy_mean",
           "idat_chunk_entropy_std", "idat_chunk_entropy_min", "idat_chunk_entropy_max"],
    # P4 Post-IEND: bytes after the end of the PNG
    "P4": ["after_iend_bytes_p4", "has_after_iend_bytes", "after_iend_entropy_bits"],
}


def entropy(data):
    """Shannon entropy in bits per byte (0 to 8)."""
    if not data:
        return 0.0
    counts = np.bincount(np.frombuffer(data, np.uint8), minlength=256)
    p = counts[counts > 0] / len(data)
    return float(-(p * np.log2(p)).sum())


def correlation(a, b):
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def pillar1(chunks):
    row = {"dpi_x": None, "dpi_y": None, "phys_aspect_ratio": None}
    text_count = text_bytes = exif_bytes = 0
    for name, _, payload in chunks:
        if name == "pHYs":
            x, y, unit = struct.unpack(">IIB", payload)
            row["phys_aspect_ratio"] = x / y if y else None
            if unit == 1:  # pixels per metre -> dots per inch
                row["dpi_x"], row["dpi_y"] = round(x * 0.0254, 4), round(y * 0.0254, 4)
        elif name == "eXIf":
            exif_bytes += len(payload)
        elif name in ("tEXt", "zTXt", "iTXt"):
            text_count += 1
            text_bytes += len(payload)
    return row | {"text_chunk_count": text_count, "text_total_bytes": text_bytes,
                  "exif_present": int(exif_bytes > 0), "exif_byte_length": exif_bytes}


def pillar2(path):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gy, gx = np.gradient((r + g + b) / 3.0)
    edges = np.hypot(gx, gy) > 0.05
    dr, dg, db = (np.abs(np.diff(c, axis=1))[edges[:, :-1]] for c in (r, g, b))
    spread = np.std(rgb, axis=2)[edges]
    return {
        "subpixel_rg_edge_corr": correlation(dr, dg),
        "subpixel_gb_edge_corr": correlation(dg, db),
        "subpixel_chroma_edge_mean": float(spread.mean()) if spread.size else 0.0,
        "subpixel_chroma_edge_p95": float(np.percentile(spread, 95)) if spread.size else 0.0,
        "subpixel_horiz_vert_edge_ratio": float(np.abs(gx).mean() / (np.abs(gy).mean() + 1e-8)),
        "subpixel_edge_density": float(edges.mean()),
    }


def pillar3(chunks):
    payloads = [payload for name, _, payload in chunks if name == "IDAT"]
    stream = b"".join(payloads)
    expected = sum(rows * (size + 1) for rows, size in scanline_layout(ihdr_values(chunks)))
    stream_bits, raw_bits = entropy(stream), entropy(inflate(stream, expected))
    per_chunk = [entropy(p) for p in payloads]
    return {
        "zlib_cmf": stream[0], "zlib_flg": stream[1], "zlib_fcheck": stream[1] & 31,
        "idat_stream_entropy_bits": stream_bits, "idat_raw_entropy_bits": raw_bits,
        "idat_entropy_gap": stream_bits - raw_bits,
        "idat_chunk_entropy_mean": np.mean(per_chunk), "idat_chunk_entropy_std": np.std(per_chunk),
        "idat_chunk_entropy_min": min(per_chunk), "idat_chunk_entropy_max": max(per_chunk),
    }


def pillar4(chunks, data):
    end = 8 + sum(12 + length for _, length, _ in chunks)
    trailing = data[end:]
    return {"after_iend_bytes_p4": len(trailing), "has_after_iend_bytes": int(len(trailing) > 0),
            "after_iend_entropy_bits": entropy(trailing)}


def extract_all(table, image_dir):
    """Recompute the 26 features from the PNG files and return an updated table."""
    rows = []
    for number, row in enumerate(table.itertuples(), 1):
        path = Path(image_dir) / row.filename
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row.file_sha256:
            raise ValueError(f"{row.filename} differs from the file used in the thesis table")
        chunks = chunk_parser(data)
        rows.append({"filename": row.filename} | pillar1(chunks) | pillar2(path)
                    | pillar3(chunks) | pillar4(chunks, data))
        print(f"\r  {number}/{len(table)} images", end="", flush=True)
    print()
    old = table.drop(columns=sum(PILLARS.values(), []))
    return old.merge(pd.DataFrame(rows), on="filename", validate="one_to_one")
