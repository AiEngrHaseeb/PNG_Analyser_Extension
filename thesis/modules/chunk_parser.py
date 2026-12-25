import struct
import zlib
SIGNATURE = b'\x89PNG\r\n\x1a\n'
MAX_FILE_BYTES = 512 * 1024 * 1024
MAX_DECOMPRESSED_BYTES = 512 * 1024 * 1024

# decompress zlib data with a size limit
def inflate(data, limit=MAX_DECOMPRESSED_BYTES):
    obj = zlib.decompressobj()
    out = obj.decompress(data, limit + 1)
    if len(out) > limit or obj.unconsumed_tail:
        raise ValueError('Decompressed data exceeds configured limit')
    if not obj.eof or obj.unused_data:
        raise ValueError('Incomplete zlib stream or trailing compressed-stream bytes')
    return out

# read the PNG chunks and check their lengths, order and CRCs
def chunk_parser(data, validate_crc=True):
    if len(data) > MAX_FILE_BYTES:
        raise ValueError('PNG exceeds configured file-size limit')
    if not data.startswith(SIGNATURE):
        raise ValueError('Invalid PNG signature')
    chunks, offset = ([], 8)
    idat_finished, saw_idat = (False, False)
    while offset < len(data):
        if len(data) - offset < 12:
            raise ValueError(f'Truncated chunk header at {offset}')
        length = struct.unpack_from('>I', data, offset)[0]
        tag = data[offset + 4:offset + 8]
        end = offset + 12 + length
        if length > 2 ** 31 - 1 or end > len(data):
            raise ValueError(f'Truncated/invalid chunk at {offset}')
        if any((not (65 <= b <= 90 or 97 <= b <= 122) for b in tag)) or tag[2] & 32:
            raise ValueError(f'Invalid chunk type at {offset}')
        name = tag.decode('ascii')
        payload = data[offset + 8:end - 4]
        if validate_crc and zlib.crc32(tag + payload) & 4294967295 != struct.unpack_from('>I', data, end - 4)[0]:
            raise ValueError(f'CRC mismatch in {name} at {offset}')
        if not chunks and (name != 'IHDR' or length != 13):
            raise ValueError('IHDR must be first and 13 bytes long')
        if chunks and name == 'IHDR':
            raise ValueError('Duplicate IHDR')
        if name in {'acTL', 'fcTL', 'fdAT'}:
            raise ValueError('Animated PNG is outside this static screenshot pipeline')
        if not tag[0] & 32 and name not in {'IHDR', 'PLTE', 'IDAT', 'IEND'}:
            raise ValueError(f'Unknown critical chunk {name}')
        if name == 'IDAT':
            if idat_finished:
                raise ValueError('Nonconsecutive IDAT chunks')
            saw_idat = True
        elif saw_idat:
            idat_finished = True
        chunks.append((name, length, payload))
        if name == 'IEND':
            if length != 0 or not saw_idat:
                raise ValueError('Invalid IEND or missing IDAT')
            return chunks
        offset = end
    raise ValueError('Missing IEND')

# read the image settings from IHDR
def ihdr_values(chunks):
    if not chunks or chunks[0][0] != 'IHDR' or len(chunks[0][2]) != 13:
        raise ValueError('Missing valid IHDR')
    width, height, depth, color, compression, filter_method, interlace = struct.unpack('>IIBBBBB', chunks[0][2])
    valid = {
        0: {1, 2, 4, 8, 16},
        2: {8, 16},
        3: {1, 2, 4, 8},
        4: {8, 16},
        6: {8, 16},
    }
    if not (0 < width < 2 ** 31 and 0 < height < 2 ** 31):
        raise ValueError('Invalid PNG dimensions')
    if depth not in valid.get(color, set()) or compression != 0 or filter_method != 0 or (interlace not in (0, 1)):
        raise ValueError('Unsupported or invalid IHDR fields')
    return dict(
        width=width,
        height=height,
        bit_depth=depth,
        png_color_type=color,
        png_compression_method=compression,
        png_filter_method=filter_method,
        interlace=interlace,
    )
