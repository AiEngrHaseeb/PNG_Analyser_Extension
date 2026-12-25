import hashlib
import json
import struct
from .chunk_parser import inflate
CHRM_NAMES = ['white_x', 'white_y', 'red_x', 'red_y', 'green_x', 'green_y', 'blue_x', 'blue_y']
NUMERIC_FIELDS = ['pHYs_x', 'pHYs_y', 'phys_unit_code', 'gamma', 'srgb_intent'] + ['chrm_' + n for n in CHRM_NAMES] + [
    'icc_profile_size',
    'icc_version_major',
    'icc_version_minor',
    'icc_rendering_intent',
    'icc_illuminant_x',
    'icc_illuminant_y',
    'icc_illuminant_z',
]
CATEGORICAL_FIELDS = [
    'icc_profile_name',
    'icc_description',
    'icc_cmm',
    'icc_device_class',
    'icc_color_space',
    'icc_pcs',
    'icc_primary_platform',
    'icc_device_manufacturer',
    'icc_device_model',
    'icc_creator',
    'png_software',
]

# decode a four-byte ICC field
def _sig(data):
    return data.decode('latin-1').strip('\x00 ') or None

# read the description from an ICC tag
def _icc_description(block):
    if len(block) < 12:
        raise ValueError('Truncated ICC description tag')
    if block[:4] == b'desc':
        n = struct.unpack_from('>I', block, 8)[0]
        if 12 + n > len(block):
            raise ValueError('Truncated ICC desc text')
        return block[12:12 + n].rstrip(b'\x00').decode('latin-1')
    if block[:4] == b'mluc':
        if len(block) < 16:
            raise ValueError('Truncated ICC mluc')
        count, size = struct.unpack_from('>II', block, 8)
        if size < 12 or 16 + count * size > len(block):
            raise ValueError('Invalid ICC mluc records')
        values = []
        for i in range(count):
            start = 16 + i * size
            lang = block[start:start + 2]
            n, offset = struct.unpack_from('>II', block, start + 4)
            if n % 2 or offset + n > len(block):
                raise ValueError('Invalid ICC mluc text bounds')
            values.append((lang, block[offset:offset + n].decode('utf-16-be').rstrip('\x00')))
        return next((v for lang, v in values if lang == b'en'), values[0][1] if values else None)
    return None

# read ICC header values and description tags
def parse_icc(profile):
    if len(profile) < 132 or profile[36:40] != b'acsp':
        raise ValueError('Invalid ICC profile header')
    size = struct.unpack_from('>I', profile)[0]
    if size != len(profile):
        raise ValueError('ICC declared size differs from payload size')
    result = {
        'icc_profile_size': size,
        'icc_version_major': profile[8],
        'icc_version_minor': profile[9] >> 4,
        'icc_rendering_intent': struct.unpack_from('>I', profile, 64)[0],
        'icc_profile_sha256': hashlib.sha256(profile).hexdigest(),
    }
    for key, offset in [
        ('cmm', 4),
        ('device_class', 12),
        ('color_space', 16),
        ('pcs', 20),
        ('primary_platform', 40),
        ('device_manufacturer', 48),
        ('device_model', 52),
        ('creator', 80),
    ]:
        result['icc_' + key] = _sig(profile[offset:offset + 4])
    for key, offset in zip(['x', 'y', 'z'], [68, 72, 76]):
        result['icc_illuminant_' + key] = struct.unpack_from('>i', profile, offset)[0] / 65536
    count = struct.unpack_from('>I', profile, 128)[0]
    if 132 + 12 * count > size:
        raise ValueError('Truncated ICC tag table')
    for i in range(count):
        at = 132 + 12 * i
        tag = profile[at:at + 4]
        offset, n = struct.unpack_from('>II', profile, at + 4)
        if offset + n > size or offset < 132 + 12 * count:
            raise ValueError('Invalid ICC tag bounds')
        if tag == b'desc':
            result['icc_description'] = _icc_description(profile[offset:offset + n])
    return result

# decode a PNG text chunk
def _text_chunk(name, payload):
    key, rest = payload.split(b'\x00', 1)
    if not 1 <= len(key) <= 79:
        raise ValueError('Invalid PNG text keyword')
    key = key.decode('latin-1')
    if name == 'tEXt':
        return (key, rest.decode('latin-1'))
    if name == 'zTXt':
        if not rest or rest[0] != 0:
            raise ValueError('Unsupported zTXt compression method')
        return (key, inflate(rest[1:], 16 * 1024 * 1024).decode('latin-1'))
    if len(rest) < 2 or rest[0] not in (0, 1) or rest[1] != 0:
        raise ValueError('Invalid iTXt compression fields')
    compressed = rest[0]
    lang, translated, text = rest[2:].split(b'\x00', 2)
    lang.decode('ascii')
    translated.decode('utf-8')
    return (key, (inflate(text, 16 * 1024 * 1024) if compressed else text).decode('utf-8'))

# read PNG metadata and record decoding errors
def analyse_chunk_metadate(chunks, data):
    result = {k: None for k in NUMERIC_FIELDS + CATEGORICAL_FIELDS}
    text_entries = []
    errors = []
    for name, _, payload in chunks:
        try:
            if name == 'pHYs':
                x, y, unit = struct.unpack('>IIB', payload)
                if unit not in (0, 1):
                    raise ValueError('Invalid pHYs unit')
                result.update(pHYs_x=x, pHYs_y=y, phys_unit_code=unit, pHYs_unit='meter' if unit else 'unknown')
            elif name == 'gAMA':
                gamma = struct.unpack('>I', payload)[0]
                if gamma == 0:
                    raise ValueError('Zero PNG gamma')
                result['gamma'] = gamma / 100000
            elif name == 'sRGB':
                if len(payload) != 1 or payload[0] > 3:
                    raise ValueError('Invalid sRGB intent')
                result['srgb_intent'] = payload[0]
            elif name == 'cHRM':
                result.update({'chrm_' + k: v / 100000 for k, v in zip(CHRM_NAMES, struct.unpack('>8I', payload))})
            elif name == 'iCCP':
                profile_name, rest = payload.split(b'\x00', 1)
                if not 1 <= len(profile_name) <= 79 or not rest or rest[0] != 0:
                    raise ValueError('Invalid iCCP header')
                parsed = parse_icc(inflate(rest[1:], 16 * 1024 * 1024))
                result.update(parsed)
                result['icc_profile_name'] = profile_name.decode('latin-1')
            elif name in {'tEXt', 'zTXt', 'iTXt'}:
                key, value = _text_chunk(name, payload)
                text_entries.append({
                    'chunk': name,
                    'keyword': key,
                    'value': value,
                })
                if key.strip().casefold() == 'software':
                    result['png_software'] = value.strip() or None
        except (ValueError, UnicodeError, struct.error) as exc:
            errors.append(f'{name}: {exc}')
        except Exception as exc:
            import zlib
            if isinstance(exc, zlib.error):
                errors.append(f'{name}: {exc}')
            else:
                raise
    boundary = 8 + sum((12 + n for _, n, _ in chunks))
    result['after_iend_bytes'] = len(data) - boundary
    result['png_text_audit_json'] = json.dumps(text_entries, ensure_ascii=False)
    result['metadata_errors'] = json.dumps(errors)
    return result
analyse_chunk_metadata = analyse_chunk_metadate
