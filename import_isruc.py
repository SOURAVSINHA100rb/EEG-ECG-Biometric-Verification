"""Import a fixed pair of two-minute PSG excerpts per ISRUC-Sleep II participant."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

BASE = 'https://data.nemar.org/nm000111/v1.0.1'
EEG = ['F3-M2', 'C3-M2', 'O1-M2', 'F4-M1', 'C4-M1', 'O2-M1']
START, DURATION, RATE = 1800, 120, 200


def get_range(url, start, length):
    end = start + length - 1
    request = Request(url, headers={'Range': f'bytes={start}-{end}'})
    with urlopen(request, timeout=60) as response:
        if (response.status != 206 or
                not response.headers.get('Content-Range', '').startswith(f'bytes {start}-{end}/')):
            raise ValueError(f'Unexpected byte range for {url}')
        data = response.read(length)
    if len(data) != length:
        raise ValueError(f'Incomplete response for {url}')
    return data


def excerpt(subject, session):
    url = f'{BASE}/{subject}/{session}/eeg/{subject}_{session}_task-sleep_eeg.edf'
    prefix = get_range(url, 0, 8192)
    count = int(prefix[252:256])
    header_size = int(prefix[184:192])
    record_seconds = float(prefix[244:252])
    if header_size != 256 * (count + 1) or header_size > len(prefix) or record_seconds != 2:
        raise ValueError(f'Unexpected EDF layout in {url}')
    if int(prefix[236:244]) * record_seconds < START + DURATION:
        raise ValueError(f'Recording too short in {url}')
    fields = []
    offset = 256
    for width in (16, 80, 8, 8, 8, 8, 8, 80, 8):
        fields.append([prefix[i:i+width].decode('latin1').strip()
                       for i in range(offset, offset + count * width, width)])
        offset += count * width
    labels, sensors, units, pmin, pmax, dmin, dmax, _, lengths = fields
    canonical = [s.replace('-A1', '-M1').replace('-A2', '-M2') for s in labels]
    indices = [canonical.index(name) for name in EEG]
    ecg, = [i for i, sensor in enumerate(sensors) if sensor == 'EKG_Channel']
    indices.append(ecg)
    lengths = np.array(lengths, dtype=int)
    if (any(lengths[i] != RATE * record_seconds or units[i] != 'uV' for i in indices)
            or any(sensors[i] not in ('EEG_Channel', 'EEG2_Channel') for i in indices[:-1])):
        raise ValueError(f'Unexpected channel configuration in {url}')
    record_bytes = int(2 * sum(lengths))
    start = header_size + int(START / record_seconds) * record_bytes
    payload = get_range(url, start, int(DURATION / record_seconds) * record_bytes)
    records = np.frombuffer(payload, dtype='<i2').reshape(-1, record_bytes // 2)
    offsets = np.r_[0, lengths.cumsum()]
    samples = {}
    for column, i in zip([f'eeg_{lead}' for lead in EEG] + ['ecg'], indices):
        values = records[:, offsets[i]:offsets[i+1]].flatten().astype(float)
        scale = (float(pmax[i]) - float(pmin[i])) / (float(dmax[i]) - float(dmin[i]))
        samples[column] = (values - float(dmin[i])) * scale + float(pmin[i])
    frame = pd.DataFrame(dict(subject_id=subject, session_id=session,
                              time_s=START + np.arange(DURATION * RATE) / RATE, **samples))
    metadata = dict(url=url, subject_id=subject, session_id=session,
                    date=datetime.strptime(prefix[168:176].decode(), '%d.%m.%y').date().isoformat(),
                    rate_hz=RATE, start_s=START, duration_s=DURATION,
                    eeg_labels=[labels[i] for i in indices[:-1]], ecg_label=labels[ecg],
                    ecg_transducer=sensors[ecg], unit='uV', data_byte_offset=start,
                    data_byte_length=len(payload), data_sha256=hashlib.sha256(payload).hexdigest(),
                    header_sha256=hashlib.sha256(prefix[:header_size]).hexdigest())
    return frame, metadata


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    with TemporaryDirectory(dir=out) as tmp:
        csv = Path(tmp) / 'paired.csv.gz'
        for number in range(1, 9):
            subject = f'sub-II{number:03}'
            dates = set()
            for session in ('ses-1', 'ses-2'):
                frame, meta = excerpt(subject, session)
                if meta['date'] in dates:
                    raise ValueError(f'Repeated acquisition date for {subject}')
                dates.add(meta['date'])
                frame.to_csv(csv, index=False, header=not manifest, mode='a', float_format='%.9g',
                             compression={'method': 'gzip', 'mtime': 0, 'compresslevel': 3})
                manifest.append(meta)
        metadata = Path(tmp) / 'manifest.json'
        metadata.write_text(json.dumps(manifest, indent=2) + '\n')
        csv.replace(out / csv.name)
        metadata.replace(out / metadata.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('data/isruc-ii'))
    main(parser.parse_args().out)
