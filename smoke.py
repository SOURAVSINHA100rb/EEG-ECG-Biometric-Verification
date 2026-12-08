"""Generate artificial synchronized recordings and verify the experiment outputs."""
import json
import tempfile
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pipeline import Encoder, recordings


def check_average_referenced_eeg():
    # Two spatially distinct, unit-trace covariances with a common null direction.
    directions = np.array([[1., -1., 0.], [1., 0., -1.]]) / np.sqrt(2)
    cov = .95 * directions[:, :, None] * directions[:, None, :] + .05 * np.eye(3) / 3
    values, vectors = np.linalg.eigh(cov)
    log_cov = (vectors * np.log(values[:, None, :])) @ vectors.transpose(0, 2, 1)
    torch.manual_seed(1)
    with torch.no_grad():
        eeg, _, _ = Encoder(3)(torch.tensor(log_cov, dtype=torch.float32), torch.zeros(2, 1, 256))
    assert not torch.allclose(eeg[0], eeg[1], atol=1e-5)


if __name__ == '__main__':
    check_average_referenced_eeg()
    rng = np.random.default_rng(123)
    frames = []
    t = np.arange(512) / 128
    for subject in range(9):
        for session in range(2):
            noise = rng.normal(0, .2, (3, len(t)))
            signal = np.sin(2*np.pi*(6 + subject)*t)
            frames.append(pd.DataFrame(dict(subject_id=subject, session_id=session, time_s=t,
                                            eeg_a=signal + noise[0], eeg_b=subject*signal/8 + noise[1],
                                            ecg=np.sin(2*np.pi*(1 + subject*.1)*t) + noise[2])))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'artificial.csv'
        pd.concat(frames).to_csv(path, index=False)
        out = Path('runs/artificial-smoke')
        subprocess.run([sys.executable, str(Path(__file__).with_name('pipeline.py')), str(path),
                        '--out', str(out), '--rate', '128', '--epochs', '2'], check=True)
        plan = pd.read_csv(out/'sessions.csv')
        assert not plan.duplicated(['subject_id', 'session_id']).any()
        assert plan.groupby('subject_id').cohort.nunique().eq(1).all()
        for _, group in plan[plan.cohort != 'training'].groupby('subject_id'):
            assert set(group.role) == {'enrollment', 'probe'}
        invalid = Path(folder)/'invalid.csv'
        frames[0].drop(index=100).to_csv(invalid, index=False)
        try:
            recordings(invalid, 128)
        except ValueError as exc:
            assert 'timestamps' in str(exc)
        else:
            raise AssertionError('Accepted a recording with a dropped sample')
        result = json.loads((out/'report.json').read_text())
        assert len(set(result['train'] + result['calibration'] + result['test'])) == 9
        assert result['genuine'] == result['impostor'] == 4
        for method in ('attention', 'llr'):
            assert all(0 <= result[method][m] <= 1 for m in ('auc', 'eer', 'far', 'frr'))
        print('Artificial waveform smoke test passed')
