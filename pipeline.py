"""Offline paired waveform verification experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn
from torch.nn import functional as F


def recordings(path, rate):
    df = pd.read_csv(path, dtype={'subject_id': str, 'session_id': str})
    eeg = sorted(c for c in df if c.startswith('eeg_'))
    if len(eeg) < 2 or not {'subject_id', 'session_id', 'time_s', 'ecg'} <= set(df):
        raise ValueError('Expected subject_id, session_id, time_s, ecg and multiple eeg_* columns')
    if df.empty or df.isna().any().any() or rate <= 80:
        raise ValueError('Empty input, missing data or sampling rate too low for 40 Hz passband')
    features, waves, keys = [], [], []
    for key, group in df.groupby(['subject_id', 'session_id']):
        group = group.sort_values('time_s')
        raw = group[eeg + ['ecg']].to_numpy(dtype=float, copy=True)
        if (len(raw) < 2 * rate or not np.isfinite(raw).all()
                or not np.allclose(np.diff(group.time_s), 1 / rate, rtol=.01)):
            raise ValueError(f'Invalid duration, samples or timestamps for {key}')
        for channels, low in [(slice(None, -1), 1.), (slice(-1, None), .5)]:
            filt = butter(4, [low, 40], fs=rate, btype='bandpass', output='sos')
            raw[:, channels] = sosfiltfilt(filt, raw[:, channels], axis=0)
        for start in range(0, len(raw) - 2 * rate + 1, 2 * rate):
            window = raw[start:start + 2 * rate]
            cov = np.cov(window[:, :-1].T)
            cov /= max(np.trace(cov), 1e-30)
            vals, vec = np.linalg.eigh(.95 * cov + .05 * np.eye(len(eeg)) / len(eeg))
            log_cov = (vec * np.log(vals)) @ vec.T
            features.append(log_cov)
            ecg = window[:, -1]
            waves.append((ecg - ecg.mean()) / max(ecg.std(), 1e-12))
            keys.append(key)
    return (torch.tensor(np.array(features), dtype=torch.float32),
            torch.tensor(np.array(waves), dtype=torch.float32)[:, None], np.array(keys), eeg)


class Encoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.spatial = nn.Linear(channels, 32)
        self.leads = nn.Parameter(torch.randn(channels, 32) * .02)
        self.stem = nn.Conv1d(1, 32, 7, stride=2, padding=3)
        self.scales = nn.ModuleList(nn.Conv1d(32, 32, k, padding=k//2) for k in (3, 9, 17))
        self.attend = nn.MultiheadAttention(32, 4, batch_first=True)
        self.project = nn.Linear(64, 32)

    def forward(self, eeg, ecg):
        # With common-average referencing, log-covariance row means are constant.
        # Transform each lead nonlinearly before pooling to retain spatial variation.
        a = F.gelu(self.spatial(eeg) + self.leads)
        h = F.gelu(self.stem(ecg))
        h = F.gelu(h + sum(layer(h) for layer in self.scales))
        b = F.adaptive_avg_pool1d(h, 8).transpose(1, 2)
        context, _ = self.attend(a, b, b, need_weights=False)
        fused = self.project(torch.cat([(a + context).mean(1), b.mean(1)], dim=1))
        return [F.normalize(x) for x in (a.mean(1), b.mean(1), fused)]


def arcface(embedding, weights, labels):
    cosine = (embedding @ F.normalize(weights).T).clamp(-.999999, .999999)
    target = cosine.gather(1, labels[:, None])
    angle = target.acos() + .3
    margin = torch.where(angle < np.pi, angle.cos(), target - .3 * np.sin(.3))
    return F.cross_entropy(24 * cosine.scatter(1, labels[:, None], margin), labels)


def session_plan(keys, train, dev, test):
    rows = []
    for cohort, subjects in [('training', train), ('calibration', dev), ('test', test)]:
        for identity in subjects:
            sessions, counts = np.unique(keys[keys[:, 0] == identity, 1], return_counts=True)
            if len(sessions) < 2:
                raise ValueError(f'{identity} needs two distinct acquisition sessions')
            for i, (session, count) in enumerate(zip(sessions, counts)):
                role = 'training' if cohort == 'training' else ('enrollment' if i == 0 else 'probe')
                rows.append(dict(subject_id=identity, session_id=session, cohort=cohort,
                                 role=role, windows=int(count)))
    return pd.DataFrame(rows)


def trials(keys, plan, embeddings):
    templates, probes = {}, []
    for row in plan.itertuples():
        selected = (keys[:, 0] == row.subject_id) & (keys[:, 1] == row.session_id)
        if row.role == 'enrollment':
            templates[row.subject_id] = [F.normalize(e[selected].mean(0), dim=0) for e in embeddings]
        else:
            probes.extend(np.flatnonzero(selected))
    scores, genuine = [], []
    for i in probes:
        for identity, template in templates.items():
            genuine.append(keys[i, 0] == identity)
            scores.append([float(e[i] @ t) for e, t in zip(embeddings, template)])
    return np.array(scores), np.array(genuine)


def operating_point(labels, scores):
    far, tar, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    i = 1 + np.argmin(abs(far[1:] + tar[1:] - 1))
    return thresholds[i], (far[i] + 1 - tar[i]) / 2


def experiment(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    eeg, ecg, keys, channels = recordings(args.csv, args.rate)
    identities = np.random.default_rng(args.seed).permutation(np.unique(keys[:, 0]))
    if len(identities) < 6 or args.epochs < 1:
        raise ValueError('Need six or more subjects and at least one epoch')
    size = max(2, len(identities) // 5)
    dev, test, train = np.split(identities, [size, 2 * size])
    plan = session_plan(keys, train, dev, test)
    model = Encoder(len(channels))
    heads = nn.ParameterList(nn.Parameter(torch.randn(len(train), 32)) for _ in range(3))
    opt = torch.optim.AdamW([*model.parameters(), *heads.parameters()], lr=.001)
    indices = torch.tensor(np.flatnonzero(np.isin(keys[:, 0], train)))
    mapping = {s: i for i, s in enumerate(train)}
    labels = torch.tensor([mapping.get(s, -1) for s in keys[:, 0]])
    for _ in range(args.epochs):
        for idx in indices[torch.randperm(len(indices))].split(32):
            outputs = model(eeg[idx], ecg[idx])
            loss = sum(arcface(e, w, labels[idx]) for e, w in zip(outputs, heads))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        batches = [model(a, b) for a, b in zip(eeg.split(64), ecg.split(64))]
        embeddings = [torch.cat(parts) for parts in zip(*batches)]
    ds, dy = trials(keys, plan[plan.cohort == 'calibration'], embeddings)
    ts, ty = trials(keys, plan[plan.cohort == 'test'], embeddings)
    lr = LogisticRegression(class_weight='balanced').fit(ds[:, :2], dy)
    report = dict(source=str(args.csv), seed=args.seed, rate=args.rate, epochs=args.epochs,
                  train=train.tolist(), calibration=dev.tolist(), test=test.tolist(),
                  genuine=int(ty.sum()), impostor=int((~ty).sum()))
    for method, calib, scores in [('attention', ds[:, 2], ts[:, 2]),
                                  ('llr', lr.decision_function(ds[:, :2]), lr.decision_function(ts[:, :2]))]:
        threshold, _ = operating_point(dy, calib)
        report[method] = dict(threshold=threshold, auc=roc_auc_score(ty, scores),
                              eer=operating_point(ty, scores)[1],
                              far=(scores[~ty] >= threshold).mean(), frr=(scores[ty] < threshold).mean())
    args.out.mkdir(parents=True, exist_ok=True)
    plan.to_csv(args.out/'sessions.csv', index=False)
    torch.save(dict(encoder=model.state_dict(), channels=channels, heads=heads.state_dict(),
                    lr_coef=lr.coef_.tolist(), lr_intercept=lr.intercept_.tolist()), args.out/'model.pt')
    (args.out/'report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--rate', required=True, type=int)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    experiment(parser.parse_args())
