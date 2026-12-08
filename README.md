# Cross-session EEG and ECG biometric verification

This research pipeline tests whether a person enrolled on one night can be verified from EEG and ECG recorded on another. It compares feature fusion through cross-modal attention with score fusion through a calibrated likelihood ratio.

The reference experiment uses **eight participants across sixteen nights**. At the thresholds selected on calibration subjects, score fusion rejected 26 of 120 genuine test trials and attention rejected 46. Both accepted zero of 120 impostor trials. The test cohort contained two people.

[Quick start](#quick-start) · [Repository layout](#repository-layout) · [Reproduce the experiment](#reproduce-the-measured-two-night-experiment) · [Custom recordings](#run-on-your-own-paired-recordings) · [Troubleshooting](#troubleshooting)

## How verification works

```mermaid
flowchart TD
    A["Synchronized EEG and ECG samples"] --> B["Filter each recording and form 2-second windows"]
    B --> C["Partition whole subjects into training, calibration and test cohorts"]
    C --> D["EEG spatial log-covariance encoder"]
    C --> E["ECG multi-scale residual CNN"]
    D --> F["Cross-modal attention embedding"]
    E --> F
    D --> G["EEG and ECG cosine scores"]
    E --> G
    F --> H["Fused cosine score"]
    G --> I["Log likelihood ratio fitted on calibration trials"]
    H --> J["Apply method-specific calibration thresholds"]
    I --> J
    J --> K["Evaluate held-out subjects across nights"]
```

Training uses ArcFace on all three embeddings. During verification, each cosine score compares a probe window to an enrollment template built from a separate session.

## Quick start

The following commands use Git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and a POSIX shell on Linux. They create an isolated Python 3.12 environment with CPU PyTorch. Internet access is required for installation and the first waveform download. The smoke test and training run locally on CPU.

```sh
git clone https://github.com/SOURAVSINHA100rb/EEG-ECG-Biometric-Verification.git
cd EEG-ECG-Biometric-Verification
uv venv --python 3.12 .venv
uv pip install --torch-backend cpu -r requirements.txt
. .venv/bin/activate
python smoke.py
```

Run the remaining commands from this directory with the environment active. A successful smoke test prints `Artificial waveform smoke test passed` and writes its outputs to `runs/artificial-smoke/`. It generates its own input and checks subject separation, session roles, trial counts and rejection of a recording with a missing sample.

## Repository layout

```text
README.md                       Setup, run commands and interpretation
ARCHITECTURE.md                 Signal processing, model and verification protocol
PRD.md                          Requirements and acceptance criteria
TODO.md                         Implementation checklist
requirements.txt                Pinned direct Python dependencies
import_isruc.py                 Download and convert the measured waveform excerpts
pipeline.py                     Condition, split, train, calibrate and evaluate
smoke.py                        End-to-end test with generated waveforms
data/
  isruc-ii/
    manifest.json               Published recording metadata and source checksums
    verification_trials.csv     Published calibration and test scores
  upstream/
    Outputs/                    Upstream generator comparison
    original_BED_version/       Five legacy synthetic feature tables
    release-v1.0/SHA256SUMS     Checksums for separately hosted release archives
    LICENSE                     License supplied with the upstream repository
runs/
  isruc-ii/
    report.json                 Published thresholds and held-out metrics
    sessions.csv                Published subject split and enrollment/probe roles
```

## Reproduce the measured two-night experiment

ISRUC-Sleep subgroup II contains eight participants with two overnight polysomnography recordings each. The EDF acquisition dates for each pair are 56–1,166 days apart. The experiment takes the same continuous interval, 30:00 through 32:00 (end exclusive), from each recording. It uses six contralaterally referenced EEG leads and one simultaneous ECG lead at their native 200 Hz. The importer harmonizes A1/A2 and M1/M2 reference names, identifies ECG by the native `EKG_Channel` transducer field (signal labels `X2` or `25`), and applies per-channel EDF calibration in microvolts. [Original dataset paper](https://doi.org/10.1016/j.cmpb.2015.10.013) · [NEMAR dataset](https://nemar.org/dataset/nm000111)

```sh
python import_isruc.py --out data/reproduction
cmp data/reproduction/manifest.json data/isruc-ii/manifest.json
python pipeline.py data/reproduction/paired.csv.gz --rate 200 --epochs 10 --seed 42 --out runs/reproduction
python -m json.tool runs/reproduction/report.json
```

A successful `cmp` exits silently. The separate reproduction directories preserve the published reference files. The importer retrieves the headers and selected data records from NEMAR version 1.0.1 using byte-range requests. It writes a compressed sample table and a manifest containing the source URLs, acquisition dates, channel labels, offsets and SHA-256 digests. The saved sample table supports offline reruns of the training command.

With seed 42 and ten epochs, the experiment used 384,000 samples and 960 two-second windows. Four subjects trained the model and two calibrated the thresholds. For each of the two test subjects (II003 and II008), the first night supplied an enrollment template and the second supplied 60 probe windows. Comparing each probe to both templates yielded 120 genuine and 120 impostor trials.

| Method | Test ROC AUC | Empirical EER | FAR at calibration threshold | FRR at calibration threshold |
| --- | ---: | ---: | ---: | ---: |
| Cross-attention | 0.9993 | 1.67% | 0/120 (0%) | 46/120 (38.33%) |
| Logistic score fusion | 1.0000 | 0.00% | 0/120 (0%) | 26/120 (21.67%) |

Both methods rejected genuine probes at their frozen thresholds despite the high within-test ranking scores. With only two test identities and correlated windows from one probe night each, these results characterize this split only. See `runs/isruc-ii/report.json` for exact thresholds and `runs/isruc-ii/sessions.csv` for the full partition.

## Run on your own paired recordings

Supply a CSV or gzip-compressed CSV with one row per synchronized sample. The following excerpt illustrates the column names and timing at 128 Hz. An actual run needs at least two complete seconds per recording.

```csv
subject_id,session_id,time_s,eeg_F3,eeg_F4,ecg
S01,night_01,0.0000000,2.4,-3.1,110.0
S01,night_01,0.0078125,2.7,-3.0,116.0
```

Use at least six subjects with at least two acquisition sessions each, two or more named EEG leads and one ECG channel. Supply a common integer sampling rate above 80 Hz, consistent units per modality and finite sample values. Each subject-session pair identifies a continuous recording. For held-out subjects, the first session in lexical order supplies enrollment, and all later sessions supply probes. Use zero-padded IDs when lexical order should follow acquisition order.

```sh
python pipeline.py paired.csv --rate 128 --epochs 10 --seed 42 --out runs/my-experiment
```

| Argument | Meaning |
|---|---|
| Positional CSV path | Synchronized samples in the schema above |
| `--rate` | Required sampling frequency in Hz. Use the recorded frequency. |
| `--out` | Required destination directory. Reusing a directory replaces its run files. |
| `--epochs` | Training passes over the training cohort. Default 10. |
| `--seed` | Controls subject partition and model training. Default 42. |

## Read the outputs

| File in the run directory | What to inspect |
|---|---|
| `sessions.csv` | Check each subject's cohort, session role and number of usable windows. |
| `report.json` | Compare genuine/impostor counts, thresholds, ROC AUC, EER, FAR and FRR. Rates are fractions from 0 to 1. |
| `model.pt` | PyTorch checkpoint containing encoder and ArcFace weights, channel order and logistic calibration parameters. |

Calibration subjects determine each method's threshold. Test FAR measures the fraction of impostor trials accepted at that threshold. Test FRR measures the fraction of genuine trials rejected. Empirical EER uses the test operating point where FAR and FRR are closest. The published [trial table](data/isruc-ii/verification_trials.csv) is a separate reference artifact from the measured experiment.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Python cannot import torch or pandas | Activate the environment from the quick start and run `uv pip check`. |
| The importer reports an HTTP or range error | Check connectivity to the versioned URL in the manifest. The server must return HTTP 206 for range requests. Rerun the importer after connectivity returns. |
| The pipeline reports invalid duration, samples or timestamps | Check the identified subject/session for missing samples, duplicate times, nonfinite values, rate mismatch or fewer than two seconds of data. |
| The pipeline rejects the schema or session count | Check exact column names and count distinct subjects and real acquisition sessions. Generator feature tables do not have the waveform schema. |

## Synthetic EEG release

The upstream [v1.0 release](https://github.com/SOURAVSINHA100rb/EEG-Biometric-Synthetic-Data-PhysioNet/releases/tag/v1.0) also publishes five zipped EEG feature CSVs for 2,500 synthetic identities per generator. Download the archives from the release. Their upstream digests are recorded in [SHA256SUMS](data/upstream/release-v1.0/SHA256SUMS). These synthetic feature vectors contain no paired ECG waveform. The measured run above uses ISRUC-Sleep II.

## Data availability

The public repository includes the measured trial scores, source manifest and session partition. Run the importer above to retrieve the waveform excerpts directly from NEMAR. Its metadata lists the dataset license as “n/a”. The source authors are Sirvan Khalighi, Teresa Sousa, José Moutinho Santos and Urbano Nunes. [Source record](https://nemar.org/dataset/nm000111)

## Project documents

- [Architecture](ARCHITECTURE.md) describes tensor transformations, model components and cohort boundaries.
- [Product requirements](PRD.md) defines the six implementation stages and their acceptance criteria.
- [Implementation checklist](TODO.md) records completion of the planned work.
