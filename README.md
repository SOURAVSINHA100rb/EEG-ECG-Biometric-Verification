# EEG and ECG biometric verification

Compare cross-modal attention and likelihood-ratio score fusion on synchronized recordings from separate nights. The measured experiment covers eight ISRUC-Sleep participants, with four used for training, two for calibration and two for testing. Start with the results below or follow the commands to reproduce them.

[Architecture](ARCHITECTURE.md) · [Product requirements](PRD.md) · [Implementation checklist](TODO.md) · [Measured results](runs/isruc-ii/report.json)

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

## Install and run the smoke test

Use Python 3.12 and run these commands from the repository root.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python smoke.py
```

## Use your own paired recordings

For paired recordings, supply one row per synchronized sample. Example header:

```csv
subject_id,session_id,time_s,eeg_F3,eeg_F4,ecg
```

Use consistent physical units for each modality across recordings. Supply at least six subjects and two distinct acquisition sessions per subject. Each subject-session pair must identify a single continuous recording. The sampler expects a common integer rate above 80 Hz. Provide actual acquisition session IDs. The first session in lexical order enrolls the subject and every complete window from other sessions becomes a probe. Specify a new output folder to preserve prior runs.

```sh
python pipeline.py paired.csv --rate 128 --epochs 10 --out runs/paired
```

The experiment saves encoder, classification and calibration weights in model.pt, plus subject assignments, thresholds and trial metrics in report.json. Thresholds minimize the absolute empirical FAR–FRR difference on calibration trials. EER is the mean of FAR and FRR at the nearest observed test operating point. FAR and FRR in the report use frozen calibration thresholds. Each probe window is compared to every enrolled identity. Repeated trials from the same subject are correlated.

The artificial check validates tensor flow, cohort separation and trial accounting. It has no interpretation as an estimate of biometric performance.
Each run also writes sessions.csv with the cohort, enrollment or probe role, and window count for every subject-session pair.

## Reproduce the measured two-night experiment

ISRUC-Sleep subgroup II contains eight participants with two overnight polysomnography recordings each. The EDF acquisition dates for each pair are 56–1,166 days apart. The experiment takes the same continuous interval, 30:00 through 32:00 (end exclusive), from each recording. It uses six contralaterally referenced EEG leads and one simultaneous ECG lead at their native 200 Hz. The importer harmonizes A1/A2 and M1/M2 reference names, identifies ECG by the native `EKG_Channel` transducer field (signal labels `X2` or `25`), and applies per-channel EDF calibration in microvolts. [Original dataset paper](https://doi.org/10.1016/j.cmpb.2015.10.013) · [NEMAR dataset](https://nemar.org/dataset/nm000111)

```sh
python import_isruc.py --out data/isruc-ii
python pipeline.py data/isruc-ii/paired.csv.gz --rate 200 --epochs 10 --seed 42 --out runs/isruc-ii
```

The importer retrieves the headers and selected data records from NEMAR version 1.0.1 using byte-range requests. It writes a compressed sample table and a manifest containing the source URLs, acquisition dates, channel labels, offsets and SHA-256 digests. The saved sample table supports offline reruns of the second command.

With seed 42 and ten epochs, the experiment used 384,000 samples and 960 two-second windows. Four subjects trained the model and two calibrated the thresholds. For each of the two test subjects (II003 and II008), the first night supplied an enrollment template and the second supplied 60 probe windows. Comparing each probe to both templates yielded 120 genuine and 120 impostor trials.

| Method | Test ROC AUC | Empirical EER | FAR at calibration threshold | FRR at calibration threshold |
| --- | ---: | ---: | ---: | ---: |
| Cross-attention | 0.9993 | 1.67% | 0/120 (0%) | 46/120 (38.33%) |
| Logistic score fusion | 1.0000 | 0.00% | 0/120 (0%) | 26/120 (21.67%) |

Both methods rejected genuine probes at their frozen thresholds despite the high within-test ranking scores. With only two test identities and correlated windows from one probe night each, these results characterize this split only. See `runs/isruc-ii/report.json` for exact thresholds and `runs/isruc-ii/sessions.csv` for the full partition.

## Synthetic EEG release

The upstream [v1.0 release](https://github.com/SOURAVSINHA100rb/EEG-Biometric-Synthetic-Data-PhysioNet/releases/tag/v1.0) also publishes five zipped EEG feature CSVs for 2,500 synthetic identities per generator. Download the archives from the release. Their upstream digests are recorded in [SHA256SUMS](data/upstream/release-v1.0/SHA256SUMS). These synthetic feature vectors contain no paired ECG waveform. The measured run above uses ISRUC-Sleep II.

## Data availability

The public repository includes the measured trial scores, source manifest and session partition. Run the importer above to retrieve the waveform excerpts directly from NEMAR. Its metadata lists the dataset license as “n/a”. The source authors are Sirvan Khalighi, Teresa Sousa, José Moutinho Santos and Urbano Nunes. [Source record](https://nemar.org/dataset/nm000111)
