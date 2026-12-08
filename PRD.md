# Paired EEG and ECG identity verification

## Objective and user
A biometric researcher should be able to train an embedding model, enroll previously unseen subjects, and compare two verification methods on the same cross-session trials. Deliver a reproducible offline command-line experiment.

## Data dependency
Source snapshot e0c43798647e3ba324ec2a29e119b247e9e0f3a2 of SOURAVSINHA100rb/EEG-Biometric-Synthetic-Data-PhysioNet. The linked Outputs/Model_Comparison.csv summarizes five generators. The five legacy synthetic tables in original_BED_version/Outputs contain twelve features and a label. Neither schema supplies paired waveforms, timestamps or session provenance. Preserve the original CSVs under data/upstream. Acceptance on human recordings requires a separate paired dataset.

## Requirements and acceptance
1. Read aligned samples with subject_id, session_id, time_s, ecg and at least two eeg_* columns. Require consistent channel order and regular sampling at the specified rate. Filter each recording independently, then form nonoverlapping two-second tensors. Reject gaps and invalid or short recordings.
2. Partition whole identities reproducibly into training, calibration and final test cohorts with at least two identities per cohort. Session identifiers are local to each subject. Use distinct enrollment and probe sessions for each held-out identity. Save the partition for audit.
3. Encode spatial EEG covariance with shrinkage and a log-Euclidean tangent representation. Encode ECG morphology with residual convolutions operating at multiple temporal scales.
4. Learn feature fusion by cross-attention over EEG and ECG tokens. Separately combine modality cosine scores using an equal-prior logistic likelihood-ratio calibrator fitted on development trials.
5. Optimize normalized identity embeddings against training-only class weights with additive angular margin. Save learned weights for reproducibility.
6. For both methods report genuine and impostor trial counts, ROC AUC, empirical EER, and test FAR and FRR at a threshold chosen on calibration subjects. No accuracy target has been specified. A deterministic artificial waveform run must exercise every stage. The measured evaluation uses ISRUC-Sleep subgroup II. Report the results on its held-out subjects with the cohort size and operating threshold protocol.
