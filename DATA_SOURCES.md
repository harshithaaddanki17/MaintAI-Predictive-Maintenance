# Dataset provenance and attribution

## AI4I 2020 Predictive Maintenance Dataset
UCI Machine Learning Repository (2020). DOI: https://doi.org/10.24432/C5HS5C
- Landing page: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- Original ZIP: https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip
- License: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- Included original CSV is unmodified. Model features, sample CSV and evaluation records are derived from it.

## CWRU Bearing Data Center
Case Western Reserve University, Case School of Engineering.
- Data index: https://engineering.case.edu/bearingdatacenter/download-data-file
- Normal files: https://engineering.case.edu/bearingdatacenter/normal-baseline-data
- 12k drive-end fault files: https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data
- Source MATLAB filenames: 97–100 (normal), 105–108 (inner race), 118–121 (ball), 130–133 (outer race centered).
- Direct original files follow https://engineering.case.edu/sites/default/files/105.mat (replace file number).
- Included only derived feature table and four short 2,048-reading excerpts from held-out load-3 signals, with attribution. Raw full recordings not included; retrieve from the source pages. The public source pages provide access for research; consult source terms before redistributing the full recordings.
- To reconstruct features, download the MATLAB recordings into a local folder and run python -m src.vibration --raw-dir PATH. The script retrieves missing files from the official website. 99.mat includes variables for 98 and 99; the script resolves exact drive-end keys.
- CWRU is separate from AI4I; no record alignment, merged sensor rows, or prediction of future bearing life.

## Data files
- ai4i2020.csv: original AI4I
- sample_batch.csv: 20 held-out AI4I rows (input columns only)
- cwru_window_features.csv: derived time-domain features and source recording IDs
- cwru_test_example_signals.csv: four held-out drive-end excerpts; one per condition
- reports/split.csv: AI4I UDI and assigned split
- reports/holdout_examples.csv: held-out AI4I rows with predicted score (labels retained only for evaluation/demo)
