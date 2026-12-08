# MaskROCKET

**Gap-Aware Convolutional Feature Pooling for Robust Time Series Classification under Missing Data**

MaskROCKET extends MiniROCKET by replacing uniform Proportion of Positive Values (PPV) pooling with geometry-dependent weighted pooling. The approach uses observed-only linear interpolation and an observation mask to weight convolutional responses according to the geometry of missing intervals, kernel coefficients and dilation. It preserves the fitted MiniROCKET kernels, thresholds and feature dimensionality. The evaluated configuration produces 1,008 features and uses a Ridge classifier trained on complete series.

## Experimental scope and results

The UCR112 benchmark is split into 24 development datasets and 88 confirmatory datasets (47 confirmatory families). Development uses official TRAIN data only for predictive experiments; confirmatory evaluation uses full official TRAIN and TEST partitions. Missingness is introduced during evaluation, with random, block, intermittent and value-dependent mechanisms, nominal rates of 20%, 50% and 80%, and five nested mask realizations per confirmatory condition. The clean condition is evaluated separately.

| Confirmatory result | Value |
|---|---:|
| Datasets | 88 |
| Training series | 42,973 |
| Test series | 103,245 |
| Experimental records (including clean conditions and specialist comparisons) | 43,188 |
| MiniROCKET (1,008 features), mean Macro-F1 under missingness | 53.99% |
| MaskROCKET, mean Macro-F1 under missingness | 57.68% |
| Mean paired improvement | +3.69 percentage points |
| Family-cluster 95% confidence interval | [2.26, 5.62] percentage points |
| Family-level Monte Carlo sign-flip p-value (primary comparison) | 0.0000099999 |
| Wins / ties / losses against MiniROCKET | 68 / 0 / 20 |

These results support improved robustness relative to the matched MiniROCKET baseline, particularly under structured missingness. They do not establish universal superiority or statistical equivalence to ROCKET. DTW-AROW is an independent reimplementation and was evaluated only on computationally selected subsets. Timing and memory measurements are development-stage results, not measurements across the 88 confirmatory datasets.

## Data access

Download the original `Univariate2018_ts.zip` archive from the [UCR Time Series Classification Archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/). Place the ZIP, without extracting or renaming it, in the repository root alongside `codigo1.py`. The archive is not redistributed here; follow the original providers' terms and dataset-specific requirements.

Verify the file against `resultados/01_auditoria/audit_summary.json` (field `archive_sha256`) or `resultados/16_confirmatorio/confirmatory_config.json` (field `archive_sha256`). On Windows PowerShell:

```powershell
Get-FileHash .\Univariate2018_ts.zip -Algorithm SHA256
```

Dataset selection, development/confirmation membership and fold assignments are recorded in `resultados/02_benchmark/` and `resultados/04_protocolo/`. The initial archive audit inspected TRAIN and TEST for eligibility; TEST was not used for predictive development or operator selection.

## Environment

The main modeling experiments used Python 3.12, aeon 1.4.0, NumPy, Numba, SciPy, scikit-learn and a CPU with two configured threads. Statistical analysis uses pandas and NumPy, and figure generation uses Matplotlib. The original package snapshot is provided in `requirements.txt`. Consult the stage configuration JSON files for exact versions and environment metadata; early standard-library scripts may record a different Python version. The snapshot alone does not guarantee bitwise reproduction on another machine.

Windows PowerShell, from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe --version
```

## Repository layout and experiment stages

The original filenames and relative paths are retained because downstream scripts verify SHA-256 digests and import preceding stages. Do not rename or reformat the frozen scripts or their outputs.

| Stage | Script | Output directory | Purpose |
|---|---|---|---|
| 01 | `codigo1.py` | `resultados/01_auditoria/` | Archive audit |
| 02 | `codigo2_corregido.py` | `resultados/02_benchmark/` | UCR112 membership and eligibility verification |
| 03 | `codigo3.py` | `resultados/03_caracterizacion/` | TRAIN-only characterization |
| 04 | `codigo4.py` | `resultados/04_protocolo/` | Family-aware split and development folds |
| 05 | `codigo5.py` | `resultados/05_mascaras/` | Missingness generation and support audit |
| 06 | `codigo6.py` | `resultados/06_minirocket_piloto/` | Preliminary MiniROCKET robustness experiment |
| 07 | `codigo7.py` | `resultados/07_operador/` | Convolution reconstruction diagnostics |
| 08 | `codigo8.py` | `resultados/08_pooling/` | Preliminary pooling ablation |
| 09 | `codigo9.py` | `resultados/09_gap_pooling/` | Gap-aware pooling development |
| 10 | `codigo10.py` | `resultados/10_official_pooling/` | Integration with official MiniROCKET and five-fold validation |
| 11 | `codigo11.py` | `resultados/11_reproducibilidad/` | Reproducibility audit and candidate freeze |
| 12 | `codigo12.py` | `resultados/12_eficiencia/` | Optimized feature extractor and latency |
| 13 | `codigo13_corregido.py` | `resultados/13_comparadores/` | External classifier comparisons |
| 14 | `codigo14.py` | `resultados/14_dtw_especializado/` | Specialist DTW comparisons |
| 15 | `codigo15.py` | `resultados/15_memoria_dtw/` | Matched latency and peak process memory |
| 16 | `codigo16.py` | `resultados/16_confirmatorio/` | Frozen confirmatory benchmark |
| 17 | `codigo17.py` | `resultados/17_estadistica/` | Secondary paired and family-level statistics |
| 18 | `codigo18.py` | `resultados/18_heterogeneidad/` | Exploratory heterogeneity |
| 19 | `codigo19.py` | `resultados/19_figuras/` | Publication figures and tables |

`codigo2.py` and `codigo13.py` are historical versions retained for transparency. Use their `_corregido.py` replacements for the final workflow. The supplementary scripts `figuras_metodo_maskrocket.py` and `figura_protocolo_maskrocket.py` generate methodological illustrations.

## Reproduce the reported analysis without retraining

Use a separate working copy so that the archived outputs remain intact. With the original `resultados/` tree and dependencies available, run the following scripts from the root. These stages read existing CSV/JSON files, validate provenance, and regenerate analysis outputs. They do not require the UCR ZIP or model fitting.

```powershell
.\.venv\Scripts\python.exe codigo17.py
.\.venv\Scripts\python.exe codigo18.py
.\.venv\Scripts\python.exe codigo19.py
```

The seven main results figures and eight tables are written to `resultados/19_figuras/`. Figure exports are available as PDF, SVG and PNG. The efficiency figure is based on eight matched development datasets at 50% missingness.

To generate the illustrative method figures separately:

```powershell
.\.venv\Scripts\python.exe figuras_metodo_maskrocket.py
.\.venv\Scripts\python.exe figura_protocolo_maskrocket.py
```

## Recompute the experiments

The original stages are preserved for inspection and computational reproduction. A full independent recomputation should use a separate clean working directory with the source scripts, the original ZIP and the required software versions. In particular, do not delete or overwrite the archived `resultados/` tree to force a rerun.

The original stage order is:

```powershell
$stages = @(1, '2_corregido', 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, '13_corregido', 14, 15)
foreach ($stage in $stages) {
    & .\.venv\Scripts\python.exe "codigo$stage.py"
    if ($LASTEXITCODE -ne 0) { throw "Stage $stage failed; stop and inspect the error." }
}
```

Stage 16 prepares the confirmatory manifest before opening TEST series:

```powershell
.\.venv\Scripts\python.exe codigo16.py --prepare
.\.venv\Scripts\python.exe codigo16.py
```

**Important reproduction boundary:** these commands describe the original workflow, not a guarantee of uninterrupted execution on a fresh machine. The original confirmatory run required the two audited recovery launchers below. They are bound to the archived manifest and existing checkpoints. Stages 17–19 also check the original confirmatory manifest. A fresh experiment can produce a different manifest (including different timing, environment and upstream output hashes), and the archived launchers or analysis scripts will then reject it. Any port to a new manifest requires an explicit, documented adaptation and separate outputs. Do not bypass the integrity checks or mix new and archived results. Timing and process memory depend on hardware and the software environment.

## Confirmatory recovery and integrity

The original confirmatory run was interrupted twice. The recovery scripts and their JSONL logs are retained as part of the experimental record:

- `reanudar_codigo16.py`: accepts only finite floating-point inputs rejected by the aeon low-variance check, without modifying their values (MoteStrain).
- `finalizar_codigo16.py`: uses the frozen reference gap features for a narrowly bounded floating-point discrepancy on incomplete inputs (Yoga). The comparison recorded no prediction differences.
- `resultados/16_confirmatorio/variance_recovery.jsonl` and `gap_parity_recovery.jsonl`: recovery event logs.

Both launchers preserve the original frozen source and manifest. They require the original compatible environment, manifest and checkpoints. They are not generic launchers for a new manifest. With the archived state, the following self-tests can be run without a full benchmark:

```powershell
.\.venv\Scripts\python.exe reanudar_codigo16.py --self-test
.\.venv\Scripts\python.exe finalizar_codigo16.py --self-test
```

The final archived confirmatory manifest SHA-256 is:

```text
8641cf3e24f0c5a2bdf5fd76453c5a02e7a7e37f7a94ed0708a6dd2f554d4a74
```

The main result files and corresponding digests are recorded in `resultados/16_confirmatorio/confirmatory_summary.json`. `confirmatory_by_replicate.csv`, `confirmatory_by_dataset.csv`, `confirmatory_global.csv` and `primary_paired.csv` provide the underlying records, aggregated results and paired effects. The subsequent statistics and figure summaries also contain output digests.

## References and acknowledgments

- H. A. Dau et al., “The UCR time series archive,” IEEE/CAA Journal of Automatica Sinica, 2019. DOI: [10.1109/JAS.2019.1911747](https://doi.org/10.1109/JAS.2019.1911747).
- A. Dempster, D. F. Schmidt, and G. I. Webb, “MiniRocket: A very fast (almost) deterministic transform for time series classification,” KDD, 2021. DOI: [10.1145/3447548.3467231](https://doi.org/10.1145/3447548.3467231).
- [aeon toolkit](https://github.com/aeon-toolkit/aeon), version 1.4.0. See the original source and its license for third-party components.
- [DTW with missing values](https://github.com/aras-y/DTW_with_missing_values), Yurtman et al.; the specialist baseline in this repository is an independent reimplementation.

Generative AI (ChatGPT) assisted with code development and manuscript drafting. Experimental outputs and the final scientific interpretation should be reviewed and approved by the authors.

## Citation and licensing

This repository accompanies the MaskROCKET manuscript. A formal manuscript citation and a project license will be added once the authors confirm the bibliographic details and licensing terms. Third-party datasets and software remain subject to their respective terms.
