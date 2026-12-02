# Water beamtime handover 01

FLASH2 FL24 proposal **11024648**, branch **`water`**. Snapshot of the initial static transmission analysis for the acquisitions of 2 December 2026.

**Start with [static_xas_raw.ipynb](analysis/notebooks/static_xas_raw.ipynb).** It reads the water-sheet and no-sheet runs directly and has been exercised on both full acquisitions. The detector background is the main open issue. Changing the pedestal shifts the pooled absorbance far more than switching between shot and train analysis. The current result does not establish a pedestal-independent water absorption signal.

## 1. Runs and acquisition

| Run | Role | Analysis coverage |
| --- | --- | --- |
| 60718 | Water sheet, sample | Seven raw FLASH H5 files, 2,611 aligned trains |
| 60719 | No sheet, reference | Seven raw FLASH H5 files, 2,679 aligned trains |

Both runs used a single nominal **531.3 eV** setting according to the run table. The raw undulator wavelength channel gives **177.120 eV** for the fundamental and approximately **531.361 eV** after multiplication by three. The run-table value is the nominal label. A calibrated Gotthard photon-energy axis has yet to be established for this result.

The sample and reference were acquired as separate runs without alternating the shutter. This comparison uses Gotthard transmission and hall GMD. These runs have no liquid eTOF data. Keep the water analysis in config 2 and proposal 11024648. The gas-phase handovers, [HANDOVER.md](HANDOVER.md) and [HANDOVER_NIGHTSHIFT.md](HANDOVER_NIGHTSHIFT.md), cover proposal 11024642 and provide historical methods.

## 2. Run on Maxwell

Open the notebooks from the water repository and use the Maxwell Python environment. The local SSHFS mount is for reading and editing source. Run Git and scientific calculations on Maxwell. Paths used by the notebooks come from [config.py](analysis/scripts/config.py).

```bash
cd /home/mmanresa/glycine26_water
git branch --show-current
export FLASH_ENV=remote
export FLASH_DATA_DIR=/asap3/flash/gpfs/fl24/2026/data/11024648
/software/mamba/2026.05/bin/python --version
```

The verified branch was `water` and Python was 3.13.13. For a quick notebook check use `MAX_FILES = 1` and `TRAIN_STEP = 5`. Restore `MAX_FILES = None` and `TRAIN_STEP = 1` for the full comparison and use a Slurm compute node. Raw H5 files are read-only. The raw XAS notebook skips recently modified files by default and writes no experimental products.

## 3. Raw static transmission

[static_xas_raw.ipynb](analysis/notebooks/static_xas_raw.ipynb) aligns raw hall GMD and Gotthard by train ID, reads Gotthard in chunks and keeps the first occurrence of overlapping train IDs. It uses **hall GMD only**. Default signal pixels are `380:490` and the common-mode strip is `600:700`, with configured bad pixels masked. The default uses GMD bunches `0:100`. A small read of both runs supported raw Gotthard line `b + 2` for GMD bunch `b`.

| Raw Gotthard lines | Role for this bunch pattern |
| --- | --- |
| 0–1 | Leading dark frames |
| 2–101 | Signal frames, mapped to GMD bunches 0–99 |
| 102–104 | Trailing dark frames, beginning at aligned slot 100 |

The notebook applies five pedestal estimates to the same shots. The two per-train averages use leading lines 0–1 or trailing lines 102–104. A fifth method uses line 102 alone per train. The two run-averaged estimates use lines 0–1 or line 102 and sample every tenth retained train. Run-averaged line 102 reproduces the pedestal line and default stride of the previous gas-phase aggregate method. The writer historically handled line alignment and cropping. The pedestal was calculated in the [aggregate code](analysis/scripts/compute_aggregates.py). Each method is followed by per-shot median common-mode subtraction in the background strip.

The notebook checks individual dark-line spectra, leading-minus-trailing residuals, the full detector and high-minus-low GMD spectra, pulse patterns, COM, RMS bandwidth and signal drift. It shows GMD–Gotthard linear fits with free intercepts and compares slope-ratio and conventional absorbance. Exploratory photon–photon covariance is optional and defaults off.

Shot bins are shared absolute hall-GMD intervals. The train analysis sums corrected spectra and GMD over the same accepted bunches before assigning each train to one shared train-GMD bin. Both modes require adequate counts and overlapping observed GMD ranges. The default comparison had eight matched bins in each mode. The shot calculation used 255,672 sample and 262,748 reference shots. The train calculation used 2,543 sample and 2,641 reference trains, containing 249,137 and 259,026 shots after the additional train-GMD range selection.

The main outputs are pixel-resolved absorbance and ROI-integrated absorbance at the nominal setting. In each bin the mean estimator uses a ratio of corrected means. The sum/GMD estimator divides the summed spectra by the summed GMD for each run before forming that ratio. Pooled results use the smaller sample/reference observation count as a common weight in each matched bin. ROI absorbance sums corrected signal over good pixels before taking the ratio and computes **A = −ln T**.

### Full-run results

Pooled ROI absorbance from the **matched-bin mean estimator**, with one train-bootstrap standard deviation.

| Pedestal | Shot-resolved | Train sums |
| --- | ---: | ---: |
| Per train, leading lines 0–1 | −0.006 ± 0.018 | −0.005 ± 0.018 |
| Per train, trailing lines 102–104 | −0.004 ± 0.013 | −0.001 ± 0.013 |
| Per train, trailing line 102 | +0.056 ± 0.024 | +0.053 ± 0.024 |
| Run averaged, leading lines 0–1 | −0.018 ± 0.006 | −0.016 ± 0.007 |
| Run averaged, trailing line 102 | +0.102 ± 0.006 | +0.103 ± 0.006 |

For the shot calculation, switching from the per-train average of lines 102–104 to per-train line 102 changes A by **+0.060 ± 0.020**. Run averaging line 102 then adds **+0.046 ± 0.024**. These are paired bootstrap standard deviations. The sum/GMD estimator preserves the ordering. The original leading-versus-trailing sign flip from a small subset did not persist across the full runs. In the earlier dual-monitor diagnostic, changing from hall to tunnel shifted the pooled mean estimates by about +0.005, smaller than the pedestal effects. The current notebook uses hall exclusively.

**Interpretation.** These comparisons establish sensitivity to both dark-line choice and run averaging. They do not establish which dark correction represents the illuminated frames or how much absorbance comes from water. On the full runs, the corrected high-minus-low hall GMD difference was about 0.4 ADU RMS per pixel in the common-mode strip versus 3.8 ADU in the signal ROI. The strip median is removed by construction, so inspect residual structure and recheck the strip if the spectrum moves. The leading-minus-trailing pedestal difference had little linear correlation with GMD in the checked runs. Its correlation with corrected Gotthard intensity shares noise from the pedestal subtraction.

### Summary figure and validation

The last figure compares shot and train binning for the two **run-averaged** pedestals. It shows hall-GMD-normalised spectra and pixel-wise absorbance with train-bootstrap bars. Its current calculation cell reuses the main notebook's shot and train bin edges and matched weights. For sharing, identify the two dark-line definitions, the single nominal setting and the weak-signal pixels. Use the pooled five-method ROI comparison when explaining the effect of using line 102 alone or averaging it across the run.

The full raw analyses, including optional photon–photon covariance, were executed on Maxwell. Verified that the train spectral sums recover the corresponding shot sums before train binning and each train enters at most one train bin. The main ROI bootstrap and the summary figure bootstrap resample whole trains and hold the fitted run pedestals and bin weights fixed. Their bars quantify sampling variability conditional on those choices. Correlations between consecutive trains and uncertainty in the run pedestal itself are outside those bars. The final summary cells have saved notebook outputs and were inspected separately from the full-run execution checks.

## 4. Combined-file static transmission

[static_xas.ipynb](analysis/notebooks/static_xas.ipynb) is the corresponding workflow for separate sample and no-sample **combined H5** inputs. Set `SAMPLE_H5` and `REFERENCE_H5` at the top. They are currently unset. Paths may be absolute or relative to `config.COMBINED_DIR`. The notebook reads aligned Gotthard spectra in train chunks, groups by rounded recorded nominal setpoint and absolute GMD, and can select hall or tunnel GMD when the file contains the selected channel.

This path uses a run-averaged dark-slot pedestal, a per-shot common-mode correction and bad-pixel masking. It compares corrected spectra and coverage before computing transmission, natural-log absorbance and GMD slopes. It includes an optional pixel-to-eV axis and a photon covariance diagnostic. It carries forward the original glycine nominal-energy reference ratio, with a different pedestal and shot selection. The old glycine workflow used shutter-local backgrounds, a peak-prominence cut, an integrated VLS–GMD intercept correction, and a separate shot-centre energy matching branch. The current combined notebook omits those stages and writes no intermediate static-XAS H5 files.

The combined notebook was exercised on synthetic H5 inputs on Maxwell with both GMD selections. No real-data combined-file validation was performed for 60718/60719. When checked, the configured water `local_DAQ` and decoder directories were absent. This checkout of [write_h5.py](write_h5.py) requires a local DAQ stream to define the train range and imports the decoder. Use the raw notebook for the present pair.

## 5. Conditions and attenuation diagnostics

[conditions_check.ipynb](analysis/notebooks/conditions_check.ipynb) is the quick instrument check. Its current effective settings are `RUN = 60714`, `CONFIG = 2`, `COMBINED_H5 = None`, and `VLS_ROI = (380, 490)`. It can inspect raw FLASH data and can also read a combined input with TOF when available. Start with the review of train coverage, GMD pulse pattern and Gotthard alignment, then inspect the pedestal, common mode, saturation, ROI and time dependence. Restrict `MAX_FILES` or increase `TRAIN_STEP` for large runs. The raw loader in this notebook keeps the selected Gotthard array in memory.

The attenuation comparison section labels the following runs. Treat the labels as the notebook's working metadata and check the logbook before interpreting differences.

| Condition | Polished | Frosted |
| --- | ---: | ---: |
| No filter | 60711 | 60717 |
| 150 nm Al | 60713 | 60716 |
| 200 nm Al | 60714 | 60715 |

The notebook also labels 60712 as polished with Gotthard away from D. Use the corrected spectra comparison, spectral evolution blocks and GMD–Gotthard plots to see whether runs are comparable. The saved load and pedestal outputs for 60714 show 1,375 trains with 100 lit shots and one aligned dark frame per train. Other saved outputs have mixed execution counts. In particular, a saved offset scan reports its best correlation near zero. That scan provides no reliable offset estimate for its own data selection. Use the raw signal pattern and the independent +2 check for 60718/60719. This handover reviewed the conditions notebook source and saved outputs. It did not rerun the full attenuation diagnostic.

## 6. Next shift priorities

1: Two independent no sample references, which should show no absorption between them. 
1. **Check the reference and spectral stability.** Inspect the sample and no-sheet spectra in matched GMD bins, along with COM, bandwidth, and their drift. Use a prespecified well-illuminated pixel region when interpreting pixel ratios. Repeat with neighbouring ROIs and background strips. If more acquisitions are available, compare independent pairs and train blocks.
2. **Investigate the line-102 sensitivity.** Compare lines 102, 103 and 104 individually across the two runs and over time. Check line-specific structure in the signal ROI after common-mode subtraction. Compare a run-averaged three-line trailing pedestal with the corresponding per-train three-line pedestal to isolate train averaging under an identical dark-line selection. Keep the shot mask fixed.
3. **Record the acquisition settings before extending to scans.** Confirm the harmonic setting and filtering, Gotthard energy calibration, and reference geometry from the logbook. Establish the static transmission baseline before interpreting delay dependence.
4. **Resume combined-H5 processing when the local DAQ and decoder are available.** Verify config 2 channel mapping, alignment, calibration and units before analysing liquid eTOF. The historical argon calibration used the gas arm, and liquid-arm argon access is still unverified.
