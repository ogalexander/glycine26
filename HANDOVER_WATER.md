# Water beamtime handover 01

FLASH2 FL24 proposal **11024648**, branch **`water`**. Initial static transmission analysis from 2 December 2026, updated on 3 December for YAG-only commissioning.

**For the move to 1 MHz within the train, start with [yag_camera_xas_clean.ipynb](analysis/notebooks/yag_camera_xas_clean.ipynb).** It uses one camera frame per train and does not require Gotthard data. The first 400-pulse acquisition still needs a check that hall GMD covers the camera exposure.

For the earlier single-energy Gotthard comparison, use [static_xas_raw.ipynb](analysis/notebooks/static_xas_raw.ipynb). It reads the water-sheet and no-sheet runs directly and has been exercised on both full acquisitions. Changing the pedestal shifts the pooled absorbance far more than switching between shot and train analysis. The current result does not establish a pedestal-independent water absorption signal.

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

## 6. Clean YAG camera transmission

[yag_camera_xas_clean.ipynb](analysis/notebooks/yag_camera_xas_clean.ipynb) is the camera-only version of sections 1–6 of [yag_camera_xas.ipynb](analysis/notebooks/yag_camera_xas.ipynb). It retains integrated transmission, GMD-resolved absorbance, block-bootstrap uncertainties and a sheet-off null when two comparable references are selected. It adds camera clipping, monitor response and background-strip diagnostics. The original notebook contains the earlier Gotthard pairing and filter-dependent analysis.

The clean copy defaults to **60731 sheet-on / 60734 sheet-off**, both with **200 nm Al** and 100 stored hall-GMD slots, on the shared nominal **528.0–534.0 eV** grid at **0.30 eV** spacing. Set `SHEET_ON`, `SHEET_OFF`, `STEPS_EV` and `EXPECTED_BUNCHES` in section 1 for the new acquisition. Keep the filter, camera exposure, gain and camera geometry matched across each comparison.

The loader aligns the camera frame and hall GMD by train ID, sums the recorded GMD bunch values and keeps signed ROI integrals. After matching energy and GMD coverage, it pools the signal and exposure within bins before forming the sample/reference ratio and **A = −ln T**. This is a train-integrated YAG measurement. The hall channel is in native arbitrary units and its sum is a proxy for incident third-harmonic exposure. The block bootstrap gives sampling uncertainty conditional on the selected acquisitions and matched bins.

| Camera check | How to use it |
| --- | --- |
| Clipping and headroom | The loader rejects a frame if any pixel in the extraction band reaches **255 ADU**. The separately sampled raw diagnostic shows 255 ADU counts, near-ceiling counts (default **245 ADU**) and peak-pixel percentiles by energy and GMD **before** rejection. The band includes the ROI, strips and gaps between them. |
| GMD response | Set `RESPONSE_ENERGIES_EV` for detailed views. Inspect the fit over all accepted frames at each plateau, binned residuals and signal per summed GMD. A response change below 255 ADU can reflect detector compression, beam motion or harmonic-fraction changes. |
| ROI and strips | The signal ROI is `(105, 135, 57, 85)` in half-open `(x0, x1, y0, y1)` coordinates. Local strips use x positions `75:95` and `145:165`. Outer strips use `65:85` and `155:175`. All use the ROI's y rows. Inspect the sheet-off mean image and line profile for spot containment and leakage. Compare the strip estimates versus GMD and the residual RMS on held-out time blocks. |
| Reference test | The residual-noise plots compare local and outer strips on the same accepted frames. With two comparable sheet-off inputs, the final null plot compares apparent absorbance for the raw ROI and both background corrections. |

### Using the per-train H5 caches

The notebook manages the files under `processed/combined/yag_camera_cache/`. From a fresh kernel, run sections 1–2. Section 2 prints `cache hit` for a matching run and `cache saved` after extracting and saving a new one. Each cache contains the accepted train IDs, hall GMD sums, raw and corrected ROI sums, nominal fundamental energies and extraction counts. Sharing the notebook requires [yag_camera_cache.py](analysis/scripts/yag_camera_cache.py) along with the normal repository configuration.

| Setting or change | What to run |
| --- | --- |
| `CACHE_MODE = "auto"` | Use the default. Section 2 automatically loads matching caches and extracts any missing runs. |
| `CACHE_MODE = "rebuild"` or `"off"` | `"rebuild"` refreshes the cache from raw images. `"off"` runs without cache reads or writes. |
| Change runs or the nominal energy grid | Rerun sections 1–2, then the analysis sections. The energy grid is applied after loading the cached ROI sums, so changing only the grid reuses them. |
| Change GMD bins with the same runs and energy grid loaded | Change the bin setting and rerun sections 3–6. |
| Change ROI, side strips, frame stride, expected GMD slot count or source files | Rerun sections 1–2. These settings determine the cache identity, so a change can trigger a fresh extraction. |

The pre-cut image and clipping diagnostics read a thinned sample separately. Set `RUN_RAW_CAMERA_CHECKS = False` when replotting an already checked acquisition from cache.

For a fixed-energy delay scan, run sections 1 and 7 of the clean notebook. Enter the run-to-SDU-log mapping and the recorded harmonic energy in section 7. The camera cache is shared with the energy analysis. Delay is joined by train ID each time, so changing delay edges or the reference window reuses the camera sums. The delay axis stays in the logged stage units until the signed conversion and time zero are supplied. Choose same-energy sheet-off runs for apparent absorbance or an explicit delay window for differential absorbance. The configured SDU log directory was absent at the time of the check.

**Validation.** The clean notebook ran on Maxwell for 60731/60734 using the full per-train ROI caches and a raw camera check at stride 25. The loader reported **0 clipped frames out of 50,602 valid-GMD frames in 60731** and **0 out of 26,407 in 60734**. The pre-cut sample had 99th-percentile frame maxima of about **65 and 66 ADU** in the extraction band, respectively. Those results describe the earlier 100-slot camera settings. A synthetic 400-slot test recovered the imposed absorbance, identified injected ROI and outer-strip clipping, rejected the clipped frames and exercised the two-reference background null. Real 1 MHz data were not validated in that test.

## 7. Important tasks to attempt

1. **Commission the 400-pulse train measurement.** On the first settled 1 MHz run, confirm the stored GMD slot layout, positive-slot coverage, camera exposure window and train-ID alignment. Use `EXPECTED_BUNCHES = 400` only once the stored hall sum is shown to cover the pulses integrated by the camera. If it records fewer slots, establish the whole-train exposure from a verified monitor before using GMD normalisation.
2. **Check camera headroom on a short sheet-off run.** Inspect clipping by energy and GMD, near-ceiling counts, and the residuals across the full accepted GMD range. Record exposure, gain, filter and beam settings. Inspect the mean image at the brightest settings and check that the ROI contains the spot and neither background strip picks up its wings.
3. **Acquire two independent no-sheet references under the same 400-pulse conditions as the sheet-on data.** Use their null and the train-block bootstrap to compare reference instability and counting precision separately with **35 mOD**, defined here as **0.035 in natural-log absorbance**. Compare raw per-frame yields and GMD-normalised yields before interpreting an intensity dependence.
4. **Test ROI and background changes on held-out sheet-off data.** Keep the rectangle as the baseline. Test local versus outer strips and, if the spot warrants it, a fixed circle or ellipse with margin for beam motion. Compare collected signal, train-block noise, and the null on the same population. The [YAG ROI preview](analysis/notebooks/yag_camera_roi.ipynb) is available for checking the spot before changing the extraction.
5. **Establish reproducibility before extending to delay or nonlinear absorption.** Check repeat scans, acquisition-time drift, harmonic setting and filter leakage. Where comparing older Gotthard scans, check matched GMD, COM and bandwidth, verify the pixel calibration for each detector position, and investigate line-102 sensitivity using an identical trailing-line selection and shot mask.
6. **Resume combined-H5 and liquid eTOF work when the local DAQ and decoder are available.** Verify config 2 mapping, timing alignment and liquid-arm calibration. The historical argon calibration used the gas arm. Liquid-arm argon access remains unverified.
