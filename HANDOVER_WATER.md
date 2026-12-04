# Water beamtime handover 01

FLASH2 FL24 proposal **11024648**, branch **`water`**. Updated on 4 December 2026 through the resolved YAG analysis and the second static dataset’s ROI checks.

| Task | Start here |
| --- | --- |
| Spectral absorbance at nominal 525.9 eV, first static set | [Static resolved YAG](analysis/notebooks/yag_camera_xas_static_resolved.ipynb), Section 7 of this handover. Uses 400-slot tunnel GMD. |
| Spectral maps and lineouts over the earlier undulator scans | [Scan resolved YAG](analysis/notebooks/yag_camera_xas_scan_resolved.ipynb), Section 8. Uses 100-slot hall GMD for the default 60731/60734 pair. |
| Pixel-energy calibration and transfer | [YAG energy calibration](analysis/notebooks/yag_camera_energy_calibration.ipynb), Section 9. Check the scan grid and cache before fitting. |
| Check camera geometry, background and GMD coverage | Section 10 links the first and second post-grating ROI notebooks, the before-grating Transm Sig preview and the raw bunch inspection. |
| Integrated YAG scan or delay analysis | [Clean YAG XAS](analysis/notebooks/yag_camera_xas_clean.ipynb), Section 6. |

The resolved YAG and integrated static YAG notebooks use **base-10 optical density**, `A = −log10(T)`. Older clean scan and Gotthard analyses use **natural-log absorbance**, `A = −ln(T)`. For the same transmission, divide natural-log absorbance by `ln(10)` to compare with the resolved plots. The historical 0.035 natural-log target corresponds to about 0.0152 base-10 OD.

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

## 7. Static YAG absorption at nominal 525.9 eV

Use [yag_camera_xas_static_resolved.ipynb](analysis/notebooks/yag_camera_xas_static_resolved.ipynb) for absorption across the camera spectrum and [yag_camera_xas_static.ipynb](analysis/notebooks/yag_camera_xas_static.ipynb) for a quicker integrated check. Both match one camera image per train to channel 0 of **tunnel GMD**, require 400 positive finite bunch values and reject clipped frames in the extraction band. The integrated notebook defaults to stride 10 and loads 60741 and 60743 as references. The resolved notebook defaults to every frame and also includes 60745 with an early-time cut.

| Runs | Role in the resolved notebook |
| --- | --- |
| 60738, 60739 | Sheet-in and sheet-out background images, respectively |
| 60740 / 60741 | Primary matched pair and source of automatic GMD bin boundaries |
| 60742 / 60743 | Additional pair when `FILTER_60742_NM = 200`. The ROI notebook records a 205 nm label in the run table. Confirm the wheel position and logbook before treating it as a matched-filter pair. |
| 60744 / 60743 and 60744 / 60745 | Earlier and later reference choices for 60744 |
| 60741, 60743, 60745 | Independent sheet-out comparisons for the apparent absorbance null and drift |

Each side is restricted to the common observed **absolute** GMD range within a bin. The estimator pools signed YAG sums and sums of GMD before division, then forms `A = −log10(Y_on/Y_off)`. For `ΔA`, subtract the lowest reliable bin within the same pair and within each bootstrap draw. One train is one observation. The integrated cross-check uses all ROI columns, while spectral ratios mask weak columns on either side. The bootstrap uncertainty describes sampling within these runs. Use the reference nulls, background variants and alternate reference pairs to assess acquisition-to-acquisition variation.

| Control | Current setting and options |
| --- | --- |
| Run and exposure checks | `SHEET_IN`, `SHEET_OUT`, `BACKGROUND_RUNS`, `FILTER_60742_NM`, `CAMERA_EXPOSURE_VERIFIED` and `BACKGROUND_VERIFIED`. Recheck them for a new acquisition. `REFERENCE_DURATION_MIN = 18` cuts 60745 relative to the file-1 DAQ clock. The ROI preview uses a separate 20 min window on its own timing origin. |
| Signal and background | `SIGNAL = "static_main"` subtracts the matching mean dark and sums Main. The method prefixes are `raw`, `static`, `strip_local`, `strip_outer`, `static_local` and `static_outer`. Pair a prefix with `main`, `wide` or `rectangle` in the resolved notebook. The last two methods subtract the static image and then a per-frame interpolated residual background. |
| Spatial acceptance | Main ellipse centre/radii are `(120.3, 69.8)` and `(4.0, 6.5)`. Wide uses `(121.3, 70.5)` and `(6.2, 7.5)`. `RECTANGLE_ROI = (116, 125, 65, 74)` is a similar-area alternative to Main. `MOMENT_ROI = (100, 143, 53, 90)` is the larger window for horizontal/vertical profiles and beam centre and RMS widths. The moments use positive dark-subtracted weights and the `MIN_MOMENT_ADU` cut. `OFF_SPOT` is a background control. Rectangles are half-open in `(x0, x1, y0, y1)` order. |
| Intensity bins and precision | `GMD_EDGES = None` uses five shared bins between the 1st and 99th percentiles of the primary pair. Supply explicit increasing edges to compare acquisitions on fixed exposure intervals. Defaults are 30 frames and five blocks per side, 100 train-ID block length and 400 bootstrap draws. `MIN_COLUMN_FRACTION = .05` controls the spectral mask. |
| Effective bunch GMD | `EFFECTIVE_GMD_TOTAL_RANGE = None` uses the middle total-GMD bin in the resolved notebook. Supply `(low, high)` for a specific interval. Split at the pooled median of `sum(g²)/sum(g)` and check common total-GMD support across the four groups. Compare actual exposures, time, spot shape and reference nulls before attributing a difference to pulse-level absorption. |
| Profile overlays | Set one effective `PROFILE_DIAG_RUNS` assignment in Section 7 for all six runs, sheet-in only or sheet-out only. The last active assignment currently selects 60741, 60743 and 60745. `PROFILE_DIAG_EDGES`, `PROFILE_DIAG_N_BINS`, `PROFILE_DIAG_MIN_FRACTION` and `PROFILE_DIAG_MIN_SNR` control the shared intervals and display masks. The plots compare ADU/frame, GMD-normalised profiles, unit-area shape and change from each run’s low-GMD profile. |
| Energy axis | `TRANSFERRED_CALIBRATION` defaults to `(-1.583652, 120.22624, 525.9)` in eV/pixel, pixel and eV. For independent `PIXEL_ENERGY_ANCHORS`, set the transferred tuple to `None`. Clear both for the pixel axis. `RESOLUTION_LINE` takes centre and FWHM in pixels from a narrow reference. |

**Validation and interpretation.** The resolved notebook documents a two-file Maxwell smoke test with relaxed coverage thresholds and checks against constructed spectra. Saved outputs also show scalar/profile agreement for sample and sheet-out pairs. The integrated notebook documents direct checks of 12 matched frames from 60740 on Maxwell. The saved OPIS check gives raw medians near 175.0 eV for 60741/60743 and nominal fundamental 175.3 eV. `OPIS_HARMONIC` is unset, so the static energy axis remains tied to the nominal 525.9 eV anchor. These results establish coverage and numerical checks. Reproducible nonlinear water absorption still requires a contrast that survives the matched sheet-out nulls, ROI/background choices and camera response checks.

**Second static dataset.** For the 60752/60753 post-grating pair and shared XFEL-closed dark 60756, start with the dedicated ROI preview in Section 10. The current [yag_camera_xas_static_resolved_secondset.ipynb](analysis/notebooks/yag_camera_xas_static_resolved_secondset.ipynb) has the same cell sources as the first resolved notebook, including the first set’s runs, ROI coordinates, fixed pair definitions and uint8/255 ADU clipping logic. The second-set preview records uint16 frames. Adapting the resolved calculation to this pair still requires updating the loader, extraction geometry, comparisons and calibration for the new camera setting.

## 8. Resolved YAG absorption across an undulator scan

[yag_camera_xas_scan_resolved.ipynb](analysis/notebooks/yag_camera_xas_scan_resolved.ipynb) applies the resolved estimator to the 100-slot **hall-GMD** scans. Start with **60731 sheet-on / 60734 sheet-off** at 200 nm Al. The maps show numerator and reference yield, apparent `A` and `ΔA` for one absolute train-GMD interval. The vertical axis is the nominal incident third harmonic. The horizontal axis is the dispersed camera photon energy, or camera x pixel with calibration disabled. Each incident-energy row uses its own matched populations. Missing coverage remains blank. The lineouts show how the spectrum and absorbance change across GMD bins at a selected incident energy, as in the static notebook.

| Control | Current setting and options |
| --- | --- |
| Pairs and energy grid | `PAIRS` maps labels to `(numerator, reference)` and `VIEW_PAIR` selects the maps and detailed lineouts. The current notebook uses `STEPS_EV = np.arange(528.0, 534.01, 0.3).round(2)`. Use `None` to discover recorded plateaus or supply an explicit grid for another scan. Pair calculations require a shared setpoint after assignment. `STEP_TOL_EV = 0.06`, `SETTLE_TRAINS = 20`, `MIN_DWELL_TRAINS = 50`. |
| Monitor and extraction | `EXPECTED_BUNCHES = 100`, `REQUIRE_POSITIVE_SLOTS = True`. Setting it to `False` admits recorded zeros, with the remaining finite/nonnegative and positive-total requirements still applied. `MAIN_ROI = (105, 135, 57, 85)`. `WIDE_ROI` and `TIGHT_Y` test spatial acceptance. `OFF_SPOT` and the side strips diagnose residual signal. |
| Background | `METHOD = "strip_local"` subtracts a per-frame linear model from left/right strip means. Alternatives include `raw`, `strip_outer`, `static`, `static_local` and `static_outer`. The static variants require `BACKGROUND_RUNS` for each included scan. The current mapping is 60731 → 60738 and 60734 → 60739. These darks are from later runs. Verify exposure, gain and residuals before using them for the old scans. |
| GMD bins and maps | Use increasing absolute `GMD_EDGES` for fixed bins. With `None`, the active `GMD_PERCENTILES` in Section 4 overrides the earlier `N_GMD_BINS` calculation and makes five pooled quintiles. `MAP_GMD_BIN = 4` and `MAP_REFERENCE_BIN = 1` are zero-based. The map uses the same reference index across rows. A missing reference leaves that row of `ΔA` blank. |
| Lineouts | Edit `LINEOUT_EV` in the plotting cells in Section 5, which redefine the value at the top. The final multi-energy cell uses 530.7, 531.3 and 531.9 eV. A request at 532.0 eV misses the current grid within tolerance. `LINEOUT_REFERENCE_BIN = 0` selects the first bin. Use `None` to take the lowest usable bin at each energy. `SECOND_LOWEST_BIN = 1` provides a second baseline comparison. The diagnostics below use the `lineouts` from the last plotting cell run. |
| Calibration and precision | `CALIBRATION_RUN = 60734` fits a Gaussian with a local linear baseline on the reference profile and fits the peak position against the nominal scan energies. Set it to `None` for pixels when `TRANSFERRED_CALIBRATION` is also `None`. The lineout checks compare 100 and 300 train-ID blocks. `EFFECTIVE_GMD_TOTAL_RANGE` can override the map bin for the four-group effective-GMD test. |

The full-density defaults are `MAX_FILES = None`, `TRAIN_STEP = 1`. A light real-data replay uses stride 3, with all files retained to cover the energy range. Start with the accepted frame and block counts and the actual GMD means on each side. The final sections show the independent scalar check, integrated scan, raw and corrected response, time dependence, spot moments and effective-GMD comparisons. A shifted or broadened spectrum can make lobes in spectral absorbance even when the integrated change is small.

**Validation.** The original implementation ran sequentially on Maxwell at stride 3 and recovered 21 common settings, populated the 531.3 eV lineout, passed the integrated cross-check and fitted −1.575 eV/pixel. The current notebook’s saved outputs show 25,566 and 25,967 accepted frames on the explicit common grid, zero clipping in the extraction band and a fit of −1.5742 eV/pixel with 0.087 eV RMS setpoint residual. Those are saved outputs from the later notebook state. No fresh full-density rerun was performed for this handover.

The older [yag_camera_xas.ipynb](analysis/notebooks/yag_camera_xas.ipynb) remains the place for scalar comparisons, filter-dependent effects and train-paired YAG/Gotthard diagnostics. Its [wide scan variant](analysis/notebooks/yag_camera_xas_long.ipynb) uses 60727/60728 and 525–537 eV in 0.75 eV steps. The [fine grid variant](analysis/notebooks/yag_camera_xas_long_fine.ipynb) uses the 528–534 eV grid in 0.30 eV steps. Keep the 400 nm and 200 nm pairs separate when estimating absorption. The corresponding [Gotthard scan](analysis/notebooks/water_undulator_scan.ipynb), [wide scan](analysis/notebooks/water_undulator_scan_long.ipynb) and [fine-analysis variant](analysis/notebooks/water_undulator_scan_long_fine.ipynb) retain the earlier detector analysis. [gotthard_signal_optimisation.ipynb](analysis/notebooks/gotthard_signal_optimisation.ipynb) compares pedestal, ROI width and bunch-window choices on the same-filter, same-position 60724/60726 reference pair. Start with `STABILITY_PAIR`, `DIAGNOSTIC_EV`, `FIXED_ROI`, `ROI_WIDTHS` and `BUNCH_WINDOWS`. Keep detector-position groups separate.

## 9. YAG pixel-to-energy calibration

[yag_camera_energy_calibration.ipynb](analysis/notebooks/yag_camera_energy_calibration.ipynb) reads accepted train IDs and setpoints from a YAG scan cache, then samples the original images. It sums over y in `PROFILE_ROI`, fits subpixel x positions along the moving peak and re-anchors the dispersion at the mean peak of a static sheet-out reference. The earlier [yag_test.ipynb](analysis/notebooks/yag_test.ipynb) fits the 60734 scan directly with dark 60735 and stores coefficients in notebook variables. Its saved rounded equation is `E(x) = 718.80 − 1.57*x` for full-frame x pixels. The calibration notebook prints a tuple for manual transfer. The resolved scan notebook fits its own axis in memory.

- For `SCAN_RUN = 60734`, use the corrected `SCAN_STEPS_EV` grid of **528–534 eV in 0.30 eV steps** (21 plateaus). For the 60728 wide scan, change both the run and grid to 525–537 eV in 0.75 eV steps and check the geometry.
- With `SCAN_CACHE = None` the notebook requires exactly one matching cached run. Enter the matching cache path if there are several, or generate a matching cache via Section 6 if absent. `SCAN_STRIDE`, `MIN_FRAMES_PER_STEP`, `LOCAL_HALF_WIDTH` and `SCAN_FIT_RANGE_EV` control coverage and the fit.
- `ANCHOR_RUN = 60741`, `CHECK_RUN = 60743`, `BACKGROUND_RUN = 60739`, `ANCHOR_EV = 525.9`. `SUBTRACT_SCAN_BACKGROUND` toggles use of that later mean dark on the older scan. The Gaussian still includes a local linear baseline. `PEAK_METHOD` accepts `"gaussian"` or `"centroid"`. Use the same definition for scan and anchor.
- Inspect the ridge, peak windows and fit residuals before copying `TRANSFERRED_CALIBRATION`. The earlier 21-plateau sparse fit gave −1.58365 eV/pixel with 0.123 eV RMS residual. The historical −1.74144 eV/pixel fit used only five overlapping plateaus on the earlier coarse grid. The static resolved tuple uses the 21-plateau slope. The 525.9 eV anchor is nominal and below the 60734 scan range. Pixel spacing and fit residuals describe different quantities from instrument resolution.

## 10. Camera ROI, background and GMD checks

| Notebook | What to set and what to inspect |
| --- | --- |
| [yag_camera_roi.ipynb](analysis/notebooks/yag_camera_roi.ipynb) | Set `RUN` (currently 60725), `N_PREVIEW`, `DISPLAY_MAX_ADU` and `ROI` for frame and train-ID coverage across a scan. The later cells use `YAG_PAIRS` for 60740/60738 and 60741/60739, `BACKGROUND_TRAIN_STEP` for mean images, and the Peak/Core/Main/Wide/Extended masks for the first static set. `ROI_CHECK_STRIDE`, `RUN_TIME_LIMIT_S` and `FRAME_BG_ROIS` control cross-run sampling, 60745’s window and off-spot patches. Compare Static, Left–Right, Above–Below and Plane corrections on the same frames. `NULL_RUNS = (60743, 60741)` tests whether the background correction transfers between independent references. |
| [yag_camera_roi_secondset.ipynb](analysis/notebooks/yag_camera_roi_secondset.ipynb) | Set `JET_IN_RUNS = (60752, 60757)`, `JET_OUT_RUNS = (60753, 60758)` and shared `DARK_RUN = 60756`. The frame preview starts with 60753 and the paired diagnostics load all four signal runs. `ACTIVE_ROIS` selects Wide and Extended. The current `SPOT_CENTER = (199, 140.)`, `EXTENDED_ROI = (170, 231, 99, 182)` and `SPOT_ZOOM = (150, 242, 90, 200)` use recorded camera coordinates. `ROI_CHECK_STRIDE = 5` controls the tunnel-GMD match sample. Check the overlays before editing `FRAME_BG_ROIS` and use `PLOT_BG_METHODS` to compare Static, Left–Right, Above–Below and Plane. `CLIP_ADU = None` uses the uint16 storage ceiling for flags. Enter the actual clipping level if verified for this setting. `BIN_SECONDS = 10` controls the pooled YAG/GMD time traces. |
| [transm_sig_yag_roi.ipynb](analysis/notebooks/transm_sig_yag_roi.ipynb) | Before-grating `/Experiment/Camera/XUV-PUMA/Transm Sig/image`. `RUNS` compares 60749 at 528 eV while viewing the before-grating YAG and 60752 at 525.9 eV while looking after the grating. The notebook uses the same Transm Sig channel in both runs for camera diagnostics. `ELLIPSES`, `EXTENDED_ROI`, `SPOT_ZOOM` and `BG_ROIS` use coordinates inside the stored 200 × 170 pixel crop. `DARK_RUNS = {}` leaves static subtraction off. 60738 and 60739 lack this camera channel. `TRAIN_STEP = 5`, `EXPECTED_BUNCHES = 400`. `PLOT_METHOD` and `CHECK_ROI` select the response and stability plots. Compare Baseline, pooled local offset, Left–Right, Above–Below and Plane. A GMD trend in a patch can indicate beam light being removed. |
| [gmd_bunch_inspection.ipynb](analysis/notebooks/gmd_bunch_inspection.ipynb) | Use before choosing the monitor or changing the bunch count. The effective selection is `RUN = 60745`, tunnel `GMD_GROUP`, `CHANNEL = 0`, `MAX_FILES = 3`. Select the hall assignment or the tunnel assignment explicitly. Check stored shape, positive fraction by slot, channel equality, train-sum distributions and a representative single train. `N_TRAINS` sets the sample for the channel comparison and `TOP_PERCENT = 5` selects the higher-sum subset for the bunch profile. |

**Saved diagnostics.** The first ROI notebook shows background-subtracted mean images and the 60743/60741 matched-bin null workflow. The second-set preview shows the 60753 uint16 layout and dark-subtracted profiles for all four signal runs. The saved stride-five tunnel-GMD check retained 2,533, 2,565, 2,437 and 2,485 frames for 60752, 60757, 60753 and 60758, respectively, with zero crop flags at the configured storage ceiling. The Transm Sig preview records peak values of 2,620 ADU for 60749 and 68 ADU for 60752 in Extended, with 112 and 1,269 GMD-matched valid frames, respectively. These settings differ in photon energy and YAG position. The bunch-inspection output shows `(train, 8, 400)` arrays and 400 positive slots for each of 1,168 sampled tunnel-channel-0 trains from 60745. Slot population establishes monitor coverage in those files. Camera gate timing and the monitor response to light reaching the sheet require their own checks. These diagnostics were reviewed from notebook source and saved outputs for this handover.

## 11. Next analysis checks

1. **Establish the reproducible static contrast.** Begin with 60740/60741 and the 60741/60743 and 60743/60745 sheet-out nulls. Check the 60742 filter setting and assess sensitivity to the 60745 cutoff. Compare signed integrated absorbance and spectra across ROI/background variants, alternate low-GMD references and block lengths. Check effective-GMD contrasts against actual matched exposures and beam shape.
2. **Finish the second-set resolved setup.** Verify the uint16 camera layout, actual clipping level, dark 60756 compatibility and shared signal ROI on 60752/60753. Verify the camera gate and monitor coverage, then adapt the resolved notebook to that pair and determine the pixel-energy mapping for the new geometry. The before-grating Transm Sig commissioning runs have different settings. Assess train-aligned incident-monitor performance on comparable acquisitions before using Transm Sig for transmission normalisation.
3. **Check the scan and calibration on matched settings.** Start with 60731/60734 and inspect coverage, reference-bin sensitivity and off-spot residuals. Use the complete 60734 grid for the transfer fit and document the adopted anchor and residual. For filter comparisons use separate matched-filter pairs and an independent sheet-out null when available. Compare detector backgrounds and registration before revisiting paired Gotthard diagnostics.
4. **Verify 400-slot acquisition conditions for each new setting.** Check raw slot coverage, camera exposure, clipping and monitor response. The inspected 60745 files support a populated tunnel channel. Check any hall monitor independently before using it for camera normalisation. Acquire matched sheet-out references to compare drift and statistical precision before interpreting a small signal.
5. **Resume combined-H5 and liquid eTOF work when the local DAQ and decoder are available.** Verify config 2 mapping, timing alignment and liquid-arm calibration. The [historical argon calibration notebook](analysis/notebooks/etof_calibration_argon.ipynb) uses run 60538 and the gas-arm measurement. Liquid-arm argon access remains unverified.
