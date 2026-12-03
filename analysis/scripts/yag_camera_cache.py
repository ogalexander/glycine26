"""Read or cache per-train camera ROI measurements for the water scans."""

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

from data_loading import _GMD_INDEX, _GMD_VALUE, _align_by_tID, read_nominal_energy

# Bump when the cached extraction, train matching or setpoint lookup changes.
CACHE_VERSION = 1
CACHE_ARRAYS = ("ids", "gmd", "signal", "fundamental_ev", "counts")


def _source_manifest(paths):
    sources = []
    for path in paths:
        stat = path.stat()
        sources.append((str(path), stat.st_size, stat.st_mtime_ns))
    return sources


def _read_yag_run(run, paths, roi, backgrounds, expected_bunches, train_step, chunk_trains, yag_group):
    x0, x1, y0, y1 = roi
    band_x0 = min(left[0] for left, right in backgrounds)
    band_x1 = max(right[1] for left, right in backgrounds)
    roi_area = (x1 - x0) * (y1 - y0)
    file_data = []
    n_sampled = n_matched = n_valid_gmd = n_saturated = 0
    for path in paths:
        with h5py.File(path, "r") as f:
            keys = (f"{yag_group}/index", f"{yag_group}/value", _GMD_INDEX, _GMD_VALUE)
            if any(key not in f for key in keys):
                print(f"Skipping {path.name}: missing camera or hall GMD.")
                continue
            camera_index, images, gmd_index, gmd_values = (f[key] for key in keys)
            if (images.ndim != 3 or images.dtype != np.uint8
                    or camera_index.shape != (len(images),)):
                raise ValueError(f"{path.name}: unexpected YAG image or train axis.")
            if not (0 <= y0 < y1 <= images.shape[1] and 0 <= band_x0 < band_x1 <= images.shape[2]):
                raise ValueError(f"{path.name}: ROI/background band outside the camera.")
            if (gmd_values.ndim != 3 or gmd_values.shape[0] != len(gmd_index)
                    or gmd_values.shape[2] != expected_bunches):
                raise ValueError(f"{path.name}: expected hall GMD (train, channel, {expected_bunches} bunches).")

            camera_ids = camera_index[::train_step].astype(np.int64)
            gmd_ids, first = np.unique(gmd_index[:], return_index=True)
            matched, pos = _align_by_tID(gmd_ids, camera_ids)
            gmd_bunches = gmd_values[:, 0, :][first[pos]]
            gmd_sum = np.full(len(camera_ids), np.nan)
            valid_bunches = np.all(np.isfinite(gmd_bunches) & (gmd_bunches >= 0), axis=1)
            gmd_sum[np.flatnonzero(matched)[valid_bunches]] = gmd_bunches[valid_bunches].sum(axis=1, dtype=float)
            valid = np.isfinite(gmd_sum) & (gmd_sum > 0)

            n_sampled += len(camera_ids)
            n_matched += matched.sum()
            n_valid_gmd += valid.sum()
            for start in range(0, len(camera_ids), chunk_trains):
                stop = min(start + chunk_trains, len(camera_ids))
                use = valid[start:stop]
                if not use.any():
                    continue

                band = images[start*train_step:stop*train_step:train_step,
                              y0:y1, band_x0:band_x1][use]
                saturated = np.any(band == np.iinfo(band.dtype).max, axis=(1, 2))
                n_saturated += saturated.sum()
                keep = ~saturated
                if not keep.any():
                    continue
                band = band[keep]
                raw_sum = band[:, :, x0-band_x0:x1-band_x0].sum(axis=(1, 2), dtype=float)
                signals = [raw_sum]
                for (left0, left1), (right0, right1) in backgrounds:
                    left = band[:, :, left0-band_x0:left1-band_x0].mean(axis=(1, 2))
                    right = band[:, :, right0-band_x0:right1-band_x0].mean(axis=(1, 2))
                    right_weight = (x0 + x1 - left0 - left1) / (right0 + right1 - left0 - left1)
                    background = (1 - right_weight) * left + right_weight * right
                    signals.append(raw_sum - roi_area * background)
                file_data.append(np.column_stack((camera_ids[start:stop][use][keep],
                                                  gmd_sum[start:stop][use][keep], *signals)))

    if not file_data:
        raise ValueError(f"Run {run}: no eligible YAG frames with hall GMD.")
    data = np.concatenate(file_data)
    ids, first = np.unique(data[:, 0].astype(np.int64), return_index=True)
    fundamental_ev, n_records = read_nominal_energy(paths, ids)
    if not n_records:
        raise ValueError(f"Run {run}: no logged undulator setpoints.")

    return dict(ids=ids, gmd=data[first, 1], signal=data[first, 2:],
                fundamental_ev=fundamental_ev,
                counts=np.array([n_sampled, n_matched, n_valid_gmd, n_saturated], dtype=np.int64))

def _load_cache(path, manifest, n_signals):
    with h5py.File(path, "r") as f:
        if f.attrs.get("manifest") != manifest:
            raise ValueError("Cache manifest does not match these inputs.")
        data = {key: f[key][...] for key in CACHE_ARRAYS}
    ids = data["ids"]
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not ids.size
            or np.any(ids[1:] <= ids[:-1])
            or data["gmd"].shape != ids.shape or data["fundamental_ev"].shape != ids.shape
            or data["signal"].shape != (len(ids), n_signals)
            or data["counts"].shape != (4,)):
        raise ValueError("Unexpected array shapes or train IDs in the YAG cache.")
    if (not np.all(np.isfinite(data["gmd"]) & (data["gmd"] > 0))
            or not np.isfinite(data["signal"]).all()):
        raise ValueError("Invalid GMD or camera sums in the YAG cache.")
    return data


def load_yag_run(run, paths, *, cache_dir, cache_mode, beamtime, roi, backgrounds,
                 expected_bunches, train_step, chunk_trains, yag_group):
    """Return the train arrays and indicate whether they were loaded, saved or read."""
    if cache_mode not in ("auto", "rebuild", "off"):
        raise ValueError("CACHE_MODE must be 'auto', 'rebuild' or 'off'.")

    backgrounds = tuple(backgrounds)
    if cache_mode != "off":
        sources = _source_manifest(paths)
        manifest = json.dumps({
            "version": CACHE_VERSION, "beamtime": beamtime, "run": run,
            "sources": sources, "yag_group": yag_group, "roi": roi,
            "backgrounds": backgrounds, "expected_bunches": expected_bunches,
            "train_step": train_step,
        }, sort_keys=True)
        fingerprint = sha256(manifest.encode("utf-8")).hexdigest()[:20]
        path = cache_dir / f"run{run}_{fingerprint}.h5"
        if cache_mode == "auto" and path.is_file():
            try:
                return _load_cache(path, manifest, 1 + len(backgrounds)), "cache hit"
            except (KeyError, OSError, ValueError) as exc:
                print(f"{path.name}: {exc} Recomputing this YAG run.")

    data = _read_yag_run(run, paths, roi, backgrounds, expected_bunches,
                         train_step, chunk_trains, yag_group)
    if cache_mode == "off":
        return data, "raw read"

    cache_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache_dir, prefix=f".run{run}_", suffix=".tmp",
                            delete=False) as handle:
        temp = Path(handle.name)
    try:
        with h5py.File(temp, "w") as f:
            f.attrs["manifest"] = manifest
            for name in CACHE_ARRAYS:
                f.create_dataset(name, data=data[name], compression="lzf", shuffle=True)
        if _source_manifest(paths) != sources:
            raise RuntimeError(f"Run {run}: raw files changed during the read; cache was not published.")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return data, "cache saved"
