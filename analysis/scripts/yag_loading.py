from pathlib import Path
import os
import sys
import time
import glob
import numpy as np
import h5py

import config as path_config
from data_loading import _GMD_INDEX, _GMD_VALUE, _align_by_tID, _SHUTTER_VALUE, _SHUTTER_INDEX, _MPE_INDEX, _MPE_VALUE, read_nominal_energy, ExperimentData

YAG_GROUP = "/Experiment/Camera/Multiplex/YAG/image"
YAG_INDEX = YAG_GROUP + "/index"
YAG_VALUE = YAG_GROUP + "/value"
UINT8_MAX = np.iinfo(np.uint8).max
DISPLAY_MAX_ADU = None

class YAGData(ExperimentData):
    def __init__(self, *args, yag=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.yag = yag
        return

def load_raw_yag(run_no:int, config:int=2, raw_dir=None, train_length=None, max_files=None, train_step=1, yag_roi=None, integration_axis=None):
    assert yag_roi is None or len(yag_roi) == 4 # x0, x1, y0, y1
    if train_length is None:
        train_length = path_config.TRAIN_LENGTH

    train_step = max(1, int(train_step))
    
    def _file_order_key(path_str: str):
            """Sort by numeric index in ..._fileNN_... (fallback to name)."""
            name = Path(path_str).name
            if "_file" in name:
                tail = name.split("_file", 1)[1]
                num_str = tail.split("_", 1)[0]
                if num_str.isdigit():
                    return (0, int(num_str), name)
            return (1, 0, name)
    
    raw_dir = Path(raw_dir) if raw_dir is not None else Path(path_config.RAW_H5_DIR)
    pattern = str(raw_dir / f"*run{run_no}*.h5")
    h5_paths = sorted(glob.glob(pattern), key=_file_order_key)
    if not h5_paths:
        raise FileNotFoundError(f"No raw H5 files matching {pattern!r}.")
    if max_files is not None:
        h5_paths = h5_paths[:max_files]
    print(f"Loading {len(h5_paths)} raw H5 file(s) for run {run_no} "
            f"(config {config}).")

    camera_files, camera_ids_by_file = [], []
    image_shape, image_dtype = None, None
    for path in h5_paths:
        with h5py.File(path, "r") as f:
            if f"{YAG_GROUP}/value" not in f or f"{YAG_GROUP}/index" not in f:
                print(f"No YAG image/index pair in {path.name}")
                continue

            images = f[f"{YAG_GROUP}/value"]
            ids = f[f"{YAG_GROUP}/index"][:]
            if images.ndim != 3 or ids.shape != (images.shape[0],):
                raise ValueError(f"Unexpected YAG image/index shapes in {path.name}: "
                                f"{images.shape} / {ids.shape}.")
            if ids.size == 0:
                print(f"No YAG frames in {path.name}")
                continue
            if image_shape is None:
                image_shape, image_dtype = images.shape[1:], images.dtype
            if images.shape[1:] != image_shape or images.dtype != image_dtype:
                raise ValueError(f"YAG image geometry or dtype changed in {path.name}.")
            camera_files.append(path)
            camera_ids_by_file.append(ids)

    if not camera_files:
        raise RuntimeError("No camera files found")

    all_camera_ids = np.concatenate(camera_ids_by_file)
    camera_ids, first_rows = np.unique(all_camera_ids, return_index=True)
    file_steps = np.concatenate([np.diff(ids.astype(np.int64)) for ids in camera_ids_by_file])
    print(f"{YAG_GROUP}: {image_shape[0]} y × {image_shape[1]} x pixels, {image_dtype}")
    print(f"{len(all_camera_ids):,} frames in {len(camera_files)} files on "
        f"{len(camera_ids):,} distinct trains "
        f"({len(all_camera_ids) - len(camera_ids):,} repeated train IDs).")
    if file_steps.size:
        print(f"Within files, {np.mean(file_steps == 1):.2%} of consecutive stored frames "
          "are one train ID apart.")
    
    region_shape = (yag_roi[3] - yag_roi[2], yag_roi[1] - yag_roi[0]) if yag_roi is not None else image_shape
    if integration_axis is not None:
        integration_axis_array = np.array([integration_axis]).flatten()
        region_shape = tuple(region_shape[i] for i in range(len(region_shape)) if i not in integration_axis_array)
            
    rx, ry = (slice(yag_roi[0], yag_roi[1]), slice(yag_roi[2], yag_roi[3])) if yag_roi is not None else (slice(None), slice(None))

    tID_chunks = []
    gmd_chunks = []
    mpe_chunks = []
    shutter_chunks = []
    yag_chunks = []

    for path in camera_files:
            print(f"  reading {Path(path).name}")
            with h5py.File(path, "r") as f:
                master_tID = f[YAG_INDEX][...][::train_step]
                n = master_tID.shape[0]
                tID_chunks.append(master_tID.astype(np.float64))
    
                # GMD: dataset is (n_trains, 8, m_raw); keep channel 0 (intensity).
                gmd_idx = f[_GMD_INDEX][...]
                m_raw = f[_GMD_VALUE].shape[2]
                m = min(m_raw, train_length)
                gmd_slice = f[_GMD_VALUE][:, 0, :m]      # (n_gmd, m)
                gmd_buf = np.full((n, train_length), np.nan, dtype=np.float32)
                matched, src_pos = _align_by_tID(gmd_idx, master_tID)
                if matched.any():
                    gmd_buf[matched, :m] = gmd_slice[src_pos].astype(np.float32)
                gmd_chunks.append(gmd_buf)
    
                # MPE: scalar per train.
                mpe_idx = f[_MPE_INDEX][...]
                mpe_val = f[_MPE_VALUE][...]
                mpe_buf = np.full(n, np.nan, dtype=np.float32)
                matched, src_pos = _align_by_tID(mpe_idx, master_tID)
                if matched.any():
                    mpe_buf[matched] = mpe_val[src_pos].astype(np.float32)
                mpe_chunks.append(mpe_buf)
    
                # Fast shutter: per-pulse samples -> one level per train.
                shutter_buf = np.full(n, np.nan, dtype=np.float32)
                if _SHUTTER_INDEX in f and _SHUTTER_VALUE in f:
                    sh_val = f[_SHUTTER_VALUE][...].astype(np.float64)
                    sh_val = np.nanmean(sh_val.reshape(sh_val.shape[0], -1), axis=1)
                    matched, src_pos = _align_by_tID(f[_SHUTTER_INDEX][...], master_tID)
                    shutter_buf[matched] = sh_val[src_pos]
                shutter_chunks.append(shutter_buf)
    
                
                yag_buf = np.full((n, *region_shape),
                                    UINT8_MAX, dtype=np.uint8)
                
                matched, src_pos = _align_by_tID(f[YAG_INDEX][...], master_tID)
                dset = f[YAG_VALUE]
                if integration_axis is not None:
                    yag_buf[matched] = np.sum(dset[src_pos, ry, rx], axis=tuple(integration_axis_array + 1))
                else:
                    yag_buf[matched] = dset[src_pos, ry, rx]
                
                yag_chunks.append(yag_buf)
    
    tID = np.concatenate(tID_chunks)
    gmd = np.concatenate(gmd_chunks)
    mpe = np.concatenate(mpe_chunks)
    shutter = np.concatenate(shutter_chunks)
    yag = np.concatenate(yag_chunks)
    
    # Consecutive raw files can overlap by a few trains: keep the first
    # occurrence of each train ID.
    _, first = np.unique(tID, return_index=True)
    if len(first) < len(tID):
        keep = np.sort(first)
        print(f"  dropped {len(tID) - len(keep)} duplicate train(s) at file boundaries")
        tID, gmd, mpe, shutter, yag = tID[keep], gmd[keep], mpe[keep], shutter[keep], yag[keep]
    

    n_total = tID.shape[0]
    z = np.full((n_total, train_length), np.nan, dtype=np.float32)
    between_tdc_files = np.zeros(n_total, dtype=bool)
    nominal_energy, _ = read_nominal_energy(list(h5_paths), tID)

    print(f"Loaded {n_total} trains x {train_length} bunches")

    return YAGData(
        config=config,
        tID=tID,
        gmd=gmd,
        mpe=mpe,
        z=z,
        between_tdc_files=between_tdc_files,
        yag=yag,
        shutter=shutter,
        nominal_energy=nominal_energy,
    )

    # fundamental_ev, _ = read_nominal_energy(raw_files, preview_ids)
    # preview_setpoint_ev = UNDULATOR_HARMONIC * fundamental_ev