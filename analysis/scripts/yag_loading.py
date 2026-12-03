from pathlib import Path
import os
import sys
import time
import glob
import numpy as np
import h5py

import config as path_config

YAG_GROUP = "/Experiment/Camera/Multiplex/YAG/image"
DISPLAY_MAX_ADU = None

def load_yag(run_no, max_files, yag_roi=None, integration_axis=None, raw_dir=None, config=2):
    assert yag_roi is None or len(yag_roi) == 4 # x0, x1, y0, y1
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

    # file_offsets = np.r_[0, np.cumsum([len(ids) for ids in camera_ids_by_file])]
    # file_indices = np.searchsorted(file_offsets[1:], first_rows, side="right")
    # rows_in_file = first_rows - file_offsets[file_indices]
    masks = [np.ones_like(camera_ids_by_file[0], dtype=bool)]
    if len(camera_ids_by_file) > 1:
        masks += [[x not in set(camera_ids_by_file[i-1]) for x in camera_ids_by_file[i]] for i in range(1, len(camera_ids_by_file))]
    

    region_shape = (yag_roi[3] - yag_roi[2], yag_roi[1] - yag_roi[0]) if yag_roi is not None else image_shape
    if integration_axis is not None:
        integration_axis_array = np.array([integration_axis]).flatten()
        region_shape = tuple(region_shape[i] for i in range(len(region_shape)) if i not in integration_axis_array)
            
    rx, ry = (slice(yag_roi[0], yag_roi[1]), slice(yag_roi[2], yag_roi[3])) if yag_roi is not None else (slice(None), slice(None))
    regions = np.zeros((camera_ids.size, *region_shape), dtype=np.uint8)

    pointer = 0
    for (cfile, mask) in zip(camera_files, masks):
        with h5py.File(cfile, "r") as f:
            images = f[f"{YAG_GROUP}/value"]
            added = np.sum(mask)
            if integration_axis is not None:
                regions[pointer:pointer+added] = np.sum(images[mask, ry, rx], axis=tuple(integration_axis_array + 1))
            else:
                regions[pointer:pointer+added] = images[mask, ry, rx]
            pointer += added
    return camera_ids, regions

    # fundamental_ev, _ = read_nominal_energy(raw_files, preview_ids)
    # preview_setpoint_ev = UNDULATOR_HARMONIC * fundamental_ev