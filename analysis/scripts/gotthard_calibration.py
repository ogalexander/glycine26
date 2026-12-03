import numpy as np
from scipy.signal import find_peaks
from scipy.linalg import lstsq
from scipy.optimize import curve_fit

def gaussian(x, mu, sigma, a):
    return a * np.exp(-(x - mu)**2/ (2 * sigma**2))

def fit_gaussian(spec):
    return curve_fit(gaussian, np.arange(len(spec)), spec, p0=[np.argmax(spec), 15, np.max(spec)], bounds=([-np.inf, 0, 0], [np.inf, np.inf, np.inf]))[0]

def gotthard_energies(experiment_data, height=50, vls_roi=None):
    dark = np.mean(experiment_data.vls[~np.isfinite(experiment_data.gmd)], axis=0)
    assert len(dark) == experiment_data.vls.shape[-1]
    vls = experiment_data.vls - dark
    nom_es = np.unique(experiment_data.nominal_energy)
    split_idx = [experiment_data.nominal_energy == g for g in nom_es]
    # TODO option to use a gaussian fit for peak position and uncertainties
    if vls_roi is not None:
        peak_data = {e : fit_gaussian(np.nanmean(vls[g], axis=(0,1))[slice(*vls_roi)])[0] + vls_roi[0] for e,g in zip(nom_es, split_idx)}
    else:    
        peak_data = {e : find_peaks(np.mean(vls[g], axis=(0,1)), height=height) for e,g in zip(nom_es, split_idx)}
        # TODO uncertainties in peak positions using peak widths
        peak_data = {k : v[0][np.argmax(v[1]["peak_heights"])] for k,v in peak_data.items()}
    energies, peaks = tuple(zip(*peak_data.items()))
    """ 
    Fit peak position as a function of energy because we assume nominal energy is exact so make it easier 
    to include uncertainty in peak positions
    """
    A = np.hstack((np.ones((len(energies), 1)), np.array(energies).reshape(-1, 1)))
    inv_int, inv_slope = lstsq(A, np.array(peaks))[0]
    return -inv_int/inv_slope, 1/inv_slope
