import numpy as np
import hashlib
import os
import copy

def index_to_grid(r,n):
    """Convert a row number into a grid point."""
    return (r // n, r % n)

def deterministic_hash(input_string, length = 8):
    full_hash = hashlib.sha256(input_string.encode('utf-8')).hexdigest()
    return full_hash[:length]

# Remove entries from args that do not impact cached results
def format_cache_args(args):
    c_args = copy.deepcopy(args)
    del c_args.observers
    del c_args.outdir
    del c_args.plot
    return c_args

def get_results_path(args, dir):
    c_args = format_cache_args(args)
    fname = deterministic_hash(str(c_args))
    return os.path.join(dir, f"{fname}.npy")

def save_results(args, dir, np_arr):
    fpath = get_results_path(args, dir)
    os.makedirs(fpath, exist_ok=True)
    np.save(fpath, np_arr, allow_pickle=True)
    return fpath

def results_exist(args, dir):
    fpath = get_results_path(args, dir)
    return os.path.exists(fpath)

def load_results(args, dir):
    if not results_exist(args, dir):
        return []
    fpath = get_results_path(args, dir)
    return np.load(fpath, allow_pickle=True), fpath