import argparse
import numpy as np
import hashlib
import os
import copy
import textwrap
import matplotlib.pyplot as plt

from paths import CACHE_PATH
from style import IEEE_FONT_SIZE

DEFAULT_PCS = ["none", "jacobi", "sor", "ilu", "icc", "bjacobi", "asm", "gamg", "hypre"]
DEFAULT_OPERATORS = ["helmholtz", "convection_diffusion", "burgers"]
DEFAULT_SOLVERS = ["gmres", "cg", "chebyshev"]
DEFAULT_MAX_IT = 1000

CACHED_PC_EXCLUSIONS = {"burgers": ("icc",)} # due to indefinite hang

OPERATOR_LABELS = {
    "poisson": "Poisson",
    "heat": "heat",
    "convection_diffusion": "conv.-diff.",
    "helmholtz": "Helmholtz",
    "burgers": "Burgers",
}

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
    os.makedirs(dir, exist_ok=True)
    fpath = get_results_path(args, dir)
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

# ---------------------------------------------------------------------------
# Survey settings
# ---------------------------------------------------------------------------

settings = {"solver": None, "max_it": None, "outdir": None}

def configure(solver=None, max_it=None, outdir=None):
    """Tell the observers the solver name, the iteration limit, and where to write."""
    settings.update(solver=solver, max_it=max_it, outdir=outdir)

def survey_setting(name, default=None):
    return default if settings[name] is None else settings[name]

def observer_outdir(default, operator, n):
    """Where a survey-level observer writes: under the configured outdir, or else `default`."""
    return os.path.join(survey_setting("outdir", default), operator, f"n_{n}")

# ---------------------------------------------------------------------------
# Loading cached surveys
# ---------------------------------------------------------------------------

def cache_args(operator, n, pcs, solver, args):
    # Listed in the order of survey.py's parser: the cache key hashes the namespace's string form.
    return argparse.Namespace(operator=operator, n=[n], pcs=list(pcs), observers=None, solver=solver,
                              rtol=args.rtol, max_it=args.max_it, gmres_restart=args.gmres_restart,
                              outdir=None, plot=False)

def load_survey(operator, solver, args):
    """Return (history, pcs) for a cached survey, or (None, None) if there is none."""
    excluded = CACHED_PC_EXCLUSIONS.get(operator, ())
    candidates = [args.pcs, [pc for pc in args.pcs if pc not in excluded]]
    for pcs in candidates:
        key = cache_args(operator, args.n, pcs, solver, args)
        if results_exist(key, CACHE_PATH):
            history, fpath = load_results(key, CACHE_PATH)
            print(f"Loaded {operator} / {solver} from {fpath}")
            return history, pcs
    return None, None

def load_cached_survey(operator, solver, args):
    """Return (history, pcs, params_set) for a cached survey that matches the operator's
    current parameter sets, or (None, None, None) after printing why it was skipped."""
    # Imported here: solve.py imports the visualization modules, which import this one.
    from solve import parameter_gen_map

    history, pcs = load_survey(operator, solver, args)
    if history is None:
        print(f"No cached survey for {operator} / {solver} at n={args.n}, skipping.")
        return None, None, None
    params_set = parameter_gen_map[operator](args.n)
    if history.shape != (1, len(params_set), len(pcs)):
        print(f"Cached {operator} / {solver} has shape {history.shape}, which does not match "
              f"the operator's current parameter sets; skipping.")
        return None, None, None
    return history, pcs, params_set

def cached_survey_parser(description, outdir):
    """Command line shared by the tools that draw from cached surveys."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("-op", "--operators", nargs="+", default=DEFAULT_OPERATORS)
    parser.add_argument("-n", "--n", type=int, default=32, help="Grid size of the cached surveys")
    parser.add_argument("-p", "--pcs", nargs="+", default=DEFAULT_PCS)
    parser.add_argument("-s", "--solvers", nargs="+", default=DEFAULT_SOLVERS)
    parser.add_argument("-t", "--rtol", type=float, default=1e-8)
    parser.add_argument("-i", "--max-it", type=int, default=DEFAULT_MAX_IT)
    parser.add_argument("-r", "--gmres-restart", type=int, default=20)
    parser.add_argument("-O", "--outdir", default=outdir)
    return parser

# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

# NOTE: The following styles and plotting logic were written with the help of AI, 
# in-keeping with the course's AI policy.

def format_value(value):
    if isinstance(value, (float, np.floating)):
        return f"{value:.4g}"
    return str(value)

def describe(params, sep=", "):
    return sep.join(f"{key}={format_value(value)}" for key, value in params.items())

def pc_colors(pcs):
    # tab10 without its gray.
    cmap = plt.get_cmap("tab10")
    indices = [0, 1, 2, 3, 4, 5, 6, 8, 9]
    return {pc: cmap(indices[i % len(indices)]) for i, pc in enumerate(pcs)}

def solver_label(solver):
    return solver.upper() if solver else "Solver"

def save_figure(fig, directory, figname, caption):
    """Draw the caption beneath the figure and save it as PNG and PDF.

    The caption is also written to a .txt file next to the figure so it can
    be pasted into a LaTeX \\caption{} instead; pass caption=None to save
    the figure without an embedded caption.
    """
    os.makedirs(directory, exist_ok=True)
    stem = os.path.splitext(os.path.join(directory, figname))[0]
    if caption:
        # ~0.42 em average glyph width for Times
        chars_per_line = int(fig.get_figwidth() * 72 / (IEEE_FONT_SIZE * 0.42))
        # Non-breaking spaces keep each "key = value" on one line
        drawn = textwrap.fill(caption.replace(" = ", "\u00a0=\u00a0"), chars_per_line)
        fig.supxlabel(drawn, fontsize=IEEE_FONT_SIZE)
        with open(stem + ".txt", "w") as f:
            f.write(caption + "\n")
    fig.savefig(stem + ".png")
    fig.savefig(stem + ".pdf")
    plt.close(fig)
