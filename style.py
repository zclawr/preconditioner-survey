"""Style constants shared by survey.py and the modules in visualizations/."""

# IEEE two-column format: figure widths in inches
IEEE_COLUMN_WIDTH = 3.5
IEEE_PAGE_WIDTH = 7.16
IEEE_FONT_SIZE = 8

# Okabe-Ito colorblind-safe palette (yellow omitted: too faint on white)
OKABE_ITO = [
    "#000000",  # black
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#CC79A7",  # reddish purple
]
LINESTYLES = ["-", "--", "-.", ":"]

# rcParams for the survey-level figures (clustering, parametric performance, parametric
# spectrum). Applied with plt.rc_context only while one of them draws, so the per-system
# observers keep their own style.
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": IEEE_FONT_SIZE,
    "axes.titlesize": IEEE_FONT_SIZE,
    "axes.labelsize": IEEE_FONT_SIZE,
    "xtick.labelsize": IEEE_FONT_SIZE - 1,
    "ytick.labelsize": IEEE_FONT_SIZE - 1,
    "legend.fontsize": IEEE_FONT_SIZE - 1,
    "axes.linewidth": 0.6,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}
