import matplotlib.pyplot as plt
import matplotlib as mpl
#plt.rcParams['svg.fonttype'] = 'none'
#plt.rcParams['font.family'] = 'sans-serif'
#plt.rcParams['font.sans-serif'] = ['Helvetica', 'Helvetica Neue', 'Arial', 'DejaVu Sans']
#plt.rcParams['pdf.fonttype'] = 1
#plt.rcParams['ps.fonttype'] = 1
#mpl.rcParams['pdf.use14corefonts'] = True
#plt.rcParams["ps.useafm"] = True
mpl.rcParams['text.usetex'] = True
mpl.rcParams['text.latex.preamble'] = r"\usepackage{amsmath}"
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times']

from matplotlib_inline.backend_inline import set_matplotlib_formats
set_matplotlib_formats('svg')

from matplotlib import rcParams
#from tol_colors import tol_cmap, tol_cset

FIG_WIDTH = 3.25  # width of figure in inches

TINY_SIZE = 6
SMALL_SIZE = 8
MEDIUM_SIZE = 10
BIGGER_SIZE = 12

plt.rc('font', size=TINY_SIZE)  # controls default text sizes
plt.rc('axes', titlesize=SMALL_SIZE)#, titleweight='bold')  # fontsize of the axes title
plt.rc('axes', labelsize=TINY_SIZE)  # fontsize of the x and y labels
plt.rc('xtick', labelsize=TINY_SIZE)  # fontsize of the tick labels
plt.rc('ytick', labelsize=TINY_SIZE)  # fontsize of the tick labels
plt.rc('legend', fontsize=TINY_SIZE)  # legend fontsize
plt.rc('figure', titlesize=SMALL_SIZE)  # fontsize of the figure title

rcParams['axes.spines.top'] = False
rcParams['axes.spines.right'] = False

PLOT_FOLDER = 'examples/figs/'  # folder path to save plots