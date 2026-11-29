"""
NecLab - Microscopy image analysis and data visualization tool
Main graphical interface (unified version)
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"  # Limit number of threads

import tkinter as tk
from tkinter import Menu, Grid, filedialog, FALSE, DISABLED, NORMAL, ttk, messagebox
import tkinter.font as tkfont
import customtkinter as ctk
ctk.set_appearance_mode("light")
from PIL import Image, ImageTk, ImageOps
import numpy as np
from functools import partial
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import sys
import threading
import queue
import subprocess
import json
import urllib.request

# Axes margins (in inches, not a fixed fraction of the figure) for the Multiple
# Files top line plot and bottom heatmap. Left/right are shared by both
# so a sample's x-position lines up vertically between the two regardless of
# the heatmap's colorbar taking extra space on its side. Using inches instead
# of a fixed fraction keeps the margins just large enough for their content
# (axis label, title, colorbar) instead of eating a growing chunk of the
# figure as the panel gets wider.
_MULTI_XLS_LEFT_IN = 0.62             # y-axis label + tick numbers
_MULTI_XLS_RIGHT_IN_PLAIN = 0.15      # reserved when no colorbar will be
                                       # drawn this redraw (individual scale
                                       # per sheet): just a hair of breathing
                                       # room instead of a full colorbar's worth
_MULTI_XLS_TOP_IN = 0.35              # title
_MULTI_XLS_BOTTOM_IN_LABELS = 0.85    # rotated per-sheet name labels
_MULTI_XLS_BOTTOM_IN_NOLABELS = 0.22  # no labels: just the tick marks
_MULTI_XLS_CBAR_GAP_IN = 0.15         # gap between axes and colorbar
_MULTI_XLS_CBAR_WIDTH_IN = 0.22       # colorbar width
_MULTI_XLS_CBAR_TICKLABEL_IN = 0.55    # room for its tick labels - these are
                                        # normalized values (data / minimum),
                                        # auto-ticked by matplotlib, so they
                                        # can run several digits wide (e.g.
                                        # "12.5"), not just "-1"/"0"/"1"
# Reserved on the heatmap plot when its colorbar will be drawn: exactly
# what the colorbar takes (gap + width + tick labels), not a flat guess.
# The line plot above it never draws a colorbar of its own, so it always
# uses the minimal margin instead (see _draw_multi_xls_plot) - trading
# away x-axis alignment between the two for never showing blank space on
# the line plot.
_MULTI_XLS_RIGHT_IN_CBAR = (_MULTI_XLS_CBAR_GAP_IN + _MULTI_XLS_CBAR_WIDTH_IN
                             + _MULTI_XLS_CBAR_TICKLABEL_IN)

# 'jet' with black prepended at the very bottom of the range, so the lowest
# values in the Multiple Files heatmap render as black instead of jet's dark
# blue - a smooth gradient (black -> blue -> cyan -> green -> yellow -> red).
_MULTI_XLS_HEATMAP_CMAP = mcolors.LinearSegmentedColormap.from_list(
    'jet_black', np.vstack(([[0, 0, 0, 1]], plt.cm.jet(np.linspace(0, 1, 256)))))


def _multi_xls_axes_margins(fig_width, fig_height, show_labels, reserve_colorbar):
    """(left, right, top, bottom) axes-position fractions for the Multiple
    Files line plot / heatmap figures, computed from constant margins in
    inches so the plotted area keeps expanding to fill the panel as it grows
    instead of leaving a fixed fraction of it unused. `reserve_colorbar`
    controls whether the right margin needs to fit the heatmap's colorbar
    (shared_scale on) or can shrink to a minimal margin (colorbar hidden)."""
    left = _MULTI_XLS_LEFT_IN / fig_width
    right_in = _MULTI_XLS_RIGHT_IN_CBAR if reserve_colorbar else _MULTI_XLS_RIGHT_IN_PLAIN
    right = 1 - right_in / fig_width
    top = 1 - _MULTI_XLS_TOP_IN / fig_height
    bottom_in = _MULTI_XLS_BOTTOM_IN_LABELS if show_labels else _MULTI_XLS_BOTTOM_IN_NOLABELS
    bottom = bottom_in / fig_height

    # Guard against degenerate figures (e.g. a panel dragged down to its
    # minimum height): if the fixed top/bottom margins would leave no room
    # for the plot itself, shrink them proportionally instead of handing
    # matplotlib an invalid (bottom >= top) subplot rectangle.
    min_plot_frac = 0.15
    if bottom >= top - min_plot_frac:
        total = bottom + (1 - top)
        scale = (1 - min_plot_frac) / total if total > 0 else 0
        bottom *= scale
        top = 1 - (1 - top) * scale

    return left, right, top, bottom

# ── L1 Sky Blue colour palette ────────────────────────────────────────────────
_C = {
    'bg':     '#f0f4f8',   # main background
    'panel':  '#ffffff',   # white sidebar / header panels
    'card':   '#f8fafc',   # listbox / inner card background
    'acc':    '#2563eb',   # blue accent (buttons, active tab)
    'acc2':   '#1d4ed8',   # darker blue (hover)
    'text':   '#1e293b',   # primary text
    'sub':    '#94a3b8',   # secondary / label text
    'border': '#e2e8f0',   # divider lines
}

# numpy 2.0 renamed trapz to trapezoid (trapz stays as a deprecated alias
# for now, but isn't guaranteed to survive future numpy releases).
_trapz = getattr(np, 'trapezoid', None) or np.trapz

# ── Analysis package (neclab_core) ───────────────────────────────────────────
# All analysis code lives in the neclab_core/ folder next to this file. The
# in-app updater ("Help → Check for Updates") of versions released before that
# folder existed only knew about the top-level .py files, so an install
# updated from one of them gets this file but not the folder. In that case,
# fetch the folder from the same place the updater uses before importing it.
_REPO = "sergiocruzunamia/neclabunam"
_CORE_FILES = [
    "neclab_core/__init__.py",
    "neclab_core/project.py",
    "neclab_core/stages.py",
    "neclab_core/validation.py",
    "neclab_core/formats.py",
    "neclab_core/display.py",
    "neclab_core/variability.py",
    "neclab_core/segmentation.py",
    "neclab_core/signals.py",
    "neclab_core/correlation.py",
    "neclab_core/normalization.py",
    "neclab_core/events.py",
    "neclab_core/analysis.py",
]
# Other modules added after the updater's file list was first released; an
# install updated by an older version gets this file but not these.
_ADDED_FILES = ["ui_tabs.py", "cell_signals_view.py"]


def _download_repo_files(filenames, app_dir):
    """Download `filenames` (paths relative to the repo root) from the main
    branch into app_dir, creating folders as needed. Returns a list of
    "<file>: <error>" strings for the files that failed."""
    base_url = f"https://raw.githubusercontent.com/{_REPO}/main/"
    errors = []
    for filename in filenames:
        dest = os.path.join(app_dir, *filename.split("/"))
        try:
            req = urllib.request.Request(base_url + filename, headers={"User-Agent": "NecLab-Updater/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                content = resp.read()
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "wb") as f:
                f.write(content)
        except Exception as e:
            errors.append(f"{filename}: {e}")
    return errors


def _ensure_core_package():
    """Make sure neclab_core and the other newer modules are there (see the
    comment above): download whichever of them is missing."""
    if getattr(sys, "frozen", False):
        return      # the executables bundle everything
    app_dir = os.path.dirname(os.path.abspath(__file__))

    def missing():
        return [f for f in _CORE_FILES + _ADDED_FILES
                if not os.path.isfile(os.path.join(app_dir, *f.split("/")))]

    if not missing():
        return
    errors = _download_repo_files(missing(), app_dir)
    try:
        if missing():
            raise ImportError
        import neclab_core  # noqa: F401
    except ImportError:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "NecLab - Missing Files",
            "Some of NecLab's files are missing and could not be downloaded.\n\n"
            + ("\n".join(errors) + "\n\n" if errors else "")
            + "Download the latest version of NecLab from GitHub, or run 'git pull'."
        )
        root.destroy()
        sys.exit(1)


_ensure_core_package()

from neclab_core import analysis as core_analysis
from neclab_core import correlation as core_correlation
from neclab_core import display as core_display
from neclab_core import events as core_events
from neclab_core import normalization as core_normalization
from neclab_core import stages as core_stages
from neclab_core import project as core_project
from neclab_core.project import Project
from neclab_core import validation as core_validation
from neclab_core.validation import ValidationError

# Local modules
from variability_functions import (show_variability_analysis, get_variability_methods,
                                   open_detection_window, ask_choice, show_warnings)
from corr_dendo_functions import load_correlation_matrix, plot_time_series
from ui_tabs import BAR_ACTIVE, BAR_BG, BAR_BORDER, add_tab, register_stage_tab
from cell_signals_view import CellSignalsView
from multi_xls_helpers import pick_files_and_sheets, load_selected_sheets, common_column_names
from image_loader import ask_recording_path, load_recording
from image_processing import mask_to_pil



class NecLabApp:
    """Main class of the NecLab application - Unified version."""

    # Parameter specs for each Peak Finder method (used by the parameter
    # dialog and the per-method params cache in the Multiple Files tab).
    # Shared with the correlation window (stage 5 events): neclab_core.events.
    _PEAK_PARAM_SPECS = core_events.PEAK_METHODS

    def __init__(self, root):
        self.root = root
        self.root.title("NecLab - Image and Data Analysis")
        self.root.tk.call('tk', 'windowingsystem')
        self.root.option_add('*tearOff', FALSE)

        # Configure window size (90% of the screen)
        self.screen_width = self.root.winfo_screenwidth()
        self.screen_height = self.root.winfo_screenheight()
        self.width = int(self.screen_width * 0.9)
        self.height = int(self.screen_height * 0.9)
        self.root.geometry(f"{self.width}x{self.height}")

        # State variables - Images
        # img_original is the raw stack as loaded. It is never modified: all
        # display adjustments (brightness, contrast, auto contrast, threshold
        # preview) are applied to a copy of the current frame only, so the
        # variability analysis always runs on the raw data. img_array is kept
        # as an alias for code that still uses that name.
        self.img_original = None
        self.img_array = None
        self.img_display_range = (0.0, 255.0)  # raw value range mapped to 0-255 for display
        self.auto_contrast_var = tk.BooleanVar(value=False)  # display-only auto contrast

        # State variables - Project (the pipeline's state for one recording,
        # saved to a .neclab folder; see neclab_core/project.py)
        self.project = Project()
        self.project.add_listener(self._on_project_changed)
        self.detection_windows = []     # open cell detection tabs (they report to the project)
        # Views opened as tabs (ui_tabs.Tab), one of each kind at a time
        self.corr_matrix_tab = None     # a loaded / the project's correlation matrix
        self.cell_signals_view = None   # Cell Signals: stage 5, one cell at a time
        self._signals_analyzer = core_analysis.Analyzer()   # stage 5 of signals loaded from a file
        self.time_series_tab = None     # Visualization → Time Series
        self.histogram_tab = None       # Image → Histogram
        self.binarize_tab = None        # Image → Binarize
        self.status_window = None       # the pipeline sidebar (parent for its dialogs)
        self._status_tree = None
        self.sidebar_visible_var = tk.BooleanVar(value=True)

        # State variables - Multiple Files tab (multiple .xls files)
        self.multi_xls_tab = None
        self.multi_xls_datasets = []
        self.multi_xls_common_columns = []
        self.multi_xls_column_listbox = None
        self.multi_xls_show_labels_var = tk.BooleanVar(value=False)
        self.multi_xls_smoothing_var = tk.BooleanVar(value=True)
        self.multi_xls_smoothing_points_var = tk.IntVar(value=2)
        self.multi_xls_shared_scale_var = tk.BooleanVar(value=True)
        # None = auto (per-sheet or shared-scale range, per the checkbox
        # above); (min, max) = manual override set via "Color Limits
        # (Heatmap)...", applied to every sheet's heatmap image.
        self.multi_xls_heatmap_manual_range = None
        # 'local': min of this column, within each sheet (default). 'sheet':
        # min across all columns of each sheet (matches the heatmap's
        # normalization). 'column_global': min of this column pooled across
        # every loaded sheet, so all sheets share one divisor.
        self.multi_xls_norm_mode_var = tk.StringVar(value='local')
        self.multi_xls_xlim = None
        self.multi_xls_ylim = None
        self.multi_xls_plot_frame = None
        self.multi_xls_fig = None
        self.multi_xls_current_column = None
        self.multi_xls_current_index = None
        self.multi_xls_heatmap_frame = None
        self.multi_xls_heatmap_fig = None
        self._multi_xls_plot_resize_job = None
        self._multi_xls_heatmap_resize_job = None
        self._multi_xls_sash_dragging = False
        # Cache the expensive per-sheet data processing (interpolation,
        # normalization, smoothing / heatmap normalization) so a
        # resize-triggered redraw - which doesn't change any of that, only
        # the figure size - can skip straight to replotting instead of
        # redoing it from scratch. Keyed so loading new files, changing the
        # selected column, or toggling any relevant setting invalidates it.
        self._multi_xls_series_cache_key = None
        self._multi_xls_series_cache = None
        self._multi_xls_heatmap_matrices_cache_key = None
        self._multi_xls_heatmap_matrices_cache = None
        self.multi_xls_menu_grafica = None
        self.multi_xls_menu_datos = None
        self.multi_xls_class_row = None
        self.multi_xls_plot_placeholder = None
        self.multi_xls_heatmap_placeholder = None
        # Each plot's canvas/figure/axes are created only once and reused on
        # every redraw (instead of being destroyed and recreated each time),
        # and the size is updated with forward=False: this way Tk is never
        # told to resize the canvas widget, which is what triggered a new
        # <Configure> event on every redraw and caused an infinite redraw
        # loop.
        self._multi_xls_plot_canvas = None
        self._multi_xls_plot_ax = None
        self._multi_xls_heatmap_canvas = None
        self._multi_xls_heatmap_ax = None
        self._multi_xls_heatmap_colorbar = None
        self.multi_xls_classes = []           # names available for classifying sheets (cosmetic)
        self.multi_xls_sheet_class_var = {}    # sheet label -> tk.StringVar with the chosen classification
        self.multi_xls_class_combos = {}       # sheet label -> ttk.Combobox (positioned over its segment)
        self.multi_xls_classifications = {}    # col_index -> {sheet label -> saved classification}
        self._multi_xls_syncing_class_row = False

        # State variables - Multiple Files tab: Peak Finder / Smoothing points overlay
        self.multi_xls_peak_method_var = tk.StringVar(value='None')
        self.multi_xls_peak_method_combo = None
        self.multi_xls_peak_method_params = {}  # saved params per method name
        self.multi_xls_show_smoothing_points_var = tk.BooleanVar(value=True)
        self.multi_xls_show_auc_var = tk.BooleanVar(value=False)
        self.multi_xls_show_sccd_var = tk.BooleanVar(value=False)

        # State variables - Multiple Files tab: Correlation + Selection
        self.multi_xls_corr_method_var = tk.StringVar(value='pearson')
        self.multi_xls_show_corr_labels_var = tk.BooleanVar(value=True)
        self.multi_xls_selection_listbox = None
        self.multi_xls_selection_indices = []
        self.multi_xls_correlation_frame = None
        self._multi_xls_corr_fig = None
        self._multi_xls_corr_df = None
        self.btn_multi_xls_add_sel = None
        self.btn_multi_xls_remove_sel = None
        self.multi_xls_right_paned = None
        # Middle (heatmap) and bottom (correlation) panes are hidden by
        # default - only the top line plot shows until one of these View
        # menu checkboxes is turned on.
        self.multi_xls_show_heatmap_var = tk.BooleanVar(value=False)
        self.multi_xls_show_correlation_var = tk.BooleanVar(value=False)

        # State variables - Dendrogram tab
        self.dendo_tab = None
        self.dendo_column_listbox = None
        self.dendo_selection_listbox = None
        self.dendo_selection_indices = []
        self.dendo_plot_frame = None
        self.dendo_top_frame = None
        self.dendo_bottom_frame = None
        self.dendo_fig = None
        self.dendo_signal_fig = None
        self.dendo_current_column = 0
        self._dendo_mouse_click = False
        self.btn_dendo_add_sel = None
        self.btn_dendo_remove_sel = None
        self.btn_dendo_save_img = None
        self.btn_dendo_save_csv = None

        # Build the interface
        self._create_menu()
        self._create_layout()

        # Handle window close to release the entire process
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.root.lift()
        self.root.focus_force()

    def _on_close(self):
        """Fully close the application, releasing all resources."""
        if self._project_has_unsaved_changes():
            if not self._confirm_discard_project("exiting"):
                return
        elif not messagebox.askokcancel("Exit", "Do you want to exit NecLab?"):
            return
        plt.close('all')
        self.root.quit()
        self.root.destroy()
        sys.exit(0)

    # ==================== MENU ====================

    def _create_menu(self):
        """Create the unified menu bar."""
        self.menu_bar = Menu(self.root)
        self.root.config(menu=self.menu_bar)

        # File menu
        self.menu_archivo = Menu(self.menu_bar, tearoff=False)
        self.menu_bar.add_cascade(menu=self.menu_archivo, label="File")
        self.menu_archivo.add_command(label="New Project", command=self.new_project)
        self.menu_archivo.add_command(label="Open Project...", command=self.open_project)
        self.menu_archivo.add_command(label="Save Project", accelerator="Ctrl+S", command=self.save_project)
        self.menu_archivo.add_command(label="Save Project As...", command=self.save_project_as)
        self.menu_archivo.add_checkbutton(label="Show Pipeline Sidebar", variable=self.sidebar_visible_var,
                                          command=self._toggle_sidebar)
        self.menu_archivo.add_separator()
        self.menu_archivo.add_command(
            label="Open Recording (OME-TIFF / TIFF / NPY)...",
            accelerator="Ctrl+O",
            command=self.open_ometiff_file
        )
        # Enter the pipeline at a later stage by loading that stage's data.
        self.menu_etapas = Menu(self.menu_archivo, tearoff=False)
        self.menu_archivo.add_cascade(label="Open Pipeline Stage", menu=self.menu_etapas)
        self.menu_etapas.add_command(label="2-4 · Map, Mask or Cells (detected from the file)...",
                                     command=self.open_detection_input)
        self.menu_etapas.add_command(label="5 · Signals (.csv / .xlsx / .npy)...",
                                     command=self.open_signals_stage)
        self.menu_etapas.add_command(label="6 · Correlation Matrix (.csv / .xlsx)...",
                                     command=self.load_correlation_matrix_wrapper)
        self.menu_archivo.add_separator()
        self.menu_archivo.add_command(
            label='Open Data Files (.npy / .xls / .csv)',
            command=self.open_multiple_xls_files,
            state=NORMAL
        )
        self.menu_archivo.add_command(
            label='Load Correlation Matrix',
            command=self.load_correlation_matrix_wrapper,
            state=NORMAL
        )
        self.menu_archivo.add_separator()
        self.menu_archivo.add_command(
            label="Exit",
            command=self._on_close
        )

        # Image menu
        self.menu_imagen = Menu(self.menu_bar, tearoff=False)
        self.menu_bar.add_cascade(menu=self.menu_imagen, label="Image")
        self.menu_imagen.add_checkbutton(
            label="Auto Contrast",
            variable=self.auto_contrast_var,
            command=self._update_image_display,
            state=DISABLED
        )
        self.menu_imagen.add_command(
            label="Histogram",
            command=self.show_histogram,
            state=DISABLED
        )
        self.menu_imagen.add_command(
            label="Binarize",
            command=self.show_binarize,
            state=DISABLED
        )
        self.menu_imagen.add_separator()
        self.menu_imagen.add_command(
            label="Restore Original",
            command=self.restore_original,
            state=DISABLED
        )

        # (The Variability Analysis methods are a drop-down in the Image
        # Processing tab's bar: see _create_image_processing_bar.)

        # Visualization menu
        self.menu_visual = Menu(self.menu_bar, tearoff=False)
        self.menu_bar.add_cascade(menu=self.menu_visual, label="Visualization")

        self.menu_visual.add_command(label='Cell Signals (stage 5)', command=self.open_cell_signals_view)
        self.menu_visual.add_separator()
        self.menu_visual.add_command(label='Dendrogram', command=None, state=DISABLED)
        self.menu_visual.add_separator()
        self.menu_visual.add_command(label='Time Series', command=None, state=DISABLED)

        # Help menu
        self.menu_ayuda = Menu(self.menu_bar, tearoff=False)
        self.menu_bar.add_cascade(menu=self.menu_ayuda, label="Help")
        self.menu_ayuda.add_command(label='Check for Updates', command=self._check_for_updates)
        self.menu_ayuda.add_separator()
        self.menu_ayuda.add_command(label='About NecLab', command=self._show_about)

        # Keyboard shortcut
        self.root.bind('<Control-o>', lambda e: self.open_ometiff_file())
        self.root.bind('<Control-s>', lambda e: self.save_project())

    # ==================== MAIN LAYOUT ====================

    def _create_layout(self):
        """Create the main layout with tabs for different modes."""
        self.root.configure(bg=_C['bg'])

        # Thin accent line across the top of the content area
        tk.Frame(self.root, bg=_C['acc'], height=2).pack(fill='x')

        # Style the ttk.Notebook
        style = ttk.Style()
        try:
            style.theme_use('clam')
        except Exception:
            pass
        style.configure('L1.TNotebook',
                        background=_C['bg'], borderwidth=0, tabposition='n')
        style.configure('L1.TNotebook.Tab',
                        background=_C['card'], foreground=_C['sub'],
                        padding=[18, 8], font=('Arial', 10),
                        borderwidth=0, relief='flat')
        style.map('L1.TNotebook.Tab',
                  background=[('selected', _C['panel'])],
                  foreground=[('selected', _C['acc'])],
                  expand=[('selected', [0, 0, 0, 0])])

        # Pipeline sidebar (left) | tabs (right), with a draggable divider
        self.body = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, sashwidth=5,
                                   bg=_C['border'], bd=0, sashrelief='flat')
        self.body.pack(fill='both', expand=True)
        self.sidebar = tk.Frame(self.body, bg=_C['panel'])
        self.notebook = ttk.Notebook(self.body, style='L1.TNotebook')
        self.body.add(self.sidebar, minsize=230, width=275)
        self.body.add(self.notebook, minsize=400, stretch='always')
        self._build_sidebar(self.sidebar)

        # Tab 1: Image Processing
        self.image_tab = tk.Frame(self.notebook, bg=_C['bg'])
        self.notebook.add(self.image_tab, text="  Image Processing  ")
        register_stage_tab(self.notebook, self.image_tab, "Image Processing", (0, 1))
        self._create_image_processing_layout()


    def _create_image_processing_layout(self):
        """Create the layout for image processing."""
        self.image_tab.columnconfigure(0, weight=3)
        self.image_tab.columnconfigure(1, weight=1)
        self.image_tab.rowconfigure(1, weight=1)
        self._create_image_processing_bar()

        self.image_frame = tk.Frame(self.image_tab, bg='#0f172a',
                                    highlightbackground=_C['border'],
                                    highlightthickness=1)
        self.image_frame.grid(row=1, column=0, sticky='nsew', padx=(8, 4), pady=8)

        self.image_label = tk.Label(self.image_frame, bg='#0f172a')
        self.image_label.pack(fill=tk.BOTH, expand=True)

        self._create_image_controls_panel()
        self._load_default_image()

    def _create_image_processing_bar(self):
        """The tab's bar (like the other stage tabs'): the Variability
        Analysis drop-down, whose methods open the cell detection tab
        (stages 2-4). Enabled once a recording is open."""
        bar = tk.Frame(self.image_tab, bg=BAR_BG, height=26, highlightbackground=BAR_BORDER,
                       highlightthickness=1)
        bar.grid(row=0, column=0, columnspan=2, sticky='ew')
        bar.pack_propagate(False)
        self.variability_button = tk.Menubutton(
            bar, text="Variability Analysis ▾", font=('Segoe UI', 9), bg=BAR_BG,
            activebackground=BAR_ACTIVE, relief='flat', bd=0, padx=8, pady=3, state=DISABLED)
        self.menu_variabilidad = Menu(self.variability_button, tearoff=False, font=('Segoe UI', 9))
        for i, method_name in enumerate(get_variability_methods()):
            self.menu_variabilidad.add_command(label=method_name,
                                               command=lambda idx=i: self.show_variability_menu(idx))
        self.variability_button['menu'] = self.menu_variabilidad
        self.variability_button.pack(side='left')

    def _create_image_controls_panel(self):
        """Create the right-side panel with image controls."""
        self.controls_panel = tk.Frame(self.image_tab, bg=_C['panel'],
                                       highlightbackground=_C['border'],
                                       highlightthickness=1)
        self.controls_panel.grid(row=1, column=1, sticky='nsew', padx=(4, 8), pady=8)

        tk.Label(self.controls_panel, text="Image Controls",
                 font=('Arial', 13, 'bold'), bg=_C['panel'], fg=_C['text']).pack(pady=12)

        tk.Frame(self.controls_panel, bg=_C['border'], height=1).pack(fill='x', padx=10)

        # ===== SECTION: Navigation =====
        self._create_section_navigation()

        # ===== SECTION: Image Adjustments =====
        self._create_section_image_adjustments()

        # ===== SECTION: Processing =====
        self._create_section_processing()

        # ===== SECTION: Information =====
        self._create_section_info()

    def _create_section_navigation(self):
        """Frame navigation section."""
        def _sec_label(parent, text):
            tk.Label(parent, text=text, font=('Arial', 8, 'bold'),
                     bg=_C['panel'], fg=_C['sub']).pack(anchor='w', padx=12, pady=(12, 2))
            tk.Frame(parent, bg=_C['border'], height=1).pack(fill='x', padx=10)

        _sec_label(self.controls_panel, "NAVIGATION")

        inner = tk.Frame(self.controls_panel, bg=_C['panel'], padx=10, pady=6)
        inner.pack(fill='x')

        tk.Label(inner, text="Layer (Frame):", bg=_C['panel'],
                 fg=_C['text'], font=('Arial', 9)).pack(anchor='w')

        self.slice_slider = tk.Scale(inner, from_=0, to=0, orient="horizontal",
                                     command=self._on_slice_changed,
                                     bg=_C['panel'], fg=_C['text'],
                                     troughcolor=_C['card'], highlightthickness=0,
                                     relief='flat', sliderlength=16)
        self.slice_slider.pack(fill='x')

        self.frame_info_label = tk.Label(inner, text="Frame: 0 / 0",
                                          bg=_C['panel'], fg=_C['sub'], font=('Arial', 9))
        self.frame_info_label.pack(anchor='w')

    def _create_section_image_adjustments(self):
        """Image adjustments section."""
        def _sec_label(text):
            tk.Label(self.controls_panel, text=text, font=('Arial', 8, 'bold'),
                     bg=_C['panel'], fg=_C['sub']).pack(anchor='w', padx=12, pady=(12, 2))
            tk.Frame(self.controls_panel, bg=_C['border'], height=1).pack(fill='x', padx=10)

        _sec_label("IMAGE ADJUSTMENTS")
        inner = tk.Frame(self.controls_panel, bg=_C['panel'], padx=10, pady=6)
        inner.pack(fill='x')

        tk.Label(inner, text="Brightness:", bg=_C['panel'], fg=_C['text'], font=('Arial', 9)).pack(anchor='w')
        self.brightness_slider = tk.Scale(inner, from_=-100, to=100, orient="horizontal",
                                          command=self._on_adjustment_changed,
                                          bg=_C['panel'], troughcolor=_C['card'],
                                          highlightthickness=0, relief='flat', sliderlength=16)
        self.brightness_slider.set(0)
        self.brightness_slider.pack(fill='x')

        tk.Label(inner, text="Contrast:", bg=_C['panel'], fg=_C['text'],
                 font=('Arial', 9)).pack(anchor='w', pady=(5, 0))
        self.contrast_slider = tk.Scale(inner, from_=-100, to=100, orient="horizontal",
                                        command=self._on_adjustment_changed,
                                        bg=_C['panel'], troughcolor=_C['card'],
                                        highlightthickness=0, relief='flat', sliderlength=16)
        self.contrast_slider.set(0)
        self.contrast_slider.pack(fill='x')

        self.auto_contrast_button = ctk.CTkButton(
            inner, text="Auto Contrast: Off", height=30, corner_radius=6,
            fg_color=_C['acc'], hover_color=_C['acc2'], text_color='white',
            font=ctk.CTkFont(size=11),
            command=self.apply_auto_contrast)
        self.auto_contrast_button.pack(fill='x', pady=(6, 2))
        ctk.CTkButton(inner, text="Reset Adjustments", height=30, corner_radius=6,
                      fg_color=_C['card'], hover_color=_C['border'],
                      text_color=_C['text'], border_width=1, border_color=_C['border'],
                      font=ctk.CTkFont(size=11),
                      command=self._reset_adjustments).pack(fill='x', pady=2)

    def _create_section_processing(self):
        """Processing section."""
        def _sec_label(text):
            tk.Label(self.controls_panel, text=text, font=('Arial', 8, 'bold'),
                     bg=_C['panel'], fg=_C['sub']).pack(anchor='w', padx=12, pady=(12, 2))
            tk.Frame(self.controls_panel, bg=_C['border'], height=1).pack(fill='x', padx=10)

        _sec_label("PROCESSING")
        inner = tk.Frame(self.controls_panel, bg=_C['panel'], padx=10, pady=6)
        inner.pack(fill='x')

        row = tk.Frame(inner, bg=_C['panel'])
        row.pack(fill='x')
        tk.Label(row, text="Threshold:", bg=_C['panel'], fg=_C['text'], font=('Arial', 9)).pack(side='left')
        self.threshold_enabled = tk.BooleanVar(value=False)
        self.threshold_check = tk.Checkbutton(row, text="Apply", variable=self.threshold_enabled,
                                               command=self._update_image_display,
                                               bg=_C['panel'], fg=_C['text'],
                                               selectcolor=_C['card'], activebackground=_C['panel'])
        self.threshold_check.pack(side='right')

        self.threshold_slider = tk.Scale(inner, from_=0, to=255, orient="horizontal",
                                         command=self._on_threshold_changed,
                                         bg=_C['panel'], troughcolor=_C['card'],
                                         highlightthickness=0, relief='flat', sliderlength=16)
        self.threshold_slider.set(128)
        self.threshold_slider.pack(fill='x')

    def _create_section_info(self):
        """Image information section."""
        def _sec_label(text):
            tk.Label(self.controls_panel, text=text, font=('Arial', 8, 'bold'),
                     bg=_C['panel'], fg=_C['sub']).pack(anchor='w', padx=12, pady=(12, 2))
            tk.Frame(self.controls_panel, bg=_C['border'], height=1).pack(fill='x', padx=10)

        _sec_label("INFORMATION")
        inner = tk.Frame(self.controls_panel, bg=_C['panel'], padx=10, pady=6)
        inner.pack(fill='x')

        self.info_text = tk.Label(inner, text="No image loaded", bg=_C['panel'],
                                   fg=_C['text'], justify='left', anchor='w', font=('Arial', 9))
        self.info_text.pack(fill='x')

    def _run_dendogram_on_selection(self):
        """Create the Dendrogram tab on first use, then switch to it."""
        if self.dendo_tab is None or not self.dendo_tab.winfo_exists():
            self.dendo_tab = tk.Frame(self.notebook, bg=_C['bg'])
            self.notebook.add(self.dendo_tab, text="Dendrogram")
            # Reset all dendo state so _create_dendogram_layout starts fresh
            self.dendo_column_listbox = None
            self.dendo_selection_listbox = None
            self.dendo_selection_indices = []
            self.dendo_plot_frame = None
            self.dendo_top_frame = None
            self.dendo_bottom_frame = None
            self.dendo_fig = None
            self.dendo_signal_fig = None
            self.dendo_current_column = 0
            self.btn_dendo_add_sel = None
            self.btn_dendo_remove_sel = None
            self.btn_dendo_save_img = None
            self.btn_dendo_save_csv = None
            self._create_dendogram_layout()
            self._dendo_populate_columns()
            if self.multi_xls_common_columns:
                self.btn_dendo_add_sel.configure(state='normal')
                self.btn_dendo_remove_sel.configure(state='normal')
                self.btn_dendo_save_img.configure(state='normal')
                self.btn_dendo_save_csv.configure(state='normal')
        self.notebook.select(self.dendo_tab)

    # ==================== DENDOGRAM TAB ====================

    def _create_dendogram_layout(self):
        """Build the permanent Dendrogram tab (sidebar + plot area)."""
        Grid.rowconfigure(self.dendo_tab, 0, weight=1)
        Grid.columnconfigure(self.dendo_tab, 0, weight=0)
        Grid.columnconfigure(self.dendo_tab, 1, weight=1)

        # ── Sidebar ──
        sidebar = tk.Frame(self.dendo_tab, bg=_C['panel'], width=250,
                           highlightbackground=_C['border'], highlightthickness=1)
        sidebar.grid(row=0, column=0, sticky='nsew', padx=(8, 0), pady=8)
        sidebar.grid_propagate(False)
        sidebar.columnconfigure(0, weight=1)

        def _dsec(text, row):
            tk.Label(sidebar, text=text, font=('Arial', 8, 'bold'),
                     bg=_C['panel'], fg=_C['sub']).grid(
                row=row, column=0, sticky='w', padx=12, pady=(12, 2))
            row += 1
            tk.Frame(sidebar, bg=_C['border'], height=1).grid(
                row=row, column=0, sticky='ew', padx=10)
            return row + 1

        drow = _dsec("DATA COLUMNS", 0)

        lb_frame = tk.Frame(sidebar, bg=_C['card'],
                            highlightbackground=_C['border'], highlightthickness=1)
        lb_frame.grid(row=drow, column=0, sticky='nsew', padx=10, pady=(2, 4))
        sidebar.rowconfigure(drow, weight=2)
        lb_frame.rowconfigure(0, weight=1)
        lb_frame.columnconfigure(0, weight=1)
        drow += 1

        lb_sb = tk.Scrollbar(lb_frame, relief='flat', width=10)
        lb_sb.grid(row=0, column=1, sticky='ns')
        self.dendo_column_listbox = tk.Listbox(
            lb_frame, yscrollcommand=lb_sb.set,
            selectmode=tk.EXTENDED, font=('Arial', 10),
            bg=_C['card'], fg=_C['text'],
            selectbackground=_C['acc'], selectforeground='white',
            relief='flat', bd=0, highlightthickness=0, activestyle='none'
        )
        self.dendo_column_listbox.grid(row=0, column=0, sticky='nsew')
        lb_sb.config(command=self.dendo_column_listbox.yview)

        drow = _dsec("SELECTION", drow)

        sel_frame = tk.Frame(sidebar, bg=_C['card'],
                             highlightbackground=_C['border'], highlightthickness=1)
        sel_frame.grid(row=drow, column=0, sticky='nsew', padx=10, pady=(2, 4))
        sidebar.rowconfigure(drow, weight=1)
        sel_frame.rowconfigure(0, weight=1)
        sel_frame.columnconfigure(0, weight=1)
        drow += 1

        sel_sb = tk.Scrollbar(sel_frame, relief='flat', width=10)
        sel_sb.grid(row=0, column=1, sticky='ns')
        self.dendo_selection_listbox = tk.Listbox(
            sel_frame, yscrollcommand=sel_sb.set,
            selectmode=tk.SINGLE, font=('Arial', 10),
            bg=_C['card'], fg=_C['text'],
            selectbackground=_C['acc'], selectforeground='white',
            relief='flat', bd=0, highlightthickness=0, activestyle='none'
        )
        self.dendo_selection_listbox.grid(row=0, column=0, sticky='nsew')
        sel_sb.config(command=self.dendo_selection_listbox.yview)

        self.btn_dendo_add_sel = ctk.CTkButton(
            sidebar, text="Add to Selection", height=28, corner_radius=6,
            fg_color=_C['acc'], hover_color=_C['acc2'], text_color='white',
            font=ctk.CTkFont(size=11), state='disabled',
            command=self._dendo_add_to_selection
        )
        self.btn_dendo_add_sel.grid(row=drow, column=0, sticky='ew', padx=10, pady=(2, 2))
        drow += 1

        self.btn_dendo_remove_sel = ctk.CTkButton(
            sidebar, text="Remove from Selection", height=28, corner_radius=6,
            fg_color=_C['card'], hover_color=_C['border'], text_color=_C['text'],
            border_width=1, border_color=_C['border'], font=ctk.CTkFont(size=11),
            state='disabled', command=self._dendo_remove_from_selection
        )
        self.btn_dendo_remove_sel.grid(row=drow, column=0, sticky='ew', padx=10, pady=(0, 4))
        drow += 1

        tk.Frame(sidebar, bg=_C['border'], height=1).grid(
            row=drow, column=0, sticky='ew', padx=10, pady=4)
        drow += 1

        self.btn_dendo_save_img = ctk.CTkButton(
            sidebar, text="Save Dendrogram Image", height=28, corner_radius=6,
            fg_color=_C['card'], hover_color=_C['border'], text_color=_C['text'],
            border_width=1, border_color=_C['border'], font=ctk.CTkFont(size=11),
            state='disabled', command=self._dendo_save_image
        )
        self.btn_dendo_save_img.grid(row=drow, column=0, sticky='ew', padx=10, pady=(2, 2))
        drow += 1

        self.btn_dendo_save_csv = ctk.CTkButton(
            sidebar, text="Save Dendrogram CSV", height=28, corner_radius=6,
            fg_color=_C['card'], hover_color=_C['border'], text_color=_C['text'],
            border_width=1, border_color=_C['border'], font=ctk.CTkFont(size=11),
            state='disabled', command=self._dendo_save_csv
        )
        self.btn_dendo_save_csv.grid(row=drow, column=0, sticky='ew', padx=10, pady=(0, 10))

        # ── Plot area (top: signal preview, bottom: dendrogram) ──
        self.dendo_plot_frame = tk.Frame(self.dendo_tab, bg=_C['panel'],
                                        highlightbackground=_C['border'], highlightthickness=1)
        self.dendo_plot_frame.grid(row=0, column=1, sticky='nsew', padx=8, pady=8)
        self.dendo_plot_frame.rowconfigure(0, weight=1)
        self.dendo_plot_frame.rowconfigure(1, weight=1)
        self.dendo_plot_frame.columnconfigure(0, weight=1)

        self.dendo_top_frame = tk.Frame(self.dendo_plot_frame, bg=_C['panel'])
        self.dendo_top_frame.grid(row=0, column=0, sticky='nsew')
        tk.Label(
            self.dendo_top_frame,
            text="Click a column to view its signal",
            font=('Arial', 14), bg=_C['panel'], fg=_C['sub']
        ).pack(fill=tk.BOTH, expand=True)

        tk.Frame(self.dendo_plot_frame, bg=_C['border'], height=1).grid(
            row=1, column=0, sticky='ew')

        self.dendo_bottom_frame = tk.Frame(self.dendo_plot_frame, bg=_C['panel'])
        self.dendo_bottom_frame.grid(row=2, column=0, sticky='nsew')
        self.dendo_plot_frame.rowconfigure(2, weight=1)
        tk.Label(
            self.dendo_bottom_frame,
            text="Add 2+ columns to Selection to see the dendrogram",
            font=('Arial', 14), bg=_C['panel'], fg=_C['sub']
        ).pack(fill=tk.BOTH, expand=True)

        # Bind column click to signal preview
        self.dendo_column_listbox.bind('<ButtonPress-1>', lambda e: setattr(self, '_dendo_mouse_click', True))
        self.dendo_column_listbox.bind('<<ListboxSelect>>', self._dendo_show_signal)
        self.dendo_column_listbox.bind('<ButtonRelease-1>', self._dendo_on_column_click)

    def _dendo_build_matrix(self, column_indices):
        """Build a (samples x columns) array by concatenating, for each
        column index in 'column_indices', its cross-sheet series in the
        same order/segments as the Multiple Files plot (see
        _multi_xls_concatenated_column). Columns are trimmed to the
        shortest one, which only differs when a column is missing from a
        sheet that contributes to another (both are 'common' columns
        normally, so this is a defensive minimum)."""
        vectors = [self._multi_xls_concatenated_column(self.multi_xls_common_columns[i])
                   for i in column_indices]
        if not vectors:
            return np.zeros((0, 0))
        min_len = min(len(v) for v in vectors)
        return np.column_stack([v[:min_len] for v in vectors])

    def _dendo_populate_columns(self):
        """Fill the Dendrogram tab column listbox with the same 'Column N'
        names shown in the Multiple Files tab's Data (Columns) list."""
        if self.dendo_column_listbox is None or not self.multi_xls_common_columns:
            return
        self.dendo_column_listbox.delete(0, tk.END)
        for i in range(self.multi_xls_column_listbox.size()):
            self.dendo_column_listbox.insert(tk.END, self.multi_xls_column_listbox.get(i))

    def _dendo_add_to_selection(self):
        """Add all highlighted columns to the dendrogram selection list, sorted."""
        sel = self.dendo_column_listbox.curselection()
        if not sel:
            return
        changed = False
        for idx in sel:
            if idx not in self.dendo_selection_indices:
                self.dendo_selection_indices.append(idx)
                changed = True
        if changed:
            self.dendo_selection_indices.sort()
            self.dendo_selection_listbox.delete(0, tk.END)
            for idx in self.dendo_selection_indices:
                self.dendo_selection_listbox.insert(tk.END, self.dendo_column_listbox.get(idx))
            self._dendo_update_plot()

    def _dendo_remove_from_selection(self):
        """Remove highlighted entry from the dendrogram selection list."""
        sel = self.dendo_selection_listbox.curselection()
        if not sel:
            return
        list_idx = sel[0]
        self.dendo_selection_listbox.delete(list_idx)
        self.dendo_selection_indices.pop(list_idx)
        self._dendo_update_plot()

    def _dendo_on_column_click(self, event):
        """Set dendo_current_column from the exact row under the mouse, then redraw."""
        self._dendo_mouse_click = False
        idx = self.dendo_column_listbox.nearest(event.y)
        if idx < 0 or not self.multi_xls_common_columns:
            return
        self.dendo_current_column = idx
        self._dendo_draw_signal(idx)

    def _dendo_show_signal(self, event=None):
        """Draw the clicked column's signal into the top frame (keyboard nav only)."""
        if self._dendo_mouse_click:
            return
        if not self.multi_xls_common_columns or self.dendo_top_frame is None:
            return
        sel = self.dendo_column_listbox.curselection()
        if not sel:
            return
        col_idx = sel[-1]
        self.dendo_current_column = col_idx
        self._dendo_draw_signal(col_idx)

    def _dendo_draw_signal(self, col_idx):
        """Render the (concatenated, cross-sheet) signal for col_idx into
        dendo_top_frame, one segment per loaded sheet like the Multiple
        Files tab's own plot."""
        if not self.multi_xls_common_columns or self.dendo_top_frame is None:
            return

        if self.dendo_signal_fig is not None:
            plt.close(self.dendo_signal_fig)
            self.dendo_signal_fig = None
        for w in list(self.dendo_top_frame.winfo_children()):
            w.destroy()

        col_label = self.dendo_column_listbox.get(col_idx)
        col_name = self.multi_xls_common_columns[col_idx]
        self.dendo_signal_fig, ax = plt.subplots()
        offset = 0
        for _, values in self._compute_multi_xls_series(col_name):
            n = len(values)
            ax.plot(np.arange(offset, offset + n), values, linewidth=0.8)
            if offset > 0:
                ax.axvline(offset, color=_C['sub'], linestyle='--', linewidth=1, alpha=0.6)
            offset += n
        ax.set_title(col_label)
        ax.set_xlabel('Time')
        ax.set_ylabel('Value')
        self.dendo_signal_fig.tight_layout()
        c = FigureCanvasTkAgg(self.dendo_signal_fig, master=self.dendo_top_frame)
        c.draw()
        c.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _dendo_update_plot(self):
        """Render the dendrogram in the bottom frame once selection has 2+ columns."""
        if not self.multi_xls_common_columns or self.dendo_bottom_frame is None:
            return

        if self.dendo_fig is not None:
            plt.close(self.dendo_fig)
            self.dendo_fig = None
        for w in list(self.dendo_bottom_frame.winfo_children()):
            w.destroy()

        if len(self.dendo_selection_indices) < 2:
            tk.Label(
                self.dendo_bottom_frame,
                text="Add 2+ columns to Selection to see the dendrogram",
                font=('Arial', 14), bg=_C['panel'], fg=_C['sub']
            ).pack(fill=tk.BOTH, expand=True)
            return

        from scipy.cluster.hierarchy import dendrogram

        try:
            link, labels, method = self._dendo_linkage(self.dendo_selection_indices)
        except ValueError as e:
            tk.Label(self.dendo_bottom_frame, text=f"Can't build the dendrogram:\n{e}",
                     font=('Arial', 12), bg=_C['panel'], fg=_C['sub']).pack(fill=tk.BOTH, expand=True)
            return
        self.dendo_fig, ax = plt.subplots()
        dendrogram(link, ax=ax, labels=labels, leaf_rotation=90)
        ax.set_title(f'Dendrogram ({len(labels)} signals, {method.capitalize()} correlation, '
                     f'{core_correlation.LINKAGE_DESCRIPTION})')
        ax.set_ylabel('Distance')
        self.dendo_fig.tight_layout()

        canvas = FigureCanvasTkAgg(self.dendo_fig, master=self.dendo_bottom_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)



    def _dendo_linkage(self, column_indices):
        """Clustering of the given columns: correlation of their
        concatenated cross-sheet series (method from the Multiple Files
        correlation setting), clustered like every other view
        (neclab_core.correlation.cluster_linkage). Returns (linkage,
        labels, correlation method)."""
        import pandas as pd
        indices = list(column_indices)
        labels = [self.dendo_column_listbox.get(i) for i in indices]
        data = pd.DataFrame(self._dendo_build_matrix(indices), columns=labels)
        method = self.multi_xls_corr_method_var.get()
        corr = core_correlation.correlation_matrix(data, method)
        return core_correlation.cluster_linkage(corr), labels, method

    def _dendo_save_image(self):
        """Save the current dendrogram figure to a file."""
        if self.dendo_fig is None:
            messagebox.showwarning("No Plot", "Generate a dendrogram first.")
            return
        from tkinter.filedialog import asksaveasfilename
        filename = asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("PDF Document", "*.pdf"),
                       ("TIFF Image", "*.tiff"), ("SVG Vector", "*.svg"),
                       ("EPS Vector", "*.eps"), ("All Files", "*.*")],
            title="Save Dendrogram Image"
        )
        if filename:
            self.dendo_fig.savefig(filename, dpi=300, bbox_inches='tight')

    def _dendo_save_csv(self):
        """Save dendrogram clustering data (labels + linkage matrix) to a CSV or Excel file."""
        if not self.multi_xls_common_columns:
            return
        from tkinter.filedialog import asksaveasfilename
        import pandas as pd

        indices = (self.dendo_selection_indices if len(self.dendo_selection_indices) >= 2
                   else range(len(self.multi_xls_common_columns)))
        try:
            link, labels, _method = self._dendo_linkage(indices)
        except ValueError as e:
            messagebox.showerror("Can't Build Dendrogram", str(e))
            return

        filename = asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("Excel files", "*.xlsx"), ("All Files", "*.*")],
            title="Save Dendrogram CSV"
        )
        if not filename:
            return

        order = core_correlation.dendrogram_order(link)
        position = {leaf: pos for pos, leaf in enumerate(order)}
        df_labels = pd.DataFrame({
            'Sample_Index': list(range(len(labels))),
            'Signal': labels,
            'Dendrogram_Position': [position[i] for i in range(len(labels))],
        })
        df_linkage = core_correlation.linkage_table(link)

        if filename.lower().endswith(('.xlsx', '.xls')):
            with pd.ExcelWriter(filename, engine='xlsxwriter') as writer:
                df_labels.to_excel(writer, sheet_name='Signals', index=False)
                df_linkage.to_excel(writer, sheet_name='Linkage_Matrix', index=False)
        else:
            with open(filename, 'w', newline='') as f:
                f.write("# Signals\n")
                df_labels.to_csv(f, index=False)
                f.write("\n# Linkage Matrix\n")
                df_linkage.to_csv(f, index=False)

        messagebox.showinfo("Saved", f"Dendrogram data saved to:\n{filename}")

    def load_correlation_matrix_wrapper(self):
        """Open a precomputed correlation matrix file into its own tab
        (a dendrogram + heatmap of the loaded matrix)."""
        tab = self._new_correlation_matrix_tab("Loaded Correlation Matrix")
        frame = tk.Frame(tab.body, bg=_C['panel'])
        frame.pack(fill=tk.BOTH, expand=True)
        result = load_correlation_matrix(self.root, None, target_frame=frame)
        if result is None:
            tab.close()
            return
        corr_matrix, filename = result
        tab.set_title(f"Correlation Matrix - {os.path.basename(filename)}")
        tab.matrix = corr_matrix
        self._show_correlation_matrix_tab(tab)
        self.project.set_stage("correlation", {"correlation": corr_matrix}, origin="imported",
                               source={"path": os.path.abspath(filename)})

    # ==================== MULTIPLE FILES (XLS) TAB ====================

    def open_multiple_xls_files(self):
        """Open one or more .npy/.xls/.xlsx/.csv files, let the user choose
        which sheets to load from each (a .csv or .npy file counts as its
        own single sheet), and show their data columns in the 'Multiple
        Files' tab."""
        selection = pick_files_and_sheets(self.root)
        if not selection:
            return
        self._load_xls_with_progress(selection, self._on_multi_xls_load_complete)

    def _on_multi_xls_load_complete(self, datasets):
        """Continue where open_multiple_xls_files left off, once the
        background loading has finished (see _run_with_progress_window)."""
        if not datasets:
            messagebox.showwarning("No Data", "Could not load any of the selected sheets.")
            return

        self.multi_xls_datasets = datasets

        if self.multi_xls_tab is None or not self.multi_xls_tab.winfo_exists():
            self.multi_xls_tab = tk.Frame(self.notebook, bg=_C['bg'])
            self.notebook.add(self.multi_xls_tab, text="  Multiple Files  ")
            self._create_multi_xls_layout()

        self._populate_multi_xls_columns()
        self.notebook.select(self.multi_xls_tab)

        self.menu_visual.entryconfig(
            "Dendrogram", command=self._run_dendogram_on_selection, state=NORMAL)
        self.menu_visual.entryconfig(
            "Time Series", command=self._run_time_series, state=NORMAL)
        if self.dendo_tab is not None and self.dendo_tab.winfo_exists():
            self._dendo_populate_columns()
        if self.time_series_tab is not None and self.time_series_tab.exists():
            self._run_time_series(select=False)     # show the newly loaded data there too

    def _run_time_series(self, select=True):
        """Visualization → Time Series: every column of the Multiple Files
        data (its series across the loaded sheets, as plotted there, with
        the same normalization and smoothing) in the Time Series tab. An
        open Time Series tab is replaced in place."""
        if not self.multi_xls_common_columns:
            return
        vectors = [np.asarray(self._multi_xls_concatenated_column(c), dtype=float)
                   for c in self.multi_xls_common_columns]
        n = min(len(v) for v in vectors)
        if n == 0:
            messagebox.showwarning("No Data", "The loaded columns have no values to plot.")
            return
        data = np.column_stack([v[:n] for v in vectors])
        names = [self.multi_xls_column_listbox.get(i) for i in range(self.multi_xls_column_listbox.size())]
        after = None
        old = self.time_series_tab
        if old is not None and old.exists():
            tabs = list(self.notebook.tabs())
            index = tabs.index(str(old.frame))
            after = tabs[index - 1] if index > 0 else None
            old.close()
        elif self.multi_xls_tab is not None and self.multi_xls_tab.winfo_exists():
            after = self.multi_xls_tab
        self.time_series_tab = plot_time_series(data, names, self.notebook, parent=self.root,
                                                after=after, select=select)

    def _run_with_progress_window(self, title, message, maximum, worker_fn,
                                   on_complete, on_error=None):
        """Run 'worker_fn(report_progress, report_error)' in a separate
        thread, showing a progress window that stays responsive (it can be
        moved, repainted, etc.) in the meantime - instead of blocking Tk's
        main thread for the whole operation, which is what made the window
        get reported as "not responding" with large files.

        'worker_fn' should call report_progress(done, total, text) to
        update the bar (optional), and return its result, which is passed
        to on_complete(result) on the main thread when it finishes.
        report_error(text) shows an error messagebox without stopping the
        thread (for per-file errors that shouldn't abort the whole
        process). An uncaught exception inside worker_fn is passed to
        on_error(exception) (or shown with a generic messagebox if
        on_error is None), also on the main thread.

        Tkinter is not safe to use from any thread other than the main
        one: worker_fn must never touch Tk widgets or variables directly,
        only call report_progress/report_error (which just queue a
        message) and work with plain Python/pandas data."""
        progress_win = tk.Toplevel(self.root)
        progress_win.title(title)
        progress_win.transient(self.root)
        progress_win.grab_set()
        progress_win.resizable(False, False)
        progress_win.protocol("WM_DELETE_WINDOW", lambda: None)

        tk.Label(progress_win, text=message, font=('Arial', 11, 'bold')).pack(
            pady=(15, 4), padx=15, anchor='w')
        status_label = tk.Label(progress_win, text="Preparing...", font=('Arial', 9),
                                 fg=_C['sub'], anchor='w')
        status_label.pack(fill='x', padx=15, anchor='w')
        progress_bar = ttk.Progressbar(progress_win, orient='horizontal', length=390,
                                        mode='determinate', maximum=max(maximum, 1))
        progress_bar.pack(pady=(8, 15), padx=15)
        progress_win.update_idletasks()

        result_queue = queue.Queue()

        def report_progress(done, total, text):
            result_queue.put(('progress', done, total, text))

        def report_error(text):
            result_queue.put(('error', text))

        def run():
            try:
                result = worker_fn(report_progress, report_error)
                result_queue.put(('done', result))
            except Exception as exc:
                result_queue.put(('exception', exc))

        threading.Thread(target=run, daemon=True).start()

        def poll():
            try:
                while True:
                    item = result_queue.get_nowait()
                    kind = item[0]
                    if kind == 'progress':
                        _, done, total, text = item
                        progress_bar['maximum'] = max(total, 1)
                        progress_bar['value'] = done
                        status_label.config(text=text)
                    elif kind == 'error':
                        messagebox.showerror("Error", item[1], parent=progress_win)
                    elif kind == 'done':
                        progress_win.destroy()
                        on_complete(item[1])
                        return
                    elif kind == 'exception':
                        progress_win.destroy()
                        if on_error:
                            on_error(item[1])
                        else:
                            messagebox.showerror("Error", str(item[1]))
                        return
            except queue.Empty:
                pass
            progress_win.after(50, poll)

        progress_win.after(50, poll)

    def _load_xls_with_progress(self, selection, on_complete):
        """Load the selected sheets in a separate thread (see
        _run_with_progress_window), showing a progress bar that stays
        responsive while large files are being read. Calls
        on_complete(datasets) on the main thread when it finishes."""
        def worker(report_progress, report_error):
            def _on_progress(done, total, filepath, sheet):
                report_progress(done, total,
                                 f"{os.path.basename(filepath)} — {sheet}  ({done}/{total})")

            def _on_error(filepath, sheet, exc):
                report_error(
                    f"Could not load sheet '{sheet}' from '{os.path.basename(filepath)}':\n{exc}")

            return load_selected_sheets(
                selection, progress_callback=_on_progress, error_callback=_on_error)

        self._run_with_progress_window(
            title="Loading Files", message="Loading data...",
            maximum=len(selection), worker_fn=worker, on_complete=on_complete)

    def _create_multi_xls_layout(self):
        """Build the 'Multiple Files' tab: a local menu ('Processing',
        'Visualization', 'Save Data') with the controls that used to be buttons/checkboxes in the
        sidebar, a resizable column list on the left (by dragging the
        divider) and the combined plot on the right."""
        Grid.rowconfigure(self.multi_xls_tab, 0, weight=0)
        Grid.rowconfigure(self.multi_xls_tab, 1, weight=1)
        Grid.columnconfigure(self.multi_xls_tab, 0, weight=1)

        # Local menu bar, docked at the top of the tab (same look as the
        # window's top 'File' menu), grouping the controls that used to
        # be individual checkboxes/buttons stacked in the sidebar.
        menubar = tk.Frame(self.multi_xls_tab, bg='#f5f5f5', height=26,
                           highlightbackground=_C['border'], highlightthickness=1)
        menubar.grid(row=0, column=0, sticky='ew')
        menubar.grid_propagate(False)

        def add_tab_menu(label, build):
            mb = tk.Menubutton(menubar, text=label, font=('Segoe UI', 9),
                                bg='#f5f5f5', activebackground='#dbeafe',
                                relief='flat', bd=0, padx=8, pady=3)
            menu = tk.Menu(mb, tearoff=0, font=('Segoe UI', 9))
            build(menu)
            mb['menu'] = menu
            mb.pack(side='left')
            return menu

        def build_vista_menu(m):
            m.add_checkbutton(label="Show Middle Plot (Heatmap)",
                               variable=self.multi_xls_show_heatmap_var,
                               command=self._on_multi_xls_show_heatmap_toggle)
            m.add_checkbutton(label="Show Bottom Plot (Correlation)",
                               variable=self.multi_xls_show_correlation_var,
                               command=self._on_multi_xls_show_correlation_toggle)
            m.add_separator()
            m.add_checkbutton(label="Show Data Names",
                               variable=self.multi_xls_show_labels_var,
                               command=self._on_multi_xls_show_labels_toggle)
            m.add_checkbutton(label="Smoothing",
                               variable=self.multi_xls_smoothing_var,
                               command=self._on_multi_xls_smoothing_toggle)
            m.add_command(label="Smoothing Points...",
                          command=self._open_multi_xls_smoothing_points_dialog)
            m.add_checkbutton(label="Show smoothing points",
                               variable=self.multi_xls_show_smoothing_points_var,
                               command=self._on_multi_xls_smoothing_toggle)
            m.add_separator()
            # Only meaningful once a Peak Finder method is actually selected
            # (see _on_multi_xls_peak_method_change), since the amplitude/
            # rise/fall/IEI metrics are computed from its detected peaks.
            m.add_checkbutton(label="Show SCCD Metrics (a,b,c,d,e)", state='disabled',
                               variable=self.multi_xls_show_sccd_var,
                               command=self._on_multi_xls_show_sccd_toggle)
            m.add_separator()
            m.add_checkbutton(label="Show Area Under Curve",
                               variable=self.multi_xls_show_auc_var,
                               command=self._on_multi_xls_show_auc_toggle)
            m.add_separator()
            m.add_checkbutton(label="Shared Color Scale (heatmap)",
                               variable=self.multi_xls_shared_scale_var,
                               command=self._on_multi_xls_shared_scale_toggle)
            m.add_separator()
            norm_menu = tk.Menu(m, tearoff=0, font=('Segoe UI', 9))
            norm_menu.add_radiobutton(
                label="By Column (minimum of that column in each sheet)",
                variable=self.multi_xls_norm_mode_var, value='local',
                command=self._on_multi_xls_norm_mode_toggle)
            norm_menu.add_radiobutton(
                label="By Sheet (minimum of the entire sheet)",
                variable=self.multi_xls_norm_mode_var, value='sheet',
                command=self._on_multi_xls_norm_mode_toggle)
            norm_menu.add_radiobutton(
                label="By Column Across All Sheets (shared minimum)",
                variable=self.multi_xls_norm_mode_var, value='column_global',
                command=self._on_multi_xls_norm_mode_toggle)
            norm_menu.add_radiobutton(
                label="Global (minimum of all columns and sheets)",
                variable=self.multi_xls_norm_mode_var, value='all_global',
                command=self._on_multi_xls_norm_mode_toggle)
            norm_menu.add_separator()
            norm_menu.add_radiobutton(
                label="None (data already normalized)",
                variable=self.multi_xls_norm_mode_var, value='none',
                command=self._on_multi_xls_norm_mode_toggle)
            m.add_cascade(label="Normalization", menu=norm_menu)

        def build_grafica_menu(m):
            m.add_command(label="Axis Limits (Top Plot)...",
                          command=self._open_multi_xls_axis_limits_dialog)
            m.add_command(label="Color Limits (Heatmap)...",
                          command=self._open_multi_xls_heatmap_range_dialog)
            m.add_separator()
            m.add_checkbutton(label="Show Labels (Correlation)",
                               variable=self.multi_xls_show_corr_labels_var,
                               command=self._update_multi_xls_correlation_display)
            m.add_separator()
            m.add_command(label="Save Plot Image...", state='disabled',
                          command=self._save_multi_xls_plot_image)
            m.add_command(label="Save Heatmap Image...", state='disabled',
                          command=self._save_multi_xls_heatmap_image)
            m.add_command(label="Save Correlation Image...", state='disabled',
                          command=self._save_multi_xls_correlation_image)
            m.add_separator()
            m.add_command(label="Save Smoothed Data (XLSX/CSV)...", state='disabled',
                          command=self._save_multi_xls_smoothed_data)
            m.add_command(label="Save Correlation Data...", state='disabled',
                          command=self._save_multi_xls_correlation_data)

        def build_datos_menu(m):
            m.add_command(label="Edit Classifications...",
                          command=self._open_multi_xls_class_editor)
            m.add_separator()
            m.add_command(label="Save Classifications...", state='disabled',
                          command=self._save_multi_xls_classifications)
            m.add_command(label="Load Classifications...", state='disabled',
                          command=self._load_multi_xls_classifications)
            m.add_separator()
            m.add_command(label="Save Peaks CSV...", state='disabled',
                          command=self._save_multi_xls_peaks_csv)

        self.multi_xls_menu_vista = add_tab_menu("Processing", build_vista_menu)
        self.multi_xls_menu_grafica = add_tab_menu("Visualization", build_grafica_menu)
        self.multi_xls_menu_datos = add_tab_menu("Save Data", build_datos_menu)

        self.multi_xls_smoothing_points_var.trace_add(
            'write', lambda *args: self._on_multi_xls_smoothing_toggle())

        # Sidebar (column list) and plot area, in a draggable-sash
        # PanedWindow so the list can be resized by dragging the divider
        # instead of being stuck at a fixed width.
        paned = ttk.PanedWindow(self.multi_xls_tab, orient='horizontal')
        paned.grid(row=1, column=0, sticky='nsew', padx=8, pady=8)

        sidebar = tk.Frame(paned, bg=_C['panel'],
                           highlightbackground=_C['border'], highlightthickness=1)
        sidebar.columnconfigure(0, weight=1)

        def _sec(text, row):
            tk.Label(sidebar, text=text, font=('Arial', 8, 'bold'),
                     bg=_C['panel'], fg=_C['sub']).grid(row=row, column=0, sticky='w',
                                                         padx=12, pady=(12, 2))
            row += 1
            tk.Frame(sidebar, bg=_C['border'], height=1).grid(row=row, column=0,
                                                               sticky='ew', padx=10)
            return row + 1

        row = _sec("DATA (COLUMNS)", 0)

        lb_frame = tk.Frame(sidebar, bg=_C['card'],
                            highlightbackground=_C['border'], highlightthickness=1)
        lb_frame.grid(row=row, column=0, sticky='nsew', padx=10, pady=(6, 10))
        sidebar.rowconfigure(row, weight=2)
        lb_frame.rowconfigure(0, weight=1)
        lb_frame.columnconfigure(0, weight=1)
        row += 1

        scrollbar = tk.Scrollbar(lb_frame, relief='flat', width=10)
        scrollbar.grid(row=0, column=1, sticky='ns')

        self.multi_xls_column_listbox = tk.Listbox(
            lb_frame, yscrollcommand=scrollbar.set,
            selectmode=tk.SINGLE, font=('Arial', 10),
            bg=_C['card'], fg=_C['text'],
            selectbackground=_C['acc'], selectforeground='white',
            relief='flat', bd=0, highlightthickness=0, activestyle='none'
        )
        self.multi_xls_column_listbox.grid(row=0, column=0, sticky='nsew')
        scrollbar.config(command=self.multi_xls_column_listbox.yview)
        self.multi_xls_column_listbox.bind('<<ListboxSelect>>', self._on_multi_xls_column_select)

        # ── Peak Finder ──
        row = _sec("PEAK FINDER", row)

        self.multi_xls_peak_method_combo = ttk.Combobox(
            sidebar, textvariable=self.multi_xls_peak_method_var,
            values=['None', 'Elliptic Envelope', 'Peak Caller', 'Local Outlier Factor',
                    'Peak Function 4', 'Isolation Forest', 'Linear Model', 'Peak Function 7'],
            state='readonly', width=22
        )
        self.multi_xls_peak_method_combo.grid(row=row, column=0, padx=10, pady=(2, 10), sticky='ew')
        self.multi_xls_peak_method_combo.bind(
            '<<ComboboxSelected>>', lambda e: self._on_multi_xls_peak_method_change(show_dialog=True))
        self.multi_xls_peak_method_combo.config(state=DISABLED)
        row += 1

        # ── Correlation ──
        row = _sec("CORRELATION", row)

        multi_xls_corr_method_combo = ttk.Combobox(
            sidebar, textvariable=self.multi_xls_corr_method_var,
            values=['pearson', 'kendall', 'spearman'], state='readonly', width=15
        )
        multi_xls_corr_method_combo.grid(row=row, column=0, padx=10, pady=(2, 10), sticky='w')
        multi_xls_corr_method_combo.bind(
            '<<ComboboxSelected>>', lambda e: self._update_multi_xls_correlation_display())
        row += 1

        # ── Selection ──
        row = _sec("SELECTION", row)

        sel_lb_frame = tk.Frame(sidebar, bg=_C['card'],
                                highlightbackground=_C['border'], highlightthickness=1)
        sel_lb_frame.grid(row=row, column=0, sticky='nsew', padx=10, pady=(6, 4))
        sidebar.rowconfigure(row, weight=1)
        sel_lb_frame.rowconfigure(0, weight=1)
        sel_lb_frame.columnconfigure(0, weight=1)
        row += 1

        sel_scrollbar = tk.Scrollbar(sel_lb_frame, relief='flat', width=10)
        sel_scrollbar.grid(row=0, column=1, sticky='ns')

        self.multi_xls_selection_listbox = tk.Listbox(
            sel_lb_frame, yscrollcommand=sel_scrollbar.set,
            selectmode=tk.SINGLE, font=('Arial', 10),
            bg=_C['card'], fg=_C['text'],
            selectbackground=_C['acc'], selectforeground='white',
            relief='flat', bd=0, highlightthickness=0, activestyle='none'
        )
        self.multi_xls_selection_listbox.grid(row=0, column=0, sticky='nsew')
        sel_scrollbar.config(command=self.multi_xls_selection_listbox.yview)

        self.btn_multi_xls_add_sel = ctk.CTkButton(
            sidebar, text="Add to Selection", height=28, corner_radius=6,
            fg_color=_C['acc'], hover_color=_C['acc2'], text_color='white',
            font=ctk.CTkFont(size=11), state='disabled',
            command=self._add_to_multi_xls_selection
        )
        self.btn_multi_xls_add_sel.grid(row=row, column=0, sticky='ew', padx=10, pady=(2, 2))
        row += 1

        self.btn_multi_xls_remove_sel = ctk.CTkButton(
            sidebar, text="Remove from Selection", height=28, corner_radius=6,
            fg_color=_C['card'], hover_color=_C['border'], text_color=_C['text'],
            border_width=1, border_color=_C['border'], font=ctk.CTkFont(size=11),
            state='disabled', command=self._remove_from_multi_xls_selection
        )
        self.btn_multi_xls_remove_sel.grid(row=row, column=0, sticky='ew', padx=10, pady=(0, 10))
        row += 1

        # Right side - stacked plot areas (line plot on top, heatmap below),
        # in their own vertical PanedWindow so that split can be resized by
        # dragging too, instead of being stuck at a fixed 3:2 ratio. Both
        # panels are redrawn to exactly fill their frame on every resize, so
        # the whole graph and every sheet image are always visible without
        # needing to scroll.
        right_paned = ttk.PanedWindow(paned, orient='vertical')

        paned.add(sidebar, weight=0)
        paned.add(right_paned, weight=1)

        # Size the sidebar to fit its widest label/button exactly - no more
        # (wasted space) and no less (clipped text) - instead of a fixed
        # width unrelated to what's actually in it. "Remove from Selection"
        # is normally the widest control; "Column 999" stands in for column
        # names, which are only ever a couple of digits long. The only
        # padding added on top of the raw text width is what the button
        # itself actually needs: its grid padx (10 each side) plus its
        # rounded corner_radius (6 each side, so the label clears the
        # curve) - both match the literal values used when the buttons are
        # created above, not a guessed constant.
        _button_padx, _button_corner_radius = 10, 6
        sidebar_content_w = max(
            tkfont.Font(family='Arial', size=10).measure('Column 999'),
            tkfont.Font(family='Arial', size=11).measure('Remove from Selection'),
        ) + 2 * (_button_padx + _button_corner_radius)
        self.root.after(50, lambda: paned.sashpos(0, sidebar_content_w))

        # ttk.PanedWindow has no built-in minsize per pane, so enforce one by
        # snapping the sash back whenever the sidebar is dragged narrower
        # than that same content width (the user can still drag it wider).
        def _enforce_sidebar_min_width(event=None):
            w = sidebar.winfo_width()
            if 0 < w < sidebar_content_w:
                paned.sashpos(0, sidebar_content_w)

        sidebar.bind('<Configure>', _enforce_sidebar_min_width)

        # While a sash is actively being dragged, suppress the debounced
        # resize-redraws entirely (see _on_multi_xls_plot_frame_resize /
        # _on_multi_xls_heatmap_frame_resize) - they're expensive (reprocess
        # every sheet's data from scratch), and a plain human drag has
        # natural pauses long enough for the debounce timer to fire mid-drag
        # anyway, which reads as stutter. Redraw once, immediately, on
        # release instead.
        def _on_sash_press(event=None):
            self._multi_xls_sash_dragging = True
            # Also cancel any job already scheduled from a resize that
            # happened just before the drag started (e.g. the initial
            # layout) - otherwise it could still fire mid-drag, since only
            # *new* scheduling is blocked while dragging.
            if self._multi_xls_plot_resize_job is not None:
                self.root.after_cancel(self._multi_xls_plot_resize_job)
                self._multi_xls_plot_resize_job = None
            if self._multi_xls_heatmap_resize_job is not None:
                self.root.after_cancel(self._multi_xls_heatmap_resize_job)
                self._multi_xls_heatmap_resize_job = None

        paned.bind('<ButtonPress-1>', _on_sash_press)
        right_paned.bind('<ButtonPress-1>', _on_sash_press)

        # Redraw both plots immediately when the user releases either sash,
        # instead of waiting for the debounce timer used for window-border
        # resizes (which can't be tied to a mouse-release event, since that
        # drag is owned by the OS window manager, not Tk).
        paned.bind('<ButtonRelease-1>', self._on_multi_xls_sash_release)
        right_paned.bind('<ButtonRelease-1>', self._on_multi_xls_sash_release)

        self.multi_xls_plot_frame = tk.Frame(right_paned, bg=_C['panel'],
                                              highlightbackground=_C['border'],
                                              highlightthickness=1)
        self.multi_xls_plot_frame.bind('<Configure>', self._on_multi_xls_plot_frame_resize)

        # Row of per-sheet classification dropdowns, pixel-aligned above the
        # segment each sheet occupies in the plot below (cosmetic only).
        self.multi_xls_class_row = tk.Frame(self.multi_xls_plot_frame, bg=_C['panel'], height=30)
        self.multi_xls_class_row.pack(side=tk.TOP, fill=tk.X)
        self.multi_xls_class_row.pack_propagate(False)

        # Small "next column" button docked to the top-right corner, above
        # the classification row. Created after (and kept raised over) that
        # row so it stays a fixed, stable control regardless of how many
        # per-sheet dropdowns get rebuilt into the row below it.
        self.btn_multi_xls_next_column = tk.Button(
            self.multi_xls_plot_frame, text="▶", font=('Arial', 10, 'bold'),
            command=self._on_multi_xls_next_column, state=DISABLED
        )
        self.btn_multi_xls_next_column.place(relx=1.0, rely=0, anchor='ne', width=26, height=26)
        self.btn_multi_xls_next_column.lift()

        self.multi_xls_plot_placeholder = tk.Label(
            self.multi_xls_plot_frame, text="Select a column to plot",
            font=('Arial', 14), bg=_C['panel'], fg=_C['sub'])
        self.multi_xls_plot_placeholder.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        # Bottom: heatmap images (one per sheet, columns=data, rows=samples)
        self.multi_xls_heatmap_frame = tk.Frame(right_paned, bg=_C['panel'],
                                                 highlightbackground=_C['border'],
                                                 highlightthickness=1)
        self.multi_xls_heatmap_frame.bind('<Configure>', self._on_multi_xls_heatmap_frame_resize)

        self.multi_xls_heatmap_placeholder = tk.Label(
            self.multi_xls_heatmap_frame, text="Sheet images will appear here",
            font=('Arial', 14), bg=_C['panel'], fg=_C['sub'])
        self.multi_xls_heatmap_placeholder.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        # Bottom-most pane: Pearson/Kendall/Spearman correlation matrix
        # across the columns added to Selection, same role as Data
        # Visualization's plot_bottom_frame.
        self.multi_xls_correlation_frame = tk.Frame(right_paned, bg=_C['panel'],
                                                     highlightbackground=_C['border'],
                                                     highlightthickness=1)
        self.multi_xls_correlation_placeholder = tk.Label(
            self.multi_xls_correlation_frame,
            text="Add 2+ columns to Selection to see correlation",
            font=('Arial', 14), bg=_C['panel'], fg=_C['sub'])
        self.multi_xls_correlation_placeholder.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        self.multi_xls_right_paned = right_paned
        # Only the top (line plot) pane is shown by default; the heatmap
        # and correlation panes are added on demand by their View-menu
        # checkboxes (see _on_multi_xls_show_heatmap_toggle /
        # _on_multi_xls_show_correlation_toggle), each unchecked by
        # default so a fresh load shows the upper plot alone.
        right_paned.add(self.multi_xls_plot_frame, weight=3)

        # Keep every visible panel at a legible minimum height, same idea
        # as the sidebar's minimum width above.
        right_min_h = 160

        def _enforce_right_paned_min_height(event=None):
            total = right_paned.winfo_height()
            n_sashes = len(right_paned.panes()) - 1
            if total <= 1 or n_sashes < 1:
                return
            positions = [right_paned.sashpos(i) for i in range(n_sashes)]
            prev = 0
            for i, pos in enumerate(positions):
                if pos - prev < right_min_h:
                    pos = prev + right_min_h
                    right_paned.sashpos(i, pos)
                positions[i] = pos
                prev = pos
            if total - prev < right_min_h and n_sashes >= 1:
                right_paned.sashpos(n_sashes - 1, max(prev, total - right_min_h))

        self.multi_xls_plot_frame.bind('<Configure>', _enforce_right_paned_min_height, add='+')

    def _populate_multi_xls_columns(self):
        """Fill the sidebar list with generic 'Column N' names (one for
        each column common to all loaded sheets) and plot the first one
        by default. These names don't change with the 'Show Data Names'
        checkbox, which only affects the plot's labels."""
        if self.multi_xls_column_listbox is None:
            return
        old_columns = self.multi_xls_common_columns
        old_classifications = self.multi_xls_classifications
        self.multi_xls_common_columns = common_column_names(self.multi_xls_datasets)

        # Remap saved classifications from old column indices to new ones by
        # matching column name, so (re)loading files doesn't discard
        # classification work already done -- only columns that no longer
        # exist are dropped.
        name_to_old_index = {name: i for i, name in enumerate(old_columns)}
        self.multi_xls_classifications = {}
        for new_idx, name in enumerate(self.multi_xls_common_columns):
            old_idx = name_to_old_index.get(name)
            if old_idx is not None and old_idx in old_classifications:
                self.multi_xls_classifications[new_idx] = old_classifications[old_idx]

        self.multi_xls_column_listbox.delete(0, tk.END)
        for i in range(len(self.multi_xls_common_columns)):
            self.multi_xls_column_listbox.insert(tk.END, f"Column {i + 1}")

        self._rebuild_multi_xls_class_row()

        if self.multi_xls_common_columns:
            self.multi_xls_column_listbox.selection_set(0)
            self._draw_multi_xls_plot(0)
        else:
            messagebox.showwarning(
                "No Common Columns",
                "The selected sheets do not share any data column with the same name."
            )

        self._draw_multi_xls_heatmap()

        if self.multi_xls_datasets:
            self.multi_xls_menu_grafica.entryconfigure("Save Plot Image...", state='normal')
            self.multi_xls_menu_grafica.entryconfigure("Save Heatmap Image...", state='normal')
            self.multi_xls_menu_grafica.entryconfigure("Save Smoothed Data (XLSX/CSV)...", state='normal')
            self.multi_xls_menu_grafica.entryconfigure("Save Correlation Image...", state='normal')
            self.btn_multi_xls_next_column.configure(state='normal')
            self.multi_xls_menu_datos.entryconfigure("Save Classifications...", state='normal')
            self.multi_xls_menu_datos.entryconfigure("Load Classifications...", state='normal')
            self.multi_xls_menu_datos.entryconfigure("Save Peaks CSV...", state='normal')
            self.multi_xls_peak_method_combo.config(state='readonly')
            self.btn_multi_xls_add_sel.configure(state='normal')
            self.btn_multi_xls_remove_sel.configure(state='normal')

    def _rebuild_multi_xls_class_row(self):
        """Recreate the classification combobox for each loaded sheet (one
        per sheet). The default options are the names of every loaded
        sheet; each sheet starts out classified with its own name. They
        are positioned on the next redraw of the line plot. The chosen
        classification is saved separately for each data column
        (self.multi_xls_classifications), so switching columns in the
        list updates the comboboxes with whatever was chosen for that
        particular column."""
        if self.multi_xls_class_row is None:
            return

        for w in list(self.multi_xls_class_row.winfo_children()):
            w.destroy()
        self.multi_xls_class_combos = {}

        # Merge in any new sheet names rather than overwriting the list, so
        # custom classification options (renamed via the editor, or loaded
        # from a saved file) survive (re)loading more/different files.
        for label in (ds['label'] for ds in self.multi_xls_datasets):
            if label not in self.multi_xls_classes:
                self.multi_xls_classes.append(label)

        self.multi_xls_sheet_class_var = {
            ds['label']: tk.StringVar(value=ds['label']) for ds in self.multi_xls_datasets
        }
        for label, var in self.multi_xls_sheet_class_var.items():
            var.trace_add('write', lambda *_a, sheet_label=label: self._on_multi_xls_sheet_class_changed(sheet_label))

        for ds in self.multi_xls_datasets:
            label = ds['label']
            combo = ttk.Combobox(
                self.multi_xls_class_row, textvariable=self.multi_xls_sheet_class_var[label],
                values=self.multi_xls_classes, state='readonly', font=('Arial', 8)
            )
            self.multi_xls_class_combos[label] = combo

    def _on_multi_xls_sheet_class_changed(self, sheet_label):
        """Save the chosen classification for 'sheet_label' under the
        currently selected column."""
        if self._multi_xls_syncing_class_row or self.multi_xls_current_index is None:
            return
        value = self.multi_xls_sheet_class_var[sheet_label].get()
        self.multi_xls_classifications.setdefault(self.multi_xls_current_index, {})[sheet_label] = value

    def _sync_multi_xls_class_row_values(self, index):
        """Update the comboboxes to show the saved classification of each
        sheet for column 'index' (or the sheet's name as the default
        value if that column+sheet combination hasn't been classified
        yet)."""
        saved = self.multi_xls_classifications.get(index, {})
        self._multi_xls_syncing_class_row = True
        try:
            for label, var in self.multi_xls_sheet_class_var.items():
                var.set(saved.get(label, label))
        finally:
            self._multi_xls_syncing_class_row = False

    def _position_multi_xls_class_row(self, ax, bounds):
        """Position each classification combobox pixel-aligned with the
        VISIBLE portion (according to the X axis's current limits, which
        may have been set manually via 'Axis Limits') of its sheet's
        (start_offset, end_offset) segment in the just-drawn plot 'ax'.
        Sheets that fall completely outside the visible range are hidden
        instead of being placed off-canvas."""
        if self.multi_xls_class_row is None:
            return
        xlim = ax.get_xlim()
        placed = set()
        for ds, (x0_data, x1_data) in zip(self.multi_xls_datasets, bounds):
            label = ds['label']
            combo = self.multi_xls_class_combos.get(label)
            if combo is None:
                continue

            vis_x0 = max(x0_data, xlim[0])
            vis_x1 = min(x1_data, xlim[1])
            if vis_x1 <= vis_x0:
                continue

            x0_px = ax.transData.transform((vis_x0, 0))[0]
            x1_px = ax.transData.transform((vis_x1, 0))[0]
            width_px = max(x1_px - x0_px, 30)
            combo.place(x=x0_px, y=2, width=width_px - 2, height=26)
            placed.add(label)

        for label, combo in self.multi_xls_class_combos.items():
            if label not in placed:
                combo.place_forget()

    def _open_multi_xls_class_editor(self):
        """Dialog to rename, delete, or add classification options. On
        apply, updates every combobox and preserves (or remaps) the
        classification already chosen for each sheet."""
        if not self.multi_xls_classes:
            messagebox.showinfo("No Data", "Load .xls files first.")
            return

        import uuid as _uuid

        dialog = tk.Toplevel(self.root)
        dialog.title("Edit Classifications")
        dialog.geometry("360x440")
        dialog.transient(self.root)
        dialog.grab_set()

        tk.Label(dialog, text="Classification options:", font=('Arial', 11, 'bold')).pack(
            pady=(10, 4), padx=10, anchor='w')

        list_frame = tk.Frame(dialog)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        listbox = tk.Listbox(list_frame, yscrollcommand=scrollbar.set,
                              selectmode=tk.SINGLE, font=('Arial', 10))
        listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=listbox.yview)

        original_entries = [{'id': str(_uuid.uuid4()), 'name': c} for c in self.multi_xls_classes]
        entries = [dict(e) for e in original_entries]
        for e in entries:
            listbox.insert(tk.END, e['name'])

        edit_var = tk.StringVar()
        edit_frame = tk.Frame(dialog)
        edit_frame.pack(fill=tk.X, padx=10, pady=(4, 2))
        tk.Entry(edit_frame, textvariable=edit_var).pack(side=tk.LEFT, fill=tk.X, expand=True)

        def on_select(event=None):
            sel = listbox.curselection()
            if sel:
                edit_var.set(entries[sel[0]]['name'])
        listbox.bind('<<ListboxSelect>>', on_select)

        def add_option():
            name = edit_var.get().strip()
            if not name:
                return
            if any(e['name'] == name for e in entries):
                messagebox.showwarning("Duplicate", "That option already exists.", parent=dialog)
                return
            entries.append({'id': str(_uuid.uuid4()), 'name': name})
            listbox.insert(tk.END, name)

        def rename_option():
            sel = listbox.curselection()
            if not sel:
                messagebox.showinfo("No Selection", "Select an option to rename.", parent=dialog)
                return
            name = edit_var.get().strip()
            if not name:
                return
            idx = sel[0]
            if any(i != idx and e['name'] == name for i, e in enumerate(entries)):
                messagebox.showwarning("Duplicate", "That option already exists.", parent=dialog)
                return
            entries[idx]['name'] = name
            listbox.delete(idx)
            listbox.insert(idx, name)
            listbox.selection_set(idx)

        def delete_option():
            sel = listbox.curselection()
            if not sel:
                messagebox.showinfo("No Selection", "Select an option to delete.", parent=dialog)
                return
            if len(entries) <= 1:
                messagebox.showwarning("Not Allowed", "At least one option must remain.", parent=dialog)
                return
            idx = sel[0]
            del entries[idx]
            listbox.delete(idx)
            edit_var.set('')

        btn_row = tk.Frame(dialog)
        btn_row.pack(fill=tk.X, padx=10, pady=(0, 6))
        tk.Button(btn_row, text="Add", command=add_option).pack(side=tk.LEFT)
        tk.Button(btn_row, text="Rename", command=rename_option).pack(side=tk.LEFT, padx=(6, 0))
        tk.Button(btn_row, text="Delete", command=delete_option).pack(side=tk.LEFT, padx=(6, 0))

        def on_apply():
            self._apply_multi_xls_class_changes(original_entries, entries)
            dialog.destroy()

        def on_cancel():
            dialog.destroy()

        ok_row = tk.Frame(dialog)
        ok_row.pack(pady=10)
        tk.Button(ok_row, text="Apply", command=on_apply, width=10).pack(side=tk.LEFT, padx=5)
        tk.Button(ok_row, text="Cancel", command=on_cancel, width=10).pack(side=tk.LEFT, padx=5)

    def _apply_multi_xls_class_changes(self, original_entries, final_entries):
        """Apply the classification editor's changes: propagate renames to
        the sheets that had that option chosen, reassign the sheets that
        had a deleted option, and refresh the available options in every
        combobox."""
        original_by_id = {e['id']: e['name'] for e in original_entries}
        final_by_id = {e['id']: e['name'] for e in final_entries}

        rename_map = {}
        deleted_names = set()
        for id_, old_name in original_by_id.items():
            if id_ in final_by_id:
                new_name = final_by_id[id_]
                if new_name != old_name:
                    rename_map[old_name] = new_name
            else:
                deleted_names.add(old_name)

        self.multi_xls_classes = [e['name'] for e in final_entries]
        fallback = self.multi_xls_classes[0] if self.multi_xls_classes else ''

        # Propagate the rename/delete to every column's saved classification,
        # not just the one currently shown in the combobox.
        for col_classifications in self.multi_xls_classifications.values():
            for sheet_label, current in list(col_classifications.items()):
                if current in rename_map:
                    col_classifications[sheet_label] = rename_map[current]
                elif current in deleted_names:
                    col_classifications[sheet_label] = fallback

        for combo in self.multi_xls_class_combos.values():
            combo.configure(values=self.multi_xls_classes)

        if self.multi_xls_current_index is not None:
            self._sync_multi_xls_class_row_values(self.multi_xls_current_index)

    def _open_multi_xls_axis_limits_dialog(self):
        """Dialog to manually set the X/Y axis limits of the 'Multiple
        Files' top plot, or revert to auto-scaling."""
        if self._multi_xls_plot_ax is None:
            messagebox.showinfo("No Data", "Load and plot a column first.")
            return

        cur_xlim = self.multi_xls_xlim or self._multi_xls_plot_ax.get_xlim()
        cur_ylim = self.multi_xls_ylim or self._multi_xls_plot_ax.get_ylim()

        dialog = tk.Toplevel(self.root)
        dialog.title("Axis Limits - Top Plot")
        dialog.geometry("300x230")
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.resizable(False, False)

        tk.Label(dialog, text="X Axis", font=('Arial', 10, 'bold')).grid(
            row=0, column=0, columnspan=2, sticky='w', padx=10, pady=(12, 2))
        tk.Label(dialog, text="Min:").grid(row=1, column=0, sticky='e', padx=(10, 4))
        x_min_var = tk.StringVar(value=f"{cur_xlim[0]:.4g}")
        tk.Entry(dialog, textvariable=x_min_var, width=12).grid(row=1, column=1, sticky='w', padx=(0, 10), pady=2)
        tk.Label(dialog, text="Max:").grid(row=2, column=0, sticky='e', padx=(10, 4))
        x_max_var = tk.StringVar(value=f"{cur_xlim[1]:.4g}")
        tk.Entry(dialog, textvariable=x_max_var, width=12).grid(row=2, column=1, sticky='w', padx=(0, 10), pady=2)

        tk.Label(dialog, text="Y Axis", font=('Arial', 10, 'bold')).grid(
            row=3, column=0, columnspan=2, sticky='w', padx=10, pady=(12, 2))
        tk.Label(dialog, text="Min:").grid(row=4, column=0, sticky='e', padx=(10, 4))
        y_min_var = tk.StringVar(value=f"{cur_ylim[0]:.4g}")
        tk.Entry(dialog, textvariable=y_min_var, width=12).grid(row=4, column=1, sticky='w', padx=(0, 10), pady=2)
        tk.Label(dialog, text="Max:").grid(row=5, column=0, sticky='e', padx=(10, 4))
        y_max_var = tk.StringVar(value=f"{cur_ylim[1]:.4g}")
        tk.Entry(dialog, textvariable=y_max_var, width=12).grid(row=5, column=1, sticky='w', padx=(0, 10), pady=2)

        def apply_limits():
            try:
                xmin, xmax = float(x_min_var.get()), float(x_max_var.get())
                ymin, ymax = float(y_min_var.get()), float(y_max_var.get())
            except ValueError:
                messagebox.showerror("Invalid Value", "All limits must be numbers.", parent=dialog)
                return
            if xmin >= xmax or ymin >= ymax:
                messagebox.showerror("Invalid Range", "The minimum must be less than the maximum.", parent=dialog)
                return
            self.multi_xls_xlim = (xmin, xmax)
            self.multi_xls_ylim = (ymin, ymax)
            dialog.destroy()
            if self.multi_xls_current_index is not None:
                self._draw_multi_xls_plot(self.multi_xls_current_index)

        def reset_auto():
            self.multi_xls_xlim = None
            self.multi_xls_ylim = None
            dialog.destroy()
            if self.multi_xls_current_index is not None:
                self._draw_multi_xls_plot(self.multi_xls_current_index)

        btns = tk.Frame(dialog)
        btns.grid(row=6, column=0, columnspan=2, pady=18)
        tk.Button(btns, text="Auto", command=reset_auto, width=8).pack(side='left', padx=4)
        tk.Button(btns, text="Cancel", command=dialog.destroy, width=8).pack(side='left', padx=4)
        tk.Button(btns, text="Apply", command=apply_limits, width=8).pack(side='left', padx=4)

    def _open_multi_xls_heatmap_range_dialog(self):
        """Dialog to manually set the color range (min/max) of the
        'Multiple Files' heatmap, showing the range currently in use, or
        revert to auto-scaling (per sheet, or shared if 'Shared Color
        Scale' is on)."""
        if not self.multi_xls_datasets:
            messagebox.showinfo("No Data", "Load files first.")
            return

        matrices, _vmin, _vmax, _per_sheet_ranges = self._compute_multi_xls_heatmap_matrices()
        if not matrices:
            messagebox.showinfo("No Data", "There is no numeric data to compute a range from.")
            return

        # Combined range across all sheets, over the same normalized/smoothed
        # data the heatmap draws - a "current range" reference even when
        # each sheet uses its own scale.
        all_finite = np.concatenate([m[np.isfinite(m)].ravel() for m in matrices])
        auto_min, auto_max = float(all_finite.min()), float(all_finite.max())

        if self.multi_xls_heatmap_manual_range is not None:
            cur_min, cur_max = self.multi_xls_heatmap_manual_range
        else:
            cur_min, cur_max = auto_min, auto_max

        dialog = tk.Toplevel(self.root)
        dialog.title("Color Limits - Heatmap")
        dialog.geometry("320x210")
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.resizable(False, False)

        tk.Label(dialog, text="Current range in use:", font=('Arial', 9, 'bold')).grid(
            row=0, column=0, columnspan=2, sticky='w', padx=10, pady=(12, 0))
        tk.Label(dialog, text=f"{cur_min:.4g}  —  {cur_max:.4g}", font=('Arial', 9)).grid(
            row=1, column=0, columnspan=2, sticky='w', padx=10, pady=(0, 10))

        tk.Label(dialog, text="Min:").grid(row=2, column=0, sticky='e', padx=(10, 4))
        min_var = tk.StringVar(value=f"{cur_min:.4g}")
        tk.Entry(dialog, textvariable=min_var, width=12).grid(row=2, column=1, sticky='w', padx=(0, 10), pady=2)
        tk.Label(dialog, text="Max:").grid(row=3, column=0, sticky='e', padx=(10, 4))
        max_var = tk.StringVar(value=f"{cur_max:.4g}")
        tk.Entry(dialog, textvariable=max_var, width=12).grid(row=3, column=1, sticky='w', padx=(0, 10), pady=2)

        def apply_range():
            try:
                new_min, new_max = float(min_var.get()), float(max_var.get())
            except ValueError:
                messagebox.showerror("Invalid Value", "Min and Max must be numbers.", parent=dialog)
                return
            if new_min >= new_max:
                messagebox.showerror("Invalid Range", "The minimum must be less than the maximum.", parent=dialog)
                return
            self.multi_xls_heatmap_manual_range = (new_min, new_max)
            dialog.destroy()
            self._draw_multi_xls_heatmap()
            if self.multi_xls_current_index is not None:
                self._draw_multi_xls_plot(self.multi_xls_current_index)

        def reset_auto():
            self.multi_xls_heatmap_manual_range = None
            dialog.destroy()
            self._draw_multi_xls_heatmap()
            if self.multi_xls_current_index is not None:
                self._draw_multi_xls_plot(self.multi_xls_current_index)

        btns = tk.Frame(dialog)
        btns.grid(row=4, column=0, columnspan=2, pady=18)
        tk.Button(btns, text="Auto", command=reset_auto, width=8).pack(side='left', padx=4)
        tk.Button(btns, text="Cancel", command=dialog.destroy, width=8).pack(side='left', padx=4)
        tk.Button(btns, text="Apply", command=apply_range, width=8).pack(side='left', padx=4)

    def _distribute_multi_xls_right_paned_evenly(self):
        """Give every currently visible pane (the plot, and whichever of
        heatmap/correlation are toggled on) an equal share of the height,
        instead of ttk.PanedWindow's default of handing a newly added pane
        a small sliver. Scheduled with a short delay (like the tab's other
        one-shot sash positioning) since a pane just added/removed hasn't
        settled into its final geometry yet."""
        paned = self.multi_xls_right_paned
        if paned is None:
            return
        n = len(paned.panes())
        if n < 2:
            return
        total = paned.winfo_height()
        if total <= 1:
            return
        for i in range(1, n):
            paned.sashpos(i - 1, int(total * i / n))

    def _on_multi_xls_show_heatmap_toggle(self):
        """Add or remove the middle (heatmap) pane from the vertical
        PanedWindow, inserting it before the correlation pane if that one
        is already shown so the top-to-bottom order (plot, heatmap,
        correlation) stays fixed regardless of toggle order."""
        paned = self.multi_xls_right_paned
        if paned is None:
            return
        panes = paned.panes()
        shown = str(self.multi_xls_heatmap_frame) in panes
        if self.multi_xls_show_heatmap_var.get() and not shown:
            if str(self.multi_xls_correlation_frame) in panes:
                paned.insert(self.multi_xls_correlation_frame, self.multi_xls_heatmap_frame, weight=2)
            else:
                paned.add(self.multi_xls_heatmap_frame, weight=2)
            self._draw_multi_xls_heatmap()
        elif not self.multi_xls_show_heatmap_var.get() and shown:
            paned.forget(self.multi_xls_heatmap_frame)
        self.root.after(50, self._distribute_multi_xls_right_paned_evenly)

    def _on_multi_xls_show_correlation_toggle(self):
        """Add or remove the bottom (correlation) pane from the vertical
        PanedWindow - always goes at the end, so plain .add() is enough
        regardless of whether the heatmap pane is shown."""
        paned = self.multi_xls_right_paned
        if paned is None:
            return
        shown = str(self.multi_xls_correlation_frame) in paned.panes()
        if self.multi_xls_show_correlation_var.get() and not shown:
            paned.add(self.multi_xls_correlation_frame, weight=2)
            self._update_multi_xls_correlation_display()
        elif not self.multi_xls_show_correlation_var.get() and shown:
            paned.forget(self.multi_xls_correlation_frame)
        self.root.after(50, self._distribute_multi_xls_right_paned_evenly)

    def _on_multi_xls_show_labels_toggle(self):
        """Redraw both plots to show or hide each sheet's label under the
        X axis, without touching the data list's names."""
        if self.multi_xls_current_index is not None:
            self._draw_multi_xls_plot(self.multi_xls_current_index)
        self._draw_multi_xls_heatmap()

    def _on_multi_xls_smoothing_toggle(self):
        """Redraw both plots (line and heatmap) with Convex Envelope
        smoothing applied (or removed), or with the updated number of
        points."""
        if self.multi_xls_current_index is not None:
            self._draw_multi_xls_plot(self.multi_xls_current_index)
        self._draw_multi_xls_heatmap()

    def _on_multi_xls_show_auc_toggle(self):
        """Redraw the top plot with the area under each sheet's curve
        shaded and labeled (or removed), when 'Show Area Under Curve' is
        toggled."""
        if self.multi_xls_current_index is not None:
            self._draw_multi_xls_plot(self.multi_xls_current_index)

    def _on_multi_xls_show_sccd_toggle(self):
        """Redraw the top plot with amplitude/IEI/resting fluorescence/rise
        time/fall time drawn directly on each sheet's segment (or removed),
        when 'Show SCCD Metrics' is toggled."""
        if self.multi_xls_current_index is not None:
            self._draw_multi_xls_plot(self.multi_xls_current_index)

    def _on_multi_xls_peak_method_change(self, show_dialog=False):
        """Show the parameter dialog for the newly chosen Peak Finder
        method (reusing the same _PEAK_PARAM_SPECS/show_parameter_dialog
        Data Visualization used), cache the params, and redraw the top
        plot with peaks overlaid on every sheet's segment."""
        method = self.multi_xls_peak_method_var.get()
        if method != 'None':
            if show_dialog or method not in self.multi_xls_peak_method_params:
                from peak_functions import show_parameter_dialog
                spec = self._PEAK_PARAM_SPECS.get(method)
                if spec:
                    title, param_list = spec
                    new_params = show_parameter_dialog(self.root, title, param_list)
                    if new_params is None:
                        self.multi_xls_peak_method_var.set('None')
                    else:
                        self.multi_xls_peak_method_params[method] = new_params
        # SCCD Metrics needs an actually-selected peak finder method (its
        # amplitude/rise/fall/IEI values come from that method's detected
        # peaks) - re-read the var since a cancelled parameter dialog above
        # may have reset it back to 'None'.
        method_selected = self.multi_xls_peak_method_var.get() != 'None'
        self.multi_xls_menu_vista.entryconfigure(
            "Show SCCD Metrics (a,b,c,d,e)", state='normal' if method_selected else 'disabled')
        if not method_selected:
            self.multi_xls_show_sccd_var.set(False)

        if self.multi_xls_current_index is not None:
            self._draw_multi_xls_plot(self.multi_xls_current_index)

    def _open_multi_xls_smoothing_points_dialog(self):
        """Dialog to adjust the number of points used by the Convex
        Envelope smoothing of the 'Multiple Files' top plot."""
        dialog = tk.Toplevel(self.root)
        dialog.title("Smoothing Points")
        dialog.geometry("260x120")
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.resizable(False, False)

        row = tk.Frame(dialog)
        row.pack(padx=16, pady=(20, 8), fill='x')
        tk.Label(row, text="Number of points:").pack(side='left')
        points_var = tk.StringVar(value=str(self.multi_xls_smoothing_points_var.get()))
        ttk.Spinbox(row, from_=2, to=50, textvariable=points_var, width=6).pack(side='left', padx=(8, 0))

        def apply_points():
            try:
                n = int(points_var.get())
            except ValueError:
                messagebox.showerror("Invalid Value", "Must be an integer.", parent=dialog)
                return
            if not (2 <= n <= 50):
                messagebox.showerror("Invalid Value", "Must be between 2 and 50.", parent=dialog)
                return
            self.multi_xls_smoothing_points_var.set(n)
            dialog.destroy()

        btns = tk.Frame(dialog)
        btns.pack(side='bottom', pady=16)
        tk.Button(btns, text="Cancel", command=dialog.destroy, width=8).pack(side='left', padx=4)
        tk.Button(btns, text="Apply", command=apply_points, width=8).pack(side='left', padx=4)

    def _on_multi_xls_shared_scale_toggle(self):
        """Redraw the heatmap with a color scale shared across all sheets,
        or an independent scale for each sheet. Also redraws the line
        plot: its right margin depends on whether the heatmap will show a
        colorbar, so both stay aligned."""
        self._draw_multi_xls_heatmap()
        if self.multi_xls_current_index is not None:
            self._draw_multi_xls_plot(self.multi_xls_current_index)

    def _multi_xls_effective_shared_scale(self):
        """True when every sheet's heatmap image is drawn with the same
        color range - either because 'Shared Color Scale' is on, or
        because a manual range override is set (Color Limits). Used to
        decide whether to reserve/draw the heatmap colorbar and to keep
        the line plot's right margin aligned with it."""
        return self.multi_xls_shared_scale_var.get() or self.multi_xls_heatmap_manual_range is not None

    def _multi_xls_smoothing_points(self):
        """Convex Envelope key points when 'Smoothing' is on, else None."""
        if not self.multi_xls_smoothing_var.get():
            return None
        try:
            return self.multi_xls_smoothing_points_var.get()
        except tk.TclError:
            return None

    def _smooth_multi_xls_signal(self, values):
        """Apply Convex Envelope smoothing to a single sheet's column values
        when the 'Smoothing' checkbox is on."""
        n_points = self._multi_xls_smoothing_points()
        if n_points is None:
            return values
        return core_normalization.smooth_convex_envelope(values, n_points=n_points)

    def _smooth_multi_xls_matrix(self, m):
        """Smooth every data column of a normalized sheet matrix (samples x
        columns) for the heatmap, so it matches the top line plot when
        'Smoothing' is on. Missing samples stay missing."""
        n_points = self._multi_xls_smoothing_points()
        if n_points is None:
            return m
        m = np.asarray(m, dtype=float)
        return np.column_stack([core_normalization.smooth_keeping_gaps(m[:, c], n_points)
                                for c in range(m.shape[1])]) if m.shape[1] else m

    def _multi_xls_normalized_tables(self):
        """Every loaded sheet divided by the minimum chosen in View →
        Normalization (neclab_core.normalization.divide_by_min_tables)."""
        return core_normalization.divide_by_min_tables(
            [ds['df'] for ds in self.multi_xls_datasets], self.multi_xls_norm_mode_var.get())

    def _on_multi_xls_norm_mode_toggle(self):
        """Redraw both plots with the chosen normalization mode: by column
        (local, default), by sheet, by column across all sheets, or
        global (all columns and sheets). Both plots use the same mode, so
        both are redrawn."""
        if self.multi_xls_current_index is not None:
            self._draw_multi_xls_plot(self.multi_xls_current_index)
        self._draw_multi_xls_heatmap()

    def _compute_multi_xls_series(self, col_name):
        """For each loaded sheet that has column 'col_name', return
        (label, values) already interpolated, normalized and smoothed -
        the same processing that draws the top plot, factored out so the
        cache can reuse it. The normalization divisor depends on
        multi_xls_norm_mode_var:
        - 'local': minimum of that column, within each sheet (each sheet
          uses its own minimum).
        - 'sheet': minimum of the entire sheet (all its columns), within
          each sheet (same criterion as the heatmap).
        - 'column_global': minimum of that column, pooling every loaded
          sheet - a single value shared by all of them.
        - 'all_global': minimum of all columns and all sheets - a single
          value for absolutely everything loaded, regardless of the
          selected column.

        The result is cached (by column + normalization mode + smoothing),
        because a redraw triggered only by a panel resize doesn't change
        any of this data - this avoids reprocessing every sheet on every
        resize."""
        mode = self.multi_xls_norm_mode_var.get()
        smoothing_on = self.multi_xls_smoothing_var.get()
        try:
            smoothing_points = self.multi_xls_smoothing_points_var.get()
        except tk.TclError:
            smoothing_points = None
        cache_key = (id(self.multi_xls_datasets), col_name, mode, smoothing_on, smoothing_points)
        if self._multi_xls_series_cache_key == cache_key:
            return self._multi_xls_series_cache

        series = []
        for ds, table in zip(self.multi_xls_datasets, self._multi_xls_normalized_tables()):
            if col_name not in table.columns:
                continue
            values = core_normalization.fill_missing(table[col_name])
            if len(values) == 0:
                continue
            values = self._smooth_multi_xls_signal(values)
            series.append((ds['label'], values))

        self._multi_xls_series_cache_key = cache_key
        self._multi_xls_series_cache = series
        return series

    def _on_multi_xls_column_select(self, event=None):
        """Callback for when the user chooses a column in the sidebar list."""
        sel = self.multi_xls_column_listbox.curselection()
        if not sel or sel[0] >= len(self.multi_xls_common_columns):
            return
        self._draw_multi_xls_plot(sel[0])

    def _on_multi_xls_next_column(self):
        """Advance to the next column (e.g. Column 6 -> Column 7), wrapping
        back to the first after the last, and redraw both plots for it."""
        count = self.multi_xls_column_listbox.size()
        if count == 0:
            return
        current = self.multi_xls_current_index if self.multi_xls_current_index is not None else -1
        next_index = (current + 1) % count
        self.multi_xls_column_listbox.selection_clear(0, tk.END)
        self.multi_xls_column_listbox.selection_set(next_index)
        self.multi_xls_column_listbox.see(next_index)
        self._draw_multi_xls_plot(next_index)

    def _on_multi_xls_plot_frame_resize(self, event=None):
        """Redraw the line plot (with a small delay, to avoid redrawing on
        every pixel while the window is being dragged) so it keeps
        exactly filling the panel after a resize. While a sash is being
        dragged, nothing is scheduled: the (expensive, since it
        reprocesses every sheet's data) redraw happens only once, on
        release (see _on_multi_xls_sash_release), instead of risking the
        timer firing mid-drag, which would feel stuck."""
        if self._multi_xls_sash_dragging:
            return
        if self._multi_xls_plot_resize_job is not None:
            self.root.after_cancel(self._multi_xls_plot_resize_job)
        self._multi_xls_plot_resize_job = self.root.after(200, self._redraw_multi_xls_plot_for_resize)

    def _redraw_multi_xls_plot_for_resize(self):
        self._multi_xls_plot_resize_job = None
        if self.multi_xls_current_index is not None:
            self._draw_multi_xls_plot(self.multi_xls_current_index)

    def _on_multi_xls_heatmap_frame_resize(self, event=None):
        """Redraw the image panel (with a small delay) so it keeps
        exactly filling the panel after a resize. Same as in
        _on_multi_xls_plot_frame_resize, nothing is scheduled while a
        sash is being dragged."""
        if self._multi_xls_sash_dragging:
            return
        if self._multi_xls_heatmap_resize_job is not None:
            self.root.after_cancel(self._multi_xls_heatmap_resize_job)
        self._multi_xls_heatmap_resize_job = self.root.after(200, self._draw_multi_xls_heatmap)

    def _on_multi_xls_sash_release(self, event=None):
        """Redraw both plots immediately when the mouse is released after
        dragging the divider between the list and the plots, instead of
        waiting for the debounce timer used for window resizing (which
        does need that delay, since there is no "mouse released" event to
        hook into when the drag is controlled by the OS window manager
        instead of Tk)."""
        self._multi_xls_sash_dragging = False
        if self._multi_xls_plot_resize_job is not None:
            self.root.after_cancel(self._multi_xls_plot_resize_job)
            self._multi_xls_plot_resize_job = None
        if self._multi_xls_heatmap_resize_job is not None:
            self.root.after_cancel(self._multi_xls_heatmap_resize_job)
            self._multi_xls_heatmap_resize_job = None
        if self.multi_xls_current_index is not None:
            self._draw_multi_xls_plot(self.multi_xls_current_index)
        self._draw_multi_xls_heatmap()

    def _draw_multi_xls_plot(self, index):
        """Plot the column at position 'index' of each loaded sheet, side
        by side in the same figure, separated by vertical dashed lines.
        The plot's title uses the same label selected in the data list,
        and each sheet's labels are shown or hidden according to the
        'Show Data Names' checkbox. The canvas is created only once and
        reused on every redraw (see comment in __init__), resizing to
        exactly fit the panel so it's fully visible without scrolling."""
        if not self.multi_xls_datasets or self.multi_xls_plot_frame is None:
            return
        if index >= len(self.multi_xls_common_columns):
            return

        frame = self.multi_xls_plot_frame
        frame.update_idletasks()
        w_px, h_px = frame.winfo_width(), frame.winfo_height()
        if w_px <= 1 or h_px <= 1:
            # The panel isn't visible yet (e.g. the tab was just created).
            # Remember which column to plot; the <Configure> that fires
            # once the panel gets its real size will do the drawing.
            self.multi_xls_current_index = index
            self.multi_xls_current_column = self.multi_xls_common_columns[index]
            return

        col_name = self.multi_xls_common_columns[index]
        display_label = self.multi_xls_column_listbox.get(index)
        show_labels = self.multi_xls_show_labels_var.get()
        # This plot never draws a colorbar itself, so it always uses the
        # minimal right margin - never the heatmap-colorbar-sized one -
        # even while the heatmap pane is shown below it. That trades away
        # pixel-for-pixel x-axis alignment with the heatmap's plot (which
        # does reserve room for its own colorbar) in favor of never
        # showing blank space on this plot.
        reserve_colorbar = False

        self.multi_xls_current_column = col_name
        self.multi_xls_current_index = index
        self._sync_multi_xls_class_row_values(index)

        class_row_h_in = (self.multi_xls_class_row.winfo_height() or 30) / 100
        fig_width = w_px / 100
        fig_height = max(h_px / 100 - class_row_h_in, 2.0)

        if self._multi_xls_plot_canvas is None:
            if self.multi_xls_plot_placeholder is not None and self.multi_xls_plot_placeholder.winfo_exists():
                self.multi_xls_plot_placeholder.destroy()
                self.multi_xls_plot_placeholder = None
            self.multi_xls_fig, self._multi_xls_plot_ax = plt.subplots(figsize=(fig_width, fig_height))
            self._multi_xls_plot_canvas = FigureCanvasTkAgg(self.multi_xls_fig, master=frame)
            self._multi_xls_plot_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        else:
            self._multi_xls_plot_ax.clear()
            # forward=False: only updates the figure's internal size,
            # without telling Tk to resize the canvas widget.
            self.multi_xls_fig.set_size_inches(fig_width, fig_height, forward=False)

        peak_method = self.multi_xls_peak_method_var.get()
        peak_params = (self.multi_xls_peak_method_params.get(peak_method)
                        if peak_method != 'None' else None)
        show_smoothing_points = (self.multi_xls_smoothing_var.get()
                                  and self.multi_xls_show_smoothing_points_var.get())
        try:
            smoothing_points_n = self.multi_xls_smoothing_points_var.get()
        except tk.TclError:
            smoothing_points_n = None
        show_auc = self.multi_xls_show_auc_var.get()
        show_sccd = self.multi_xls_show_sccd_var.get()

        ax = self._multi_xls_plot_ax
        offset = 0
        tick_positions = []
        tick_labels = []
        bounds = []
        peak_legend_added = False
        baseline_legend_added = False
        sccd_legend_added = False
        auc_annotations = []
        for label, values in self._compute_multi_xls_series(col_name):
            n = len(values)
            x = np.arange(offset, offset + n)
            line, = ax.plot(x, values, linewidth=0.8)
            if offset > 0:
                ax.axvline(offset, color=_C['sub'], linestyle='--', linewidth=1, alpha=0.6)
            tick_positions.append(offset + n / 2)
            tick_labels.append(label)
            bounds.append((offset, offset + n))

            if show_auc and n >= 2:
                area = float(_trapz(values, x))
                auc_annotations.append((x, values, offset + n / 2, area, line.get_color()))

            if peak_params is not None:
                from peak_functions import compute_peaks
                peaks = compute_peaks(values.reshape(-1, 1), 0, peak_method, peak_params)
                if peaks:
                    peaks = np.asarray(peaks, dtype=int)
                    ax.scatter(offset + peaks, values[peaks], color='crimson', s=20, zorder=5,
                               label=None if peak_legend_added else 'Peaks')
                    peak_legend_added = True

                    if show_sccd:
                        from peak_functions import compute_sccd_metrics, draw_sccd_metrics_overlay
                        metrics = compute_sccd_metrics(values, peaks)
                        if metrics and metrics['events']:
                            draw_sccd_metrics_overlay(
                                ax, offset, values, metrics, show_legend_labels=not sccd_legend_added)
                            sccd_legend_added = True

            if show_smoothing_points and smoothing_points_n is not None and n >= 2:
                from peak_functions import convex_envelope_lowest_points
                try:
                    px, py = convex_envelope_lowest_points(values, n_points=smoothing_points_n)
                except Exception:
                    px = None
                if px is not None and len(px) > 0:
                    baseline = np.interp(np.arange(n), px, py)
                    first = not baseline_legend_added
                    ax.plot(x, baseline, color='darkorange', linewidth=1.1, linestyle='--',
                            label='Baseline' if first else None)
                    ax.scatter(offset + px, py, color='darkorange', s=18, zorder=5,
                               label='Lowest points used' if first else None)
                    baseline_legend_added = True

            offset += n

        ax.set_xticks(tick_positions)
        if show_labels:
            ax.set_xticklabels(tick_labels, rotation=30, ha='right', fontsize=8)
        else:
            ax.set_xticklabels([])
        if auc_annotations:
            total_auc = sum(area for *_rest, area, _color in auc_annotations)
            ax.set_title(f'{display_label}\nTotal AUC = {total_auc:,.2f}')
        else:
            ax.set_title(display_label)
        norm_mode = self.multi_xls_norm_mode_var.get()
        if norm_mode == 'sheet':
            ax.set_ylabel('Value / minimum of the entire sheet')
        elif norm_mode == 'column_global':
            ax.set_ylabel('Value / minimum of the column (all sheets)')
        elif norm_mode == 'all_global':
            ax.set_ylabel('Value / global minimum (all columns and sheets)')
        elif norm_mode == 'none':
            ax.set_ylabel('Value (not normalized)')
        else:
            ax.set_ylabel('Value / minimum of the column')

        # Manual axis limits set via "Axis Limits", if any; otherwise fit
        # tightly to the data range (matching the heatmap below) instead of
        # matplotlib's default 5% autoscale padding on each side.
        if self.multi_xls_xlim is not None:
            ax.set_xlim(self.multi_xls_xlim)
        else:
            ax.set_xlim(0, offset)
        if self.multi_xls_ylim is not None:
            ax.set_ylim(self.multi_xls_ylim)

        # AUC shading/labels are added last, once the final y-limits are
        # known (manual override or autoscaled). The shaded area is capped
        # at the axis's own floor (y_bottom) instead of 0, so it never pulls
        # the y-axis down to show the curve all the way to zero - the
        # visible range stays whatever it already was without this option.
        # The AUC value itself is still the true area down to zero
        # (trapezoidal rule), only its shading is capped.
        if auc_annotations:
            y_bottom, y_top = ax.get_ylim()
            auc_legend_added = False
            for x, values, mid_x, area, color in auc_annotations:
                ax.fill_between(x, values, y_bottom, color=color, alpha=0.15,
                                 label='Area Under Curve' if not auc_legend_added else None)
                auc_legend_added = True
                ax.text(mid_x, y_top, f'AUC = {area:,.2f}',
                        fontsize=7, ha='center', va='top', color=color,
                        fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                                  edgecolor=color, linewidth=0.8, alpha=0.9))
            ax.set_ylim(y_bottom, y_top)

        if peak_legend_added or baseline_legend_added or auc_annotations or sccd_legend_added:
            # SCCD's IEI brackets occupy the bottom of the plot, so push the
            # legend to the top when that overlay is on; otherwise keep it
            # at the bottom, since the AUC boxed labels (when shown) sit at
            # the top of the plot and would collide with an upper legend.
            legend_loc = 'upper right' if sccd_legend_added else 'lower right'
            ax.legend(fontsize=7, loc=legend_loc)

        # Margins are computed in inches (not tight_layout's auto-padding or a
        # fixed fraction) so the axes always use as much of the panel as
        # possible: the bottom margin shrinks when the rotated sheet-name
        # labels are hidden, and the shared left/right bounds keep this plot
        # aligned with the heatmap below regardless of panel width.
        left, right, top, bottom = _multi_xls_axes_margins(
            fig_width, fig_height, show_labels, reserve_colorbar)
        self.multi_xls_fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)

        self._multi_xls_plot_canvas.draw()

        self._position_multi_xls_class_row(ax, bounds)
        self.btn_multi_xls_next_column.lift()

    def _compute_multi_xls_heatmap_matrices(self):
        """Return (matrices, vmin, vmax, per_sheet_ranges) for the
        heatmap: each normalized and transposed matrix (rows=data
        columns, columns=samples); vmin/vmax (or None, None if a shared
        scale doesn't apply); and a list of per-sheet (min, max) for when
        it doesn't. Returns (None, None, None, None) if there is no
        finite data.

        Uses the same normalization mode (multi_xls_norm_mode_var) as the
        line plot above, adapted to the fact that here each sheet is
        shown in full (all its columns at once, one per row):
        - 'local': each row (data column) is normalized against its own
          minimum, computed only within that sheet.
        - 'sheet': the entire sheet (all its columns together) is
          normalized against a single minimum, within that sheet
          (this heatmap's original behavior).
        - 'column_global': each row (data column, by position) is
          normalized against the minimum of that same column position,
          pooling every loaded sheet.
        - 'all_global': a single minimum for absolutely everything loaded.

        If 'Smoothing' is on, each row (data column) also goes through
        the same Convex Envelope used by the line plot above
        (_smooth_multi_xls_signal), so the heatmap matches what that plot
        shows.

        Cached by (datasets, normalization mode, shared scale, smoothing,
        smoothing points) - none of this changes with the panel's size,
        so a redraw triggered only by a resize reuses the result instead
        of reprocessing every sheet."""
        mode = self.multi_xls_norm_mode_var.get()
        shared_scale = self.multi_xls_shared_scale_var.get()
        smoothing_on = self.multi_xls_smoothing_var.get()
        try:
            smoothing_points = self.multi_xls_smoothing_points_var.get()
        except tk.TclError:
            smoothing_points = None
        cache_key = (id(self.multi_xls_datasets), mode, shared_scale, smoothing_on, smoothing_points)
        if self._multi_xls_heatmap_matrices_cache_key == cache_key:
            return self._multi_xls_heatmap_matrices_cache

        raw_matrices = [ds['df'].to_numpy(dtype=float) for ds in self.multi_xls_datasets]
        finite_vals = (np.concatenate([m[np.isfinite(m)].ravel() for m in raw_matrices])
                       if raw_matrices else np.array([]))
        if finite_vals.size == 0:
            result = (None, None, None, None)
        else:
            # Same normalization as the line plot (neclab_core.normalization),
            # each sheet shown in full: rows = data columns, columns = samples.
            matrices = [self._smooth_multi_xls_matrix(t.to_numpy(dtype=float)).T
                        for t in self._multi_xls_normalized_tables()]

            per_sheet_ranges = []
            for m in matrices:
                finite = m[np.isfinite(m)]
                per_sheet_ranges.append((float(finite.min()), float(finite.max())))

            vmin = vmax = None
            if shared_scale:
                norm_finite = np.concatenate([m[np.isfinite(m)].ravel() for m in matrices])
                vmin, vmax = float(norm_finite.min()), float(norm_finite.max())

            result = (matrices, vmin, vmax, per_sheet_ranges)

        self._multi_xls_heatmap_matrices_cache_key = cache_key
        self._multi_xls_heatmap_matrices_cache = result
        return result

    def _draw_multi_xls_heatmap(self):
        """Draw, for each loaded sheet, an image where the X axis is the
        samples (the same axis as the line plot above) and the Y axis is
        the columns (the data series); each pixel's color represents its
        value divided by a minimum, computed according to the mode chosen
        in the 'Normalization' submenu (see
        _compute_multi_xls_heatmap_matrices) - the same mode used by the
        line plot above. If a manual range is set
        (multi_xls_heatmap_manual_range, see
        _open_multi_xls_heatmap_range_dialog), every sheet uses that
        range; otherwise, if 'Shared Color Scale' is on, every sheet
        shares the same automatic scale; otherwise, each sheet uses its
        own automatic range. Each sheet's images are placed side by side.
        The canvas is created only once and reused on every redraw (see
        comment in __init__), resizing to exactly fit the panel."""
        if self.multi_xls_heatmap_frame is None:
            return

        if not self.multi_xls_datasets:
            if self.multi_xls_heatmap_fig is not None:
                plt.close(self.multi_xls_heatmap_fig)
                self.multi_xls_heatmap_fig = None
            self._multi_xls_heatmap_canvas = None
            self._multi_xls_heatmap_ax = None
            self._multi_xls_heatmap_colorbar = None
            for w in list(self.multi_xls_heatmap_frame.winfo_children()):
                w.destroy()
            self.multi_xls_heatmap_placeholder = tk.Label(
                self.multi_xls_heatmap_frame, text="Sheet images will appear here",
                font=('Arial', 14), bg=_C['panel'], fg=_C['sub'])
            self.multi_xls_heatmap_placeholder.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
            return

        frame = self.multi_xls_heatmap_frame
        frame.update_idletasks()
        w_px, h_px = frame.winfo_width(), frame.winfo_height()
        if w_px <= 1 or h_px <= 1:
            return

        shared_scale = self.multi_xls_shared_scale_var.get()
        manual_range = self.multi_xls_heatmap_manual_range
        effective_shared = shared_scale or manual_range is not None
        matrices, vmin, vmax, per_sheet_ranges = self._compute_multi_xls_heatmap_matrices()
        if matrices is None:
            return

        show_labels = self.multi_xls_show_labels_var.get()
        fig_width = w_px / 100
        fig_height = h_px / 100

        if self._multi_xls_heatmap_canvas is None:
            if self.multi_xls_heatmap_placeholder is not None and self.multi_xls_heatmap_placeholder.winfo_exists():
                self.multi_xls_heatmap_placeholder.destroy()
                self.multi_xls_heatmap_placeholder = None
            self.multi_xls_heatmap_fig, self._multi_xls_heatmap_ax = plt.subplots(figsize=(fig_width, fig_height))
            self._multi_xls_heatmap_canvas = FigureCanvasTkAgg(self.multi_xls_heatmap_fig, master=frame)
            self._multi_xls_heatmap_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        else:
            # Clear the whole figure (not just the axes) so the colorbar's
            # axes from the previous draw is discarded too - trying to
            # remove() just the old colorbar while reusing the main axes
            # left it in a broken state on the next redraw.
            self.multi_xls_heatmap_fig.clear()
            self._multi_xls_heatmap_ax = self.multi_xls_heatmap_fig.add_subplot(111)
            self._multi_xls_heatmap_colorbar = None
            # forward=False: only updates the figure's internal size,
            # without telling Tk to resize the canvas widget (that used
            # to trigger a new <Configure> on every redraw and caused an
            # infinite redraw loop).
            self.multi_xls_heatmap_fig.set_size_inches(fig_width, fig_height, forward=False)

        ax = self._multi_xls_heatmap_ax
        offset = 0
        tick_positions = []
        tick_labels = []
        im = None
        for ds, matrix, sheet_range in zip(self.multi_xls_datasets, matrices, per_sheet_ranges):
            n_cols, n_samples = matrix.shape
            if manual_range is not None:
                im_vmin, im_vmax = manual_range
            elif shared_scale:
                im_vmin, im_vmax = vmin, vmax
            else:
                im_vmin, im_vmax = sheet_range
            im = ax.imshow(matrix, aspect='auto', cmap=_MULTI_XLS_HEATMAP_CMAP, vmin=im_vmin, vmax=im_vmax,
                           extent=(offset, offset + n_samples, n_cols, 0))
            if offset > 0:
                ax.axvline(offset, color='white', linewidth=1.5)
            tick_positions.append(offset + n_samples / 2)
            tick_labels.append(ds['label'])
            offset += n_samples

        ax.set_xlim(0, offset)
        ax.set_xticks(tick_positions)
        if show_labels:
            ax.set_xticklabels(tick_labels, rotation=30, ha='right', fontsize=8)
        else:
            ax.set_xticklabels([])
        ax.set_ylabel('Column')
        norm_mode_desc = {
            'local': 'value / minimum of each column in each sheet',
            'sheet': 'value / minimum of each sheet',
            'column_global': 'value / minimum of each column (all sheets)',
            'all_global': 'value / global minimum (all columns and sheets)',
            'none': 'value, not normalized',
        }.get(self.multi_xls_norm_mode_var.get(), 'value / minimum of each sheet')
        if manual_range is not None:
            ax.set_title(f'All sheets ({norm_mode_desc}, manual range)')
        elif shared_scale:
            ax.set_title(f'All sheets ({norm_mode_desc})')
        else:
            ax.set_title(f'All sheets ({norm_mode_desc}, per-sheet individual scale)')
        # Same shared left/right bounds as the top line plot (see
        # _multi_xls_axes_margins), so a sample's x-position lines up
        # vertically between the two. The colorbar (when shown) goes in its
        # own explicit axes carved out of the reserved right margin, instead
        # of letting fig.colorbar() shrink ax to make room for it.
        left, right, top, bottom = _multi_xls_axes_margins(
            fig_width, fig_height, show_labels, effective_shared)
        self.multi_xls_heatmap_fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
        pos = ax.get_position()
        if effective_shared and im is not None:
            cax_left = right + _MULTI_XLS_CBAR_GAP_IN / fig_width
            cax_width = _MULTI_XLS_CBAR_WIDTH_IN / fig_width
            cax = self.multi_xls_heatmap_fig.add_axes([cax_left, pos.y0, cax_width, pos.height])
            self._multi_xls_heatmap_colorbar = self.multi_xls_heatmap_fig.colorbar(im, cax=cax)

        self._multi_xls_heatmap_canvas.draw()

    def _save_multi_xls_plot_image(self):
        """Save the combined line plot of 'Multiple Files' to a file."""
        if self.multi_xls_fig is None:
            return
        from tkinter.filedialog import asksaveasfilename
        filename = asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"),
                       ("TIFF files", "*.tiff"), ("SVG files", "*.svg"),
                       ("EPS files", "*.eps"), ("All Files", "*.*")],
            title="Save Plot Image"
        )
        if filename:
            self.multi_xls_fig.savefig(filename, dpi=300, bbox_inches='tight')

    def _save_multi_xls_heatmap_image(self):
        """Save the heatmap image of 'Multiple Files' to a file."""
        if self.multi_xls_heatmap_fig is None:
            return
        from tkinter.filedialog import asksaveasfilename
        filename = asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"),
                       ("TIFF files", "*.tiff"), ("SVG files", "*.svg"),
                       ("EPS files", "*.eps"), ("All Files", "*.*")],
            title="Save Heatmap Image"
        )
        if filename:
            self.multi_xls_heatmap_fig.savefig(filename, dpi=300, bbox_inches='tight')

    def _save_multi_xls_smoothed_data(self):
        """Save, into a single .xlsx or .csv file, all the common columns
        with exactly the same processing shown in the top plot
        (interpolated, normalized according to 'multi_xls_norm_mode_var'
        and - if 'Smoothing' is on - smoothed with Convex Envelope), for
        each loaded sheet. Each sheet's data is stacked one below the
        other in a single spreadsheet (or a single CSV), separated by 20
        blank rows, instead of a separate Excel sheet for each. Unlike
        the plot, which only shows the selected column, this exports all
        the common columns. Processing and saving run in a separate
        thread (see _run_with_progress_window) so the progress window
        doesn't become unresponsive with large files."""
        if not self.multi_xls_datasets or not self.multi_xls_common_columns:
            messagebox.showwarning("No Data", "Load data first.")
            return

        from tkinter.filedialog import asksaveasfilename

        filename = asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx"), ("CSV files", "*.csv"), ("All Files", "*.*")],
            title="Save Smoothed Data"
        )
        if not filename:
            return

        # Snapshot everything the worker thread needs up front, since Tk
        # widgets/variables aren't safe to read from a background thread -
        # the worker only ever touches these plain Python/pandas values.
        datasets = list(self.multi_xls_datasets)
        common_columns = list(self.multi_xls_common_columns)
        norm_mode = self.multi_xls_norm_mode_var.get()
        smoothing_on = self.multi_xls_smoothing_var.get()
        try:
            smoothing_points = self.multi_xls_smoothing_points_var.get()
        except tk.TclError:
            smoothing_points = None

        def worker(report_progress, report_error):
            import pandas as pd

            gap_rows = 20
            n_steps = len(datasets) + 1  # +1 for the final write step

            # Same normalization as the plot (neclab_core.normalization), for
            # every common column - not just the one currently on screen.
            tables = core_normalization.divide_by_min_tables([ds['df'] for ds in datasets], norm_mode)

            blocks = []
            for i, (ds, table) in enumerate(zip(datasets, tables)):
                report_progress(i, n_steps, f"Processing {ds['label']}  ({i + 1}/{len(datasets)})")

                out_cols = {}
                for col_name in common_columns:
                    if col_name not in table.columns:
                        continue
                    values = core_normalization.fill_missing(table[col_name])
                    if smoothing_on:
                        values = core_normalization.smooth_convex_envelope(values, n_points=smoothing_points)
                    out_cols[col_name] = values
                blocks.append(pd.DataFrame(out_cols))

            report_progress(len(datasets), n_steps, "Saving file...")
            stacked = []
            for i, block in enumerate(blocks):
                stacked.append(block)
                if i < len(blocks) - 1:
                    stacked.append(pd.DataFrame(np.nan, index=range(gap_rows), columns=block.columns))
            combined = pd.concat(stacked, ignore_index=True)
            if filename.lower().endswith('.csv'):
                combined.to_csv(filename, index=False, header=False)
            else:
                combined.to_excel(filename, index=False, header=False, engine='xlsxwriter')
            return filename

        self._run_with_progress_window(
            title="Saving Data", message="Saving smoothed data...",
            maximum=len(datasets) + 1, worker_fn=worker,
            on_complete=lambda fn: messagebox.showinfo("Saved", f"Data saved to:\n{fn}"),
            on_error=lambda exc: messagebox.showerror("Error", f"Could not save the file:\n{exc}"),
        )

    def _multi_xls_concatenated_column(self, col_name):
        """Return the single concatenated vector for 'col_name' across
        every loaded sheet, in the same order/segments as the top plot
        (via _compute_multi_xls_series) - used for correlation and the
        Dendrogram tab, both of which need one full-length vector per
        selected column rather than per-sheet segments."""
        series = self._compute_multi_xls_series(col_name)
        if not series:
            return np.array([])
        return np.concatenate([values for _, values in series])

    def _add_to_multi_xls_selection(self):
        """Add the highlighted Data Column to the Selection list (single
        selection, so at most one new entry per click)."""
        sel = self.multi_xls_column_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        if idx not in self.multi_xls_selection_indices:
            self.multi_xls_selection_indices.append(idx)
            self.multi_xls_selection_indices.sort()
            self.multi_xls_selection_listbox.delete(0, tk.END)
            for i in self.multi_xls_selection_indices:
                self.multi_xls_selection_listbox.insert(tk.END, self.multi_xls_column_listbox.get(i))
            self._update_multi_xls_correlation_display()

    def _remove_from_multi_xls_selection(self):
        """Remove the highlighted entry from the Selection list."""
        sel = self.multi_xls_selection_listbox.curselection()
        if not sel:
            return
        list_idx = sel[0]
        self.multi_xls_selection_listbox.delete(list_idx)
        self.multi_xls_selection_indices.pop(list_idx)
        self._update_multi_xls_correlation_display()

    def _update_multi_xls_correlation_display(self):
        """Refresh the correlation heatmap in the bottom-most pane, computed
        over the concatenated cross-sheet series of every column currently
        in Selection (see _multi_xls_concatenated_column)."""
        if self.multi_xls_correlation_frame is None:
            return

        for widget in list(self.multi_xls_correlation_frame.winfo_children()):
            widget.destroy()

        if self._multi_xls_corr_fig is not None:
            plt.close(self._multi_xls_corr_fig)
            self._multi_xls_corr_fig = None
        self._multi_xls_corr_df = None
        if self.multi_xls_menu_grafica is not None:
            self.multi_xls_menu_grafica.entryconfigure("Save Correlation Data...", state='disabled')

        if len(self.multi_xls_selection_indices) < 2:
            tk.Label(
                self.multi_xls_correlation_frame,
                text="Add 2+ columns to Selection to see correlation",
                font=('Arial', 12), bg=_C['panel'], fg=_C['sub']
            ).pack(fill=tk.BOTH, expand=True)
            return

        import pandas as pd
        method = self.multi_xls_corr_method_var.get()
        col_labels = [self.multi_xls_column_listbox.get(i) for i in self.multi_xls_selection_indices]
        cols = {label: self._multi_xls_concatenated_column(self.multi_xls_common_columns[i])
                for i, label in zip(self.multi_xls_selection_indices, col_labels)}
        min_len = min(len(v) for v in cols.values())
        if min_len == 0:
            tk.Label(
                self.multi_xls_correlation_frame,
                text="Selected columns have no overlapping data",
                font=('Arial', 12), bg=_C['panel'], fg=_C['sub']
            ).pack(fill=tk.BOTH, expand=True)
            return
        df = pd.DataFrame({label: v[:min_len] for label, v in cols.items()})
        corr = core_correlation.correlation_matrix(df, method)
        self._multi_xls_corr_df = corr
        if self.multi_xls_menu_grafica is not None:
            self.multi_xls_menu_grafica.entryconfigure("Save Correlation Data...", state='normal')

        self._multi_xls_corr_fig, ax = plt.subplots()
        cax = ax.matshow(corr.values, cmap='jet', vmin=-1, vmax=1)
        ax.set_xticks(range(len(col_labels)))
        ax.set_yticks(range(len(col_labels)))
        if self.multi_xls_show_corr_labels_var.get():
            ax.set_xticklabels(col_labels, rotation=45, ha='left', fontsize=8)
            ax.set_yticklabels(col_labels, fontsize=8)
        else:
            ax.set_xticklabels([])
            ax.set_yticklabels([])
        self._multi_xls_corr_fig.colorbar(cax, ax=ax, ticks=[-1, 0, 1], shrink=0.8)
        ax.set_title(f'{method.capitalize()} Correlation (Selection)', pad=20)
        self._multi_xls_corr_fig.tight_layout()

        corr_canvas = FigureCanvasTkAgg(self._multi_xls_corr_fig, master=self.multi_xls_correlation_frame)
        corr_canvas.draw()
        corr_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _save_multi_xls_correlation_image(self):
        """Save the current correlation heatmap to a file."""
        if self._multi_xls_corr_fig is None:
            messagebox.showwarning("No Plot", "Add 2+ columns to Selection first.")
            return
        from tkinter.filedialog import asksaveasfilename
        filename = asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"),
                       ("TIFF files", "*.tiff"), ("SVG files", "*.svg"),
                       ("EPS files", "*.eps"), ("All Files", "*.*")],
            title="Save Correlation Image"
        )
        if filename:
            self._multi_xls_corr_fig.savefig(filename, dpi=300, bbox_inches='tight')

    def _save_multi_xls_correlation_data(self):
        """Save the current correlation matrix values to a CSV or Excel file."""
        if self._multi_xls_corr_df is None:
            return
        from tkinter.filedialog import asksaveasfilename
        filename = asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("Excel files", "*.xlsx"),
                       ("All Files", "*.*")],
            title="Save Correlation Data"
        )
        if not filename:
            return
        if filename.lower().endswith(('.xlsx', '.xls')):
            self._multi_xls_corr_df.to_excel(filename, sheet_name='Correlation', engine='xlsxwriter')
        else:
            self._multi_xls_corr_df.to_csv(filename)
        messagebox.showinfo("Saved", f"Correlation matrix saved to:\n{filename}")

    def _save_multi_xls_peaks_csv(self):
        """Run the current Peak Finder method on every column in Selection,
        for every loaded sheet, and save the peak flags (one row per
        sample, 1 where a peak was found) to a CSV or Excel file - the
        Multiple Files equivalent of Data Visualization's per-column peak
        export, expanded across sheets."""
        method = self.multi_xls_peak_method_var.get()
        if method == 'None':
            messagebox.showwarning("No Peak Method", "Select a peak finder method first.")
            return
        if not self.multi_xls_selection_indices:
            messagebox.showwarning("No Selection", "Add columns to Selection first.")
            return
        params = self.multi_xls_peak_method_params.get(method)
        if params is None:
            messagebox.showwarning("No Parameters",
                                   "Choose the peak finder method on a column first to set parameters.")
            return

        from tkinter.filedialog import asksaveasfilename
        from peak_functions import compute_peaks
        import pandas as pd

        filename = asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("Excel files", "*.xlsx"), ("All Files", "*.*")],
            title="Save Peaks CSV"
        )
        if not filename:
            return

        rows = []
        for idx in self.multi_xls_selection_indices:
            col_name = self.multi_xls_common_columns[idx]
            col_label = self.multi_xls_column_listbox.get(idx)
            for label, values in self._compute_multi_xls_series(col_name):
                peaks = compute_peaks(values.reshape(-1, 1), 0, method, params)
                flags = np.zeros(len(values), dtype=int)
                if peaks:
                    flags[np.asarray(peaks, dtype=int)] = 1
                for sample_idx, flag in enumerate(flags):
                    rows.append({'Column': col_label, 'Sheet': label,
                                 'Sample_Index': sample_idx, 'Peak_Flag': flag})

        df_peaks = pd.DataFrame(rows)
        if filename.lower().endswith(('.xlsx', '.xls')):
            df_peaks.to_excel(filename, index=False, engine='xlsxwriter')
        else:
            df_peaks.to_csv(filename, index=False)
        messagebox.showinfo("Saved", f"Peak data saved to:\n{filename}")

    def _save_multi_xls_classifications(self):
        """Save, for each data column and each loaded sheet, the chosen
        classification (one row per column, one column per sheet), to an
        .xlsx or .csv file. Combinations not classified yet still use the
        same default value (the sheet's name) shown in the interface."""
        if not self.multi_xls_datasets or not self.multi_xls_common_columns:
            messagebox.showwarning("No Data", "Load data first.")
            return

        from tkinter.filedialog import asksaveasfilename
        import pandas as pd

        filename = asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx"), ("CSV files", "*.csv"), ("All Files", "*.*")],
            title="Save Classifications"
        )
        if not filename:
            return

        sheet_labels = [ds['label'] for ds in self.multi_xls_datasets]
        rows = []
        for i, col_name in enumerate(self.multi_xls_common_columns):
            saved = self.multi_xls_classifications.get(i, {})
            row = {'Column': col_name}
            for label in sheet_labels:
                row[label] = saved.get(label, label)
            rows.append(row)

        # Also persist the classification options themselves, in their
        # current order, as an extra column -- so loading this file back
        # later can restore that exact dropdown ordering instead of just
        # inferring it from whichever cell values happen to appear first.
        for _ in range(max(0, len(self.multi_xls_classes) - len(rows))):
            rows.append({'Column': ''})
        for i, row in enumerate(rows):
            row['_ClassOptions'] = self.multi_xls_classes[i] if i < len(self.multi_xls_classes) else ''

        df = pd.DataFrame(rows).set_index('Column')
        if filename.lower().endswith('.csv'):
            df.to_csv(filename)
        else:
            df.to_excel(filename, engine='xlsxwriter')

        messagebox.showinfo("Saved", f"Classifications saved to:\n{filename}")

    def _load_multi_xls_classifications(self):
        """Load previously saved classifications (same format as "Save
        Classifications": one row per data column, one column per sheet)
        and apply them to the columns/sheets that match by name with what
        is currently loaded. Any new classification value is added to the
        options available in the comboboxes."""
        if not self.multi_xls_datasets or not self.multi_xls_common_columns:
            messagebox.showwarning("No Data", "Load data first.")
            return

        from tkinter.filedialog import askopenfilename
        import pandas as pd

        filename = askopenfilename(
            filetypes=[("Excel files", "*.xlsx"), ("CSV files", "*.csv"), ("All Files", "*.*")],
            title="Load Classifications"
        )
        if not filename:
            return

        if filename.lower().endswith('.csv'):
            df = pd.read_csv(filename, index_col=0)
        else:
            df = pd.read_excel(filename, index_col=0)

        # Restore the classification options in the exact order they were
        # saved in, if that column is present, rather than only inferring an
        # order from whichever cell values happen to be encountered first.
        restored_classes = []
        if '_ClassOptions' in df.columns:
            for val in df['_ClassOptions']:
                if pd.isna(val):
                    continue
                val = str(val)
                if val and val not in restored_classes:
                    restored_classes.append(val)
            df = df.drop(columns=['_ClassOptions'])

        column_to_index = {name: i for i, name in enumerate(self.multi_xls_common_columns)}
        sheet_labels = {ds['label'] for ds in self.multi_xls_datasets}
        matched_sheets = [label for label in df.columns if label in sheet_labels]

        applied = 0
        new_classes = []
        for col_name, row in df.iterrows():
            col_idx = column_to_index.get(str(col_name))
            if col_idx is None:
                continue
            for label in matched_sheets:
                value = row[label]
                if pd.isna(value):
                    continue
                value = str(value)
                self.multi_xls_classifications.setdefault(col_idx, {})[label] = value
                applied += 1
                if value not in restored_classes and value not in new_classes:
                    new_classes.append(value)

        if not matched_sheets:
            messagebox.showwarning(
                "No Matches",
                "No column or sheet in the file matches the loaded data."
            )
            return

        if restored_classes or new_classes:
            # Saved order first, then anything from the current session or
            # the loaded data that wasn't part of the saved options list.
            combined = list(restored_classes)
            for c in self.multi_xls_classes:
                if c not in combined:
                    combined.append(c)
            for c in new_classes:
                if c not in combined:
                    combined.append(c)
            self.multi_xls_classes = combined
            for combo in self.multi_xls_class_combos.values():
                combo.configure(values=self.multi_xls_classes)

        if self.multi_xls_current_index is not None:
            self._sync_multi_xls_class_row_values(self.multi_xls_current_index)

        messagebox.showinfo("Loaded", f"Applied {applied} classifications from:\n{filename}")

    # ==================== IMAGE PROCESSING METHODS ====================
    
    def _load_default_image(self):
        """Load a default image or show a placeholder."""
        # Create placeholder image
        pil_img = Image.new('RGB', (400, 300), color='#1e1e1e')
        self._display_pil_image(pil_img)

    def _display_pil_image(self, pil_img):
        """Show a PIL image in the main label."""
        # Get the frame's available size
        self.image_frame.update_idletasks()
        frame_width = self.image_frame.winfo_width() - 20
        frame_height = self.image_frame.winfo_height() - 20

        if frame_width < 100:
            frame_width = int(self.width * 0.7)
        if frame_height < 100:
            frame_height = int(self.height * 0.9)

        # Resize while preserving aspect ratio
        width_pil, height_pil = pil_img.size
        ratio = min(frame_width / width_pil, frame_height / height_pil)
        new_size = (int(width_pil * ratio), int(height_pil * ratio))
        pil_img = pil_img.resize(new_size, Image.LANCZOS)

        # Convert and display
        image_tk = ImageTk.PhotoImage(pil_img)
        self.image_label.configure(image=image_tk)
        self.image_label.image = image_tk  # Keep a reference

    def _display_frame(self, slice_idx):
        """8-bit copy of one raw frame with the display adjustments applied
        (auto contrast, brightness, contrast). The raw stack is untouched."""
        frame = core_display.to_display_uint8(self.img_original[slice_idx], self.img_display_range)
        if self.auto_contrast_var.get():
            frame = core_display.auto_contrast(frame)
        return core_display.apply_brightness_contrast(
            frame, self.brightness_slider.get(), self.contrast_slider.get())

    def _update_image_display(self):
        """Update the displayed image according to the current state."""
        if self.img_original is None:
            return

        slice_idx = self.slice_slider.get()
        current_slice = self._display_frame(slice_idx)

        if self.threshold_enabled.get():
            mask = core_display.threshold_mask(current_slice, self.threshold_slider.get())
            pil_img = mask_to_pil(mask)
        else:
            pil_img = Image.fromarray(current_slice).convert('RGB')

        self._display_pil_image(pil_img)

        total_frames = self.img_original.shape[0]
        self.frame_info_label.config(text=f"Frame: {slice_idx + 1} / {total_frames}")
        self.auto_contrast_button.configure(
            text=f"Auto Contrast: {'On' if self.auto_contrast_var.get() else 'Off'}")

    def _reset_adjustments(self):
        """Reset every display adjustment (brightness, contrast, auto contrast)."""
        self.brightness_slider.set(0)
        self.contrast_slider.set(0)
        self.auto_contrast_var.set(False)
        self._update_image_display()

    # ==================== CALLBACKS ====================

    def _on_slice_changed(self, val):
        """Callback for when the layer slider changes."""
        self._update_image_display()

    def _on_threshold_changed(self, val):
        """Callback for when the threshold slider changes."""
        if self.threshold_enabled.get():
            self._update_image_display()

    def _on_adjustment_changed(self, val):
        """Callback for when the brightness/contrast adjustments change."""
        self._update_image_display()

    # ==================== MENU COMMANDS - FILE ====================

    def open_detection_input(self):
        """File → Open Pipeline Stage → 2-4: open a variability map, a
        candidate mask or cells. The stage is guessed from the file and
        confirmed by the person, then opened like open_pipeline_stage."""
        filename = filedialog.askopenfilename(
            title="Open Stage 2-4 - Map, Mask or Cells",
            filetypes=core_stages.detection_open_filetypes())
        if not filename:
            return None
        try:
            guess = core_stages.guess_detection_item(filename)
        except (ValidationError, ValueError, OSError) as e:
            messagebox.showerror("Can't Load File", f"{os.path.basename(filename)}:\n\n{e}")
            return None

        def label(key):
            it = core_stages.item(key)
            return f"{core_stages.stage(it.stage).number} · {it.title}"

        order = [guess.key] + [k for k in core_stages.DETECTION_ITEMS if k != guess.key]
        labels = [label(k) + (" (detected)" if k == guess.key else "") for k in order]
        prompt = (f"{os.path.basename(filename)} looks like: {label(guess.key)}.\n"
                  f"{guess.reason}\n\nOpen it as:")
        choice = ask_choice(self.root, "Open Map, Mask or Cells", prompt, labels)
        if choice is None:
            return None
        return self.open_pipeline_stage(order[labels.index(choice)], filename=filename)

    def open_pipeline_stage(self, item_key, filename=None):
        """Start at stage 2 (map), 3 (mask) or 4 (cells) from a saved file,
        in a cell detection tab. Asks for the file unless `filename` is
        given. The open recording, if any, is attached when its frames are
        the same size."""
        if filename is None:
            it = core_stages.item(item_key)
            stage = core_stages.stage(it.stage)
            filename = filedialog.askopenfilename(
                title=f"Open Stage {stage.number} - {it.title}",
                filetypes=core_stages.open_filetypes(item_key))
            if not filename:
                return None

        stack = self.img_original
        try:
            try:
                loaded = core_stages.load_item(item_key, filename, core_stages.Context(stack=stack))
            except ValidationError as e:
                if stack is None or "same size" not in str(e):
                    raise
                if not messagebox.askyesno(
                        "Different Image Size",
                        f"{e}\n\nOpen it without the recording? "
                        "(Signals need a recording of the same size.)"):
                    return
                stack = None
                loaded = core_stages.load_item(item_key, filename, core_stages.Context())
        except (ValidationError, ValueError, OSError) as e:
            messagebox.showerror("Can't Load File", f"{os.path.basename(filename)}:\n\n{e}")
            return
        show_warnings(self.root, loaded.warnings)
        win = self._active_detection_window()
        if win is not None and win.frame_shape is not None:
            data = next(iter(loaded.data.values())) if item_key == "maps" else loaded.data
            if tuple(np.asarray(data).shape) != tuple(win.frame_shape):
                messagebox.showerror(
                    "Different Image Size",
                    f"{os.path.basename(filename)} is {np.asarray(data).shape}, but the open Cell Detection "
                    f"tab is for images of {tuple(win.frame_shape)}: close that tab to open this file.")
                win.show()
                return None

        source = f"from {os.path.basename(filename)}"
        imported = {"origin": "imported", "source": {"path": os.path.abspath(filename)}}
        if item_key == "maps":
            name = ask_choice(self.root, "Choose Map", "The file has several maps. Which one?",
                              list(loaded.data))
            if name is None:
                return None
            self.project.set_stage("features", {"maps": {name: loaded.data[name]}}, params={"map": name}, **imported)
            kwargs = {"var_im": loaded.data[name], "map_name": name}
        elif item_key == "mask":
            self.project.set_stage("mask", {"mask": loaded.data}, **imported)
            kwargs = {"mask": loaded.data}
        else:
            self.project.set_stage("cells", {"cells": loaded.data}, **imported)
            kwargs = {"labels": loaded.data}
        win = self._active_detection_window()
        if win is None:
            return self._open_detection_window(stack=stack, source=source, **kwargs)
        # Stages 2-4 already have a tab: open it, with the loaded data.
        win.show()
        if stack is not None:
            win.use_recording(stack)
        path = os.path.abspath(filename)
        if item_key == "maps":
            win.use_map(kwargs["var_im"], kwargs["map_name"], path, report=False)
        elif item_key == "mask":
            win.use_mask(loaded.data, path, report=False)
        else:
            win.use_cells(loaded.data, path, report=False)
        self._refresh_status_window()
        return win

    def _open_detection_window(self, **kwargs):
        """Open a cell detection tab that reports to the project."""
        win = open_detection_window(self.root, project=self.project,
                                    on_recording_attached=self._on_recording_attached,
                                    notebook=self.notebook, **kwargs)
        win.on_open_cell_view = self.open_cell_signals_view
        self.detection_windows.append(win)
        self._refresh_status_window()
        return win

    def _on_recording_attached(self, stack, path, metadata):
        """A detection tab attached a recording: it becomes the project's
        recording and is shown in the Image Processing tab."""
        self._use_recording(stack, path, metadata)

    def open_ometiff_file(self):
        """Open a recording (OME-TIFF, TIFF or NumPy stack)."""
        filename = ask_recording_path(self.root)
        if not filename:
            return
        try:
            img, metadata = load_recording(filename)
        except (ValidationError, ValueError, OSError) as e:
            messagebox.showerror("Can't Load Recording", f"{os.path.basename(filename)}:\n\n{e}")
            return
        except Exception as e:
            messagebox.showerror("Error", f"Could not load the image:\n{str(e)}")
            return
        self._use_recording(img, filename, metadata)

    def _use_recording(self, img, filename, metadata=None, record=True):
        """Make `img` the current recording: record it as the project's
        stage 0 (unless record=False, e.g. when it comes from the project
        itself) and show it in the Image Processing tab."""
        if record:
            try:
                self.project.set_recording(img, filename, metadata)
            except OSError as e:
                messagebox.showwarning("Recording", f"The recording couldn't be added to the project:\n{e}")
        self._show_recording(img)

    def _show_recording(self, img):
        """Show a recording in the Image Processing tab and enable its menus."""
        self.img_original = img
        self.img_array = img  # same array: the raw data is never modified
        self.img_display_range = core_display.display_range(img)

        # Update the layer slider
        num_slices = self.img_array.shape[0]
        self.slice_slider.configure(to=num_slices - 1)
        self.slice_slider.set(0)

        # Reset adjustments
        self._reset_adjustments()

        # Update information
        shape = self.img_array.shape
        info_text = f"Dimensions: {shape[2]}x{shape[1]}\nFrames: {shape[0]}\nType: {self.img_array.dtype}"
        self.info_text.config(text=info_text)
        
        # Enable image menu items now that an image is loaded
        self.menu_imagen.entryconfig("Auto Contrast", state=NORMAL)
        self.menu_imagen.entryconfig("Histogram", state=NORMAL)
        self.menu_imagen.entryconfig("Binarize", state=NORMAL)
        self.menu_imagen.entryconfig("Restore Original", state=NORMAL)
        self.variability_button.config(state=NORMAL)

        # Switch to the image tab
        self.notebook.select(self.image_tab)

        self._update_image_display()

    # ==================== PROJECT ====================
    # The project holds every pipeline stage for one recording (see
    # neclab_core/project.py). Detection tabs report what they compute
    # to it; these commands save/open it and show the status of each stage.

    def _on_project_changed(self):
        self._update_title()
        self._refresh_status_window()

    def _update_title(self):
        mark = " *" if self._project_has_unsaved_changes() else ""
        self.root.title(f"NecLab - {self.project.name}{mark}")

    def _project_has_unsaved_changes(self):
        return self.project.modified and not self.project.is_empty()

    def _confirm_discard_project(self, action):
        """Ask to save unsaved changes before `action`. True = go ahead."""
        if not self._project_has_unsaved_changes():
            return True
        answer = messagebox.askyesnocancel(
            "Unsaved Changes",
            f"Save the changes to project '{self.project.name}' before {action}?")
        if answer is None:
            return False
        if answer:
            return self.save_project()
        return True

    def _close_detection_windows(self):
        """Close every cell detection tab (with the tabs each one opened)."""
        for win in self.detection_windows:
            try:
                if win.exists():
                    win.close()
            except tk.TclError:
                pass
        self.detection_windows = []

    def _clear_recording(self):
        """Back to "no image loaded"."""
        self.img_original = None
        self.img_array = None
        self._load_default_image()
        self.slice_slider.configure(to=0)
        self.frame_info_label.config(text="Frame: 0 / 0")
        self.info_text.config(text="No image loaded")
        for label in ("Auto Contrast", "Histogram", "Binarize", "Restore Original"):
            self.menu_imagen.entryconfig(label, state=DISABLED)
        self.variability_button.config(state=DISABLED)

    def _set_project(self, project):
        self._close_detection_windows()
        self.project.remove_listener(self._on_project_changed)
        self.project = project
        self.project.add_listener(self._on_project_changed)
        if self.cell_signals_view is not None and self.cell_signals_view.exists():
            self.cell_signals_view.set_project(project)
        self._on_project_changed()

    def new_project(self):
        if not self._confirm_discard_project("starting a new project"):
            return
        self._set_project(Project())
        self._clear_recording()

    def save_project(self):
        """Save to the project's folder (asks for one the first time). True if saved."""
        if self.project.path is None:
            return self.save_project_as()
        return self._save_project_to(self.project.path)

    def save_project_as(self):
        if self.project.is_empty():
            messagebox.showinfo("Save Project", "There is nothing to save yet: open a recording "
                                "or a pipeline stage first.")
            return False
        path = filedialog.asksaveasfilename(
            title="Save Project As",
            initialfile=f"{self.project.name}{core_project.PROJECT_EXTENSION}",
            defaultextension=core_project.PROJECT_EXTENSION,
            filetypes=[("NecLab project", f"*{core_project.PROJECT_EXTENSION}")])
        if not path:
            return False
        if not path.endswith(core_project.PROJECT_EXTENSION):
            path += core_project.PROJECT_EXTENSION
        return self._save_project_to(path)

    def _save_project_to(self, path):
        try:
            self.project.save(path)
        except (ValidationError, ValueError, OSError) as e:
            messagebox.showerror("Can't Save Project", str(e))
            return False
        self._update_title()
        return True

    def open_project(self):
        if not self._confirm_discard_project("opening another project"):
            return
        folder = filedialog.askdirectory(title="Open Project (a .neclab folder)", mustexist=True)
        if not folder:
            return
        try:
            project, warnings = Project.load(folder)
        except (ValidationError, ValueError, OSError) as e:
            messagebox.showerror("Can't Open Project", str(e))
            return
        self._set_project(project)
        if project.status("raw") == core_project.MISSING:
            warnings = [w for w in warnings if "not found" not in w]
            warnings += self._locate_missing_recording()
        show_warnings(self.root, warnings, title="Project Opened with Warnings")
        self._restore_views_from_project()

    def _locate_missing_recording(self):
        """The project's recording wasn't found: offer to point to it."""
        rec = self.project.get("raw")
        if not messagebox.askyesno(
                "Recording Not Found",
                f"{rec.problem}.\n\nThe other stages were loaded. Locate the recording now? "
                "(It is needed to extract signals.)"):
            return []
        path = filedialog.askopenfilename(title="Locate Recording",
                                          filetypes=core_stages.open_filetypes("stack"))
        if not path:
            return []
        try:
            return self.project.relocate_recording(path)
        except (ValidationError, ValueError, OSError) as e:
            return [f"The recording couldn't be loaded: {e}"]

    def _restore_views_from_project(self):
        """Show the project's state: the recording in the Image Processing
        tab, and stages 2-4 (with the cell selection and the settings used)
        in a cell detection tab."""
        p = self.project
        self._close_detection_windows()
        was_modified = p.modified
        stack = p.stack()
        if stack is not None:
            self._use_recording(stack, None, record=False)
        else:
            self._clear_recording()

        maps, mask, labels = p.data("features"), p.data("mask"), p.data("cells")
        if maps is None and mask is None and labels is None:
            return None
        name = None
        if maps:
            params = p.get("features").params
            name = params.get("method") or params.get("map")
            if name not in maps:
                name = next(iter(maps))
        try:
            core_validation.check_compatibility(stack=stack, maps=maps, mask=mask, labels=labels)
        except ValidationError as e:
            messagebox.showwarning("Recording Not Attached",
                                   f"{e}\n\nThe cell detection tab opens without the recording.")
            stack = None

        restore = {"selected": p.ui.get("selected_cells") or []}
        kwargs = {}
        if mask is not None:
            mask_rec = p.get("mask")
            if mask_rec.origin == "computed" and "threshold" in mask_rec.params:
                restore["detection_mask"] = mask
                restore["threshold"] = mask_rec.params["threshold"]
            else:
                kwargs["mask"] = mask
        cells_rec = p.get("cells")
        if cells_rec is not None:
            for key in ("min_size", "max_size"):
                if key in cells_rec.params:
                    restore[key] = cells_rec.params[key]
        win = self._open_detection_window(
            stack=stack, var_im=maps[name] if maps else None, map_name=name, labels=labels,
            source=f"from project {p.name}", restore=restore, **kwargs)
        p.modified = was_modified   # restoring the view isn't a change
        self._update_title()
        return win

    # ---- Pipeline sidebar
    # A permanent panel on the left of the main window: the 7 stages with
    # their live status, the selected stage's details, and its actions (open
    # its view / run it, save or load just that stage, clear it).

    _STATUS_COLORS = {
        core_project.DONE: "#15803d", core_project.LOADED: "#1d4ed8",
        core_project.OUT_OF_DATE: "#b45309", core_project.MISSING: "#b91c1c",
        core_project.NOT_RUN: "#94a3b8",
    }
    _READY_TAG = "ready"   # stage 6 not run yet, but stage 5's signals are there to correlate: green

    # Names short enough for the sidebar list (the full title is in the details).
    _STAGE_SHORT_NAMES = {
        "raw": "Recording", "preprocess": "Preprocessing", "features": "Variability map",
        "mask": "Candidate mask", "cells": "Cells", "signals": "Signals & events",
        "correlation": "Correlation",
    }

    # Settings kept in the project but not printed in the sidebar details
    # (e.g. the list of every cell's ID, which can run to hundreds of numbers).
    _SIDEBAR_HIDDEN_PARAMS = {"signals": ("cells", "measure", "peak_params")}

    # What each stage needs before it can be run (shown for stages not run yet).
    _STAGE_NEEDS = {
        "raw": "Open a recording (File → Open Recording), or open a saved project.",
        "preprocess": "No preprocessing filters are available yet; analysis uses the raw recording.",
        "features": "Needs the recording (stage 0): compute a variability map from it, or open a saved map.",
        "mask": "Made from a variability map (stage 2) in the cell detection tab, or open a saved mask.",
        "cells": "Detected in the cell detection tab from a map or a mask, or open saved cells / ImageJ ROIs.",
        "signals": "Needs cells (stage 4) and the recording (stage 0): extracted, normalized and searched "
                   "for events automatically for the cells you select (Select All, click or drag), with the "
                   "settings last applied in the Cell Signals tab; or open a "
                   "signals file. Cell Signals shows each cell on its own with its peaks.",
        "correlation":"Computed automatically when 2 or more cells are selected, from the (normalized) "
                       "signals, with the last correlation method chosen; or open a correlation matrix.",
    }

    def _build_sidebar(self, parent):
        """Create the pipeline sidebar inside `parent`."""
        self.status_window = parent
        header = tk.Frame(parent, bg=_C['panel'])
        header.pack(fill='x', padx=10, pady=(10, 0))
        tk.Label(header, text="PIPELINE", font=('Arial', 9, 'bold'), bg=_C['panel'],
                 fg=_C['sub']).pack(side='left')
        tk.Button(header, text="Hide", relief='flat', bg=_C['panel'], fg=_C['sub'], bd=0,
                  command=lambda: self._set_sidebar_visible(False)).pack(side='right')
        self._status_heading = tk.Label(parent, anchor='w', justify='left', font=('Arial', 10, 'bold'),
                                        bg=_C['panel'], fg=_C['text'], wraplength=250)
        self._status_heading.pack(fill='x', padx=10, pady=(2, 6))

        tree = ttk.Treeview(parent, columns=("stage", "status"), show="headings", height=8,
                            selectmode="browse")
        tree.heading("stage", text="Stage")
        tree.heading("status", text="Status")
        tree.column("stage", width=165, anchor='w')
        tree.column("status", width=85, anchor='w')
        for status, color in self._STATUS_COLORS.items():
            tree.tag_configure(status, foreground=color)
        tree.tag_configure(self._READY_TAG, foreground=self._STATUS_COLORS[core_project.DONE])
        tree.pack(fill='x', padx=10)
        tree.bind("<<TreeviewSelect>>", lambda e: self._show_status_detail())
        tree.bind("<Double-1>", lambda e: self._run_stage_action())
        self._status_tree = tree

        self._status_detail = tk.Label(parent, anchor='nw', justify='left', bg=_C['panel'], fg=_C['text'],
                                       wraplength=250, font=('Arial', 9))
        self._status_detail.pack(fill='x', padx=10, pady=8)

        self._stage_action_button = ctk.CTkButton(
            parent, text="", height=30, corner_radius=6, fg_color=_C['acc'], hover_color=_C['acc2'],
            text_color='white', font=ctk.CTkFont(size=11), command=self._run_stage_action)
        self._stage_action_button.pack(fill='x', padx=10, pady=(0, 6))

        grid = tk.Frame(parent, bg=_C['panel'])
        grid.pack(fill='x', padx=10, pady=(0, 10))
        grid.columnconfigure((0, 1), weight=1, uniform="sidebar_buttons")
        for i, (text, cmd) in enumerate((("Save Stage...", self._status_save_stage),
                                         ("Load Stage...", self._status_load_stage),
                                         ("Clear Stage", self._status_clear_stage),
                                         ("Save Project", self.save_project))):
            tk.Button(grid, text=text, command=cmd).grid(row=i // 2, column=i % 2, sticky='ew', padx=1, pady=1)

        self._refresh_status_window()
        tree.selection_set("raw")

    def _set_sidebar_visible(self, visible):
        """Show or hide the pipeline sidebar (File → Show Pipeline Sidebar)."""
        self.sidebar_visible_var.set(visible)
        shown = str(self.sidebar) in [str(p) for p in self.body.panes()]
        if visible and not shown:
            self.body.add(self.sidebar, before=self.notebook, minsize=230, width=275)
        elif not visible and shown:
            self.body.forget(self.sidebar)

    def _toggle_sidebar(self):
        self._set_sidebar_visible(self.sidebar_visible_var.get())

    def show_pipeline_status(self):
        """Show the pipeline sidebar (and return it)."""
        self._set_sidebar_visible(True)
        self._refresh_status_window()
        return self.sidebar

    def _refresh_status_window(self):
        tree = self._status_tree
        if tree is None or not tree.winfo_exists():
            return
        selected = tree.selection()
        tree.delete(*tree.get_children())
        for row in self.project.summary():
            tree.insert("", "end", iid=row["key"], tags=(self._status_tag(row["key"], row["status"]),),
                        values=(f"{row['number']} · {self._STAGE_SHORT_NAMES[row['key']]}", row["status"]))
        if selected and tree.exists(selected[0]):
            tree.selection_set(selected[0])
        mark = " *" if self._project_has_unsaved_changes() else ""
        where = self.project.path or "not saved yet"
        self._status_heading.config(text=f"{self.project.name}{mark}\n{where}")
        self._show_status_detail()

    def _status_tag(self, key, status):
        """The color tag of a stage's row: its status, except that stage 6
        is shown in green (still "not run") as soon as stage 5's signals
        are there, since it can then be run from them."""
        if (key == "correlation" and status == core_project.NOT_RUN
                and self.project.status("signals") in (core_project.DONE, core_project.LOADED)):
            return self._READY_TAG
        return status

    def _status_selected_key(self, warn=True):
        sel = self._status_tree.selection() if self._status_tree is not None else ()
        if not sel:
            if warn:
                messagebox.showinfo("Pipeline", "Select a stage first.", parent=self.status_window)
            return None
        return sel[0]

    def _show_status_detail(self):
        key = self._status_selected_key(warn=False)
        if key is None:
            self._status_detail.config(text="Select a stage to see its details.")
            self._stage_action_button.configure(text="", state='disabled')
            return
        rec = self.project.get(key)
        stage = core_stages.stage(key)
        status = self.project.status(key)
        parts = [f"{stage.number} · {stage.title} — {status}", stage.description]
        if rec is None:
            parts.append(self._STAGE_NEEDS[key])
        else:
            parts.append(f"Source: {rec.describe_source()}")
            if rec.updated_at:
                parts.append(f"Updated: {rec.updated_at.replace('T', ' ')}")
            if rec.problem:
                parts.append(f"Problem: {rec.problem}")
            shown = {k: v for k, v in rec.params.items() if k not in self._SIDEBAR_HIDDEN_PARAMS.get(key, ())}
            if shown:
                parts.append("Settings: " + ", ".join(f"{k}={v}" for k, v in shown.items()))
            if status == core_project.OUT_OF_DATE:
                parts.append("Something it was computed from has changed since: recompute it to update.")
        self._status_detail.config(text="\n".join(parts))
        label, action = self._stage_action(key)
        self._stage_action_button.configure(text=label, state='normal' if action else 'disabled')

    # ---- what each stage's action button does

    def _active_detection_window(self):
        """The most recently opened cell detection tab that is still open."""
        self.detection_windows = [w for w in self.detection_windows if w.exists()]
        return self.detection_windows[-1] if self.detection_windows else None

    def _stage_action(self, key):
        """(button label, callable or None) for a stage: open its view,
        run it, or load it, depending on what is available."""
        p = self.project
        win = self._active_detection_window()
        if key == "raw":
            if p.status("raw") == core_project.MISSING:
                return "Locate Recording...", self._locate_and_restore_recording
            if self.img_original is not None:
                return "Show Recording", lambda: self.notebook.select(self.image_tab)
            return "Open Recording...", self.open_ometiff_file
        if key == "preprocess":
            return "No preprocessing filters yet", None
        if key in ("features", "mask", "cells"):
            if win is not None:
                return "Show Cell Detection Tab", win.show
            if any(p.data(k) is not None for k in ("features", "mask", "cells")):
                return "Open Cell Detection Tab", self._restore_views_from_project
            if key == "features" and self.img_original is not None:
                return "Compute Variability Map...", self._ask_and_compute_map
            item_key, label = {"features": ("maps", "Open Variability Map..."),
                               "mask": ("mask", "Open Candidate Mask..."),
                               "cells": ("cells", "Open Cells...")}[key]
            return label, lambda: self.open_pipeline_stage(item_key)
        # stage 5: each cell on its own, in the Cell Signals tab
        if key == "signals":
            if p.data("signals") is not None:
                return "Open Cell Signals", self.open_cell_signals_view
            if win is not None and win.labels is not None and win.img_array is not None:
                return "Open Signals & Correlation", lambda: self._open_signal_analysis(win)
            return "Open Signals File...", self.open_signals_stage
        # stage 6
        if win is not None and win.labels is not None and win.img_array is not None:
            return "Open Signals & Correlation", lambda: self._open_signal_analysis(win)
        if p.data(key) is not None:
            return "View Correlation Matrix", self._view_project_correlation
        return "Open Correlation Matrix...", self.load_correlation_matrix_wrapper

    def _run_stage_action(self):
        key = self._status_selected_key()
        if key is None:
            return
        _label, action = self._stage_action(key)   # recomputed: windows may have opened/closed
        if action is not None:
            action()
        self._refresh_status_window()

    def _locate_and_restore_recording(self):
        warnings = self._locate_missing_recording()
        show_warnings(self.root, warnings)
        if self.project.status("raw") != core_project.MISSING:
            self._restore_views_from_project()

    def _ask_and_compute_map(self):
        names = get_variability_methods()
        choice = ask_choice(self.root, "Variability Map", "Which variability measure?", names)
        if choice is not None:
            self.show_variability_menu(names.index(choice))

    def _open_signal_analysis(self, win):
        """Stages 5-6 from the cell detection tab: signals of the selected
        cells, their normalization, events and correlation (in the Signals
        & Correlation tab)."""
        if not win.selected_clusters:
            if not messagebox.askyesno("No Cells Selected",
                                       f"No cells are selected. Use all {len(win.cell_pix)} cells?"):
                return
            win.select_all_clusters()
        win.use_selected_clusters()

    # ---- stage 5, one cell at a time (the Cell Signals tab)

    def open_cell_signals_view(self):
        """Show the Cell Signals tab: every cell of stage 5, each on its own
        with its raw and processed signal and its peaks."""
        view = self.cell_signals_view
        if view is not None and view.exists():
            view.refresh(force=True)
            view.show()
            return view
        self.cell_signals_view = CellSignalsView(self.notebook, self.root, self.project,
                                                 apply_settings=self._apply_signal_settings,
                                                 on_closed=self._on_cell_signals_closed)
        self._refresh_status_window()
        return self.cell_signals_view

    def _on_cell_signals_closed(self):
        self.cell_signals_view = None

    def _signals_owner(self):
        """The open cell detection tab whose selected cells are stage 5, if any."""
        self.detection_windows = [w for w in self.detection_windows if w.exists()]
        for win in reversed(self.detection_windows):
            if win.project is self.project and win.owns_signals_stage():
                return win
        return None

    def _apply_signal_settings(self, settings):
        """Recompute stage 5 with new normalization/peak settings (from the
        Cell Signals tab). When a cell detection tab owns stage 5 it does
        it, so its Signals & Correlation tab stays in step; otherwise (e.g.
        signals loaded from a file) the signals are analysed here."""
        win = self._signals_owner()
        if win is not None:
            win.apply_settings(settings)
            return
        rec = self.project.get("signals")
        raw = self.project.data("signals")
        if rec is None or raw is None:
            return
        view = self.cell_signals_view
        parent = view.tab.frame if view is not None and view.exists() else self.root
        result = self._analyze_signals(raw, settings, parent)
        self.project.set_stage("signals", {"signals": raw, **result.items},
                               params=core_analysis.stage_params(rec.params, result),
                               origin=rec.origin, source=rec.source)

    def _analyze_signals(self, raw, settings, parent):
        """Normalization and events of `raw` (see neclab_core.analysis): a
        signal that can't be normalized falls back to the raw signals, and
        a failing peak method is reported."""
        try:
            result = self._signals_analyzer.run(raw, settings)
        except ValueError as e:
            messagebox.showwarning("Can't Normalize", f"{e}\n\nUsing the raw signals instead.", parent=parent)
            result = self._signals_analyzer.run(
                raw, {**settings, "method": "none", "smooth": False, "subtract": False})
        if result.events_error:
            messagebox.showwarning("Can't Detect Peaks", result.events_error, parent=parent)
        return result

    def open_signals_stage(self):
        """File → Open Pipeline Stage → 5 · Signals: a signals table becomes
        stage 5 of the project (normalized and searched for peaks with the
        project's last stage 5 settings, by default none) and is shown one
        cell at a time in the Cell Signals tab."""
        filename = filedialog.askopenfilename(title="Open Stage 5 - Signals",
                                              filetypes=core_stages.open_filetypes("signals"))
        if not filename:
            return None
        context = core_stages.Context(stack=self.project.stack(), labels=self.project.data("cells"))
        try:
            try:
                loaded = core_stages.load_item("signals", filename, context)
            except ValidationError as e:
                if context.stack is None and context.labels is None:
                    raise
                if not messagebox.askyesno(
                        "Signals Don't Match",
                        f"{e}\n\nOpen them anyway, without checking them against the "
                        "recording and cells already loaded?"):
                    return None
                loaded = core_stages.load_item("signals", filename, core_stages.Context())
        except (ValidationError, ValueError, OSError) as e:
            messagebox.showerror("Can't Load File", f"{os.path.basename(filename)}:\n\n{e}")
            return None
        show_warnings(self.root, loaded.warnings)
        self._signals_analyzer.clear()
        rec = self.project.get("signals")
        settings = core_analysis.settings_from_params(rec.params if rec is not None else None)
        result = self._analyze_signals(loaded.data, settings, self.root)
        self.project.set_stage("signals", {"signals": loaded.data, **result.items},
                               params={"measure": "loaded from file", **result.params},
                               origin="imported", source={"path": os.path.abspath(filename)})
        return self.open_cell_signals_view()

    def _view_project_correlation(self):
        """Show the project's correlation matrix (stage 6) with its dendrogram."""
        corr = self.project.data("correlation")
        if corr is None:
            return None
        shown = self.corr_matrix_tab
        if (shown is not None and shown.exists() and getattr(shown, "matrix", None) is not None
                and shown.matrix.equals(corr)):
            shown.show()            # already open with this matrix: open it instead of another
            return shown
        from corr_dendo_functions import _plot_correlation_helper
        tab = self._new_correlation_matrix_tab(f"Correlation Matrix - {self.project.name}")
        frame = tk.Frame(tab.body, bg=_C['panel'])
        frame.pack(fill=tk.BOTH, expand=True)
        method = self.project.get("correlation").params.get("method") or "loaded"
        size = min(10, max(5, corr.shape[0] * 0.5))
        _plot_correlation_helper(corr, size, self.root, None, is_precomputed_corr=True,
                                 corr_method=str(method), target_frame=frame)
        tab.matrix = corr
        self._show_correlation_matrix_tab(tab)
        return tab

    def _new_correlation_matrix_tab(self, title):
        """A tab for a correlation matrix, hidden until it is filled (see
        _show_correlation_matrix_tab)."""
        return add_tab(self.notebook, title, parent=self.root, hidden=True, stages=6)

    def _show_correlation_matrix_tab(self, tab):
        """Show a filled correlation matrix tab in place of the previous
        one, so opening matrices doesn't pile up tabs."""
        if self.corr_matrix_tab is not None:
            self.corr_matrix_tab.close()
        self.corr_matrix_tab = tab
        tab.show()

    def _status_save_stage(self):
        key = self._status_selected_key()
        if key is None:
            return
        folder = filedialog.asksaveasfilename(
            parent=self.status_window, title="Save Stage (a new folder)",
            initialfile=core_project.stage_folder_name(key))
        if not folder:
            return
        try:
            self.project.save_stage(key, folder)
        except (ValidationError, ValueError, OSError) as e:
            messagebox.showerror("Can't Save Stage", str(e), parent=self.status_window)
            return
        messagebox.showinfo("Stage Saved", f"Saved to:\n{folder}", parent=self.status_window)

    def _status_load_stage(self):
        folder = filedialog.askdirectory(parent=self.status_window, mustexist=True,
                                         title="Load Stage (a saved stage folder or a .neclab project)")
        if not folder:
            return
        key = None
        try:
            if os.path.isfile(os.path.join(folder, core_project.MANIFEST)):
                keys = Project.stages_in_project_folder(folder)
                if not keys:
                    raise ValidationError("That project has no stages to load.")
                labels = [f"{core_stages.stage(k).number} · {core_stages.stage(k).title}" for k in keys]
                choice = ask_choice(self.status_window, "Load Stage", "Which stage of that project?", labels)
                if choice is None:
                    return
                key = keys[labels.index(choice)]
            key, warnings = self.project.load_stage(folder, key)
        except (ValidationError, ValueError, OSError) as e:
            messagebox.showerror("Can't Load Stage", str(e), parent=self.status_window)
            return
        show_warnings(self.status_window, warnings)
        if key in ("features", "mask", "cells"):
            self._restore_views_from_project()

    def _status_clear_stage(self):
        key = self._status_selected_key()
        if key is None or self.project.get(key) is None:
            return
        stage = core_stages.stage(key)
        if not messagebox.askyesno("Clear Stage", f"Remove stage {stage.number} ({stage.title}) "
                                   "from the project?", parent=self.status_window):
            return
        self.project.clear_stage(key)
        if key in ("raw", "preprocess", "features", "mask", "cells"):
            self._restore_views_from_project()

    # ==================== MENU COMMANDS - IMAGE ====================

    def restore_original(self):
        """Show the image exactly as loaded (turns off every display adjustment)."""
        if self.img_original is None:
            messagebox.showwarning("Warning", "No original image loaded")
            return
        self.threshold_enabled.set(False)
        self._reset_adjustments()

    def apply_auto_contrast(self):
        """Toggle auto contrast. It is display-only: each frame is rescaled
        as it is shown, and the analysis keeps using the raw data."""
        if self.img_original is None:
            messagebox.showwarning("Warning", "Load an OME-TIFF image first")
            return
        self.auto_contrast_var.set(not self.auto_contrast_var.get())
        self._update_image_display()

    def show_histogram(self):
        """Show the image's histogram."""
        if self.img_original is None:
            messagebox.showwarning("Warning", "Load an OME-TIFF image first")
            return

        var_im = np.var(self.img_original, axis=0)
        if self.histogram_tab is not None:
            self.histogram_tab.close()
        tab = self.histogram_tab = add_tab(self.notebook, "Histogram", parent=self.root)
        fig = Figure(figsize=(8, 6))
        ax = fig.add_subplot(111)
        ax.hist(var_im.flatten(), bins=50)
        ax.set_title('Variance Histogram')
        ax.set_xlabel('Variance')
        ax.set_ylabel('Frequency')
        canvas = FigureCanvasTkAgg(fig, master=tab.body)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def show_binarize(self):
        """Show the binarization tab."""
        if self.img_original is None:
            messagebox.showwarning("Warning", "Load an OME-TIFF image first")
            return

        var_im = np.var(self.img_original, axis=0)
        pil_img = self._apply_binarize(var_im, 150)

        if self.binarize_tab is not None:
            self.binarize_tab.close()
        self.binarize_tab = add_tab(self.notebook, "Binarization", parent=self.root)
        top = self.binarize_tab.body

        # Frame for the image
        img_frame = tk.Frame(top, relief=tk.RAISED, borderwidth=1)
        img_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        image_ = ImageTk.PhotoImage(pil_img)
        label = tk.Label(img_frame, image=image_)
        label.image = image_
        label.pack(fill=tk.BOTH, expand=True)

        # Frame for controls
        control_frame = tk.Frame(top)
        control_frame.pack(fill=tk.X, padx=10, pady=10)

        tk.Label(control_frame, text="Threshold:").pack(side=tk.LEFT, padx=5)

        inputtxt = tk.Text(control_frame, height=1, width=10)
        inputtxt.insert("1.0", "150")
        inputtxt.pack(side=tk.LEFT, padx=5)

        def update_binarization():
            try:
                threshold = int(inputtxt.get(1.0, "end-1c"))
                new_img = self._apply_binarize(var_im, threshold)
                new_image = ImageTk.PhotoImage(new_img)
                label.configure(image=new_image)
                label.image = new_image
            except ValueError:
                messagebox.showerror("Error", "Please enter a valid number")

        tk.Button(
            control_frame,
            text="Apply Binarization",
            command=update_binarization
        ).pack(side=tk.LEFT, padx=5)

    def _apply_binarize(self, var_im, threshold):
        """Binary (black/white) PIL image of the pixels above the threshold."""
        return mask_to_pil(core_display.threshold_mask(var_im, threshold))

    def show_variability_menu(self, method_index):
        """Show the full variability analysis (always on the raw data)."""
        if self.img_original is None or len(self.img_original) == 0:
            messagebox.showwarning("Warning", "Load an OME-TIFF image first")
            return
        win = self._active_detection_window()
        if win is not None:      # stages 2-4 already have a tab: open it, with the new map
            win.show()
            if win.use_recording(self.img_original):
                win.use_method(method_index)
            else:
                messagebox.showwarning(
                    "Different Image Size",
                    "The open Cell Detection tab is for images of another size than this recording: "
                    "close it to analyse this recording.", parent=win.window)
            self._refresh_status_window()
            return win
        win = show_variability_analysis(self.img_original, method_index, self.root, project=self.project,
                                        on_recording_attached=self._on_recording_attached,
                                        notebook=self.notebook)
        if win is not None:
            win.on_open_cell_view = self.open_cell_signals_view
            self.detection_windows.append(win)
            self._refresh_status_window()
        return win

    # ==================== HELP / AUTO-UPDATER ====================

    _REPO = _REPO
    _UPDATABLE_FILES = [
        "interface3.py",
        "peak_functions.py",
        "visualization_helpers.py",
        "corr_dendo_functions.py",
        "variability_functions.py",
        "image_loader.py",
        "image_processing.py",
        "multi_xls_helpers.py",
    ] + _ADDED_FILES + _CORE_FILES

    def _get_local_sha(self):
        version_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "version.json")
        try:
            with open(version_path, "r") as f:
                return json.load(f).get("sha", "")
        except Exception:
            return ""

    def _save_local_sha(self, sha):
        version_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "version.json")
        with open(version_path, "w") as f:
            json.dump({"sha": sha}, f)

    def _check_for_updates(self):
        """Check GitHub for a newer version in a background thread."""
        messagebox.showinfo("Checking for Updates", "Checking for updates, please wait…")
        threading.Thread(target=self._fetch_update_info, daemon=True).start()

    def _fetch_update_info(self):
        api_url = f"https://api.github.com/repos/{self._REPO}/commits/main"
        try:
            req = urllib.request.Request(
                api_url,
                headers={"Accept": "application/vnd.github+json",
                         "User-Agent": "NecLab-Updater/1.0"}
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
            remote_sha = data["sha"]
        except Exception as e:
            # Format now: Python deletes `e` when the except block ends,
            # before the lambda runs on the Tk thread.
            msg = f"Could not reach GitHub:\n{e}"
            self.root.after(0, lambda: messagebox.showerror("Update Check Failed", msg))
            return

        local_sha = self._get_local_sha()
        if remote_sha == local_sha:
            self.root.after(0, lambda: messagebox.showinfo(
                "Up to Date", "NecLab is already up to date."
            ))
            return

        # Ask user before downloading
        self.root.after(0, lambda: self._offer_update(remote_sha))

    def _offer_update(self, remote_sha):
        if not messagebox.askyesno(
            "Update Available",
            "A new version of NecLab is available on GitHub.\n\n"
            "Download and restart now?"
        ):
            return
        threading.Thread(target=self._download_and_restart,
                         args=(remote_sha,), daemon=True).start()

    def _download_and_restart(self, remote_sha):
        app_dir = os.path.dirname(os.path.abspath(__file__))
        errors = _download_repo_files(self._UPDATABLE_FILES, app_dir)

        if errors:
            msg = "Some files could not be downloaded:\n" + "\n".join(errors)
            self.root.after(0, lambda: messagebox.showwarning("Partial Update", msg))
            return

        try:
            self._save_local_sha(remote_sha)
        except Exception:
            pass

        self.root.after(0, self._restart_app)

    def _restart_app(self):
        if messagebox.askyesno("Restart", "Update complete. Restart NecLab now?"):
            subprocess.Popen([sys.executable] + sys.argv)
            self.root.quit()
            self.root.destroy()
            sys.exit(0)

    def _show_about(self):
        messagebox.showinfo(
            "About NecLab",
            "NecLab — Microscopy Image Analysis and Data Visualization\n\n"
            f"Repository: github.com/{self._REPO}\n"
            "Contact: sergio.cruz@ciencias.unam.mx"
        )


def main():
    """Main function."""
    root = tk.Tk()
    app = NecLabApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
