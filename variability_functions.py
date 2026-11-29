"""
Cell detection view ("Cell Detection - <name>"), a tab of the main window,
with its "Signals & Correlation" and "3D View" tabs.

This module is user interface only: every computation is delegated to
neclab_core (variability maps, detection, signal extraction, correlation,
file formats, validation). Cells are kept as a label image whose values
are the cells' permanent IDs, so the IDs shown here are the same ones
written to every exported file.

The view covers pipeline stages 2-4 (variability map, candidate mask,
cells) and can start from any of them: from the recording (the map is
computed), from a saved map, from a saved mask or from saved cells. What
needs data that isn't loaded is switched off with a message saying what
to load; e.g. signals need the recording (Data -> Attach Recording).
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
import colorsys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector
import tkinter as tk
from tkinter import ttk, messagebox
from tkinter.filedialog import asksaveasfilename, askopenfilename

from neclab_core import analysis as core_analysis
from neclab_core import correlation, events, segmentation, signals, stages, variability
from neclab_core.validation import ValidationError
from neclab_core.project import DONE, LOADED
from ui_tabs import add_tab

# Detection mode -> (label, split method passed to neclab_core.segmentation).
_DETECTION_MODES = {
    "basic": ("Basic", "none"),
    "advanced": ("Advanced (3D peaks)", "peaks"),
    "kmeans": ("KMeans split", "kmeans"),
}

_DEFAULT_THRESHOLDS = dict(variability.VARIABILITY_METHODS)

# The Signals & Correlation tab (stage 6): its colors (as the Cell Signals tab's)
# and the plots it can show, one at a time.
_PANEL = '#ffffff'
_CARD = '#f8fafc'
_ACC = '#2563eb'
_TEXT = '#1e293b'
_SUB = '#64748b'
_BORDER = '#e2e8f0'
_CORR_PLOTS = ("Time series", "Correlation matrix", "Distribution of correlations", "Dendrogram")
_STACK_FILL = 0.8   # stacked time series: the share of its row the largest signal fills


def _nice_round(x):
    """A round value (1, 2 or 5 x 10^k) close to x, for a scale bar."""
    if not np.isfinite(x) or x <= 0:
        return 1.0
    e = 10 ** np.floor(np.log10(x))
    m = x / e
    return float((1 if m < 1.5 else 2 if m < 3.5 else 5 if m < 7.5 else 10) * e)


def default_threshold_for(name, processed_image):
    """Starting threshold for a map: the method's default when the map is
    one of the 7 variability methods, else the map's 95th percentile."""
    if name in _DEFAULT_THRESHOLDS:
        return _DEFAULT_THRESHOLDS[name]
    if processed_image is None:
        return 100
    finite = np.asarray(processed_image, dtype=float)
    finite = finite[np.isfinite(finite)]
    return max(1, int(round(float(np.percentile(finite, 95))))) if finite.size else 100


def ask_choice(parent, title, prompt, options):
    """Small modal list dialog; returns the chosen option or None."""
    if len(options) == 1:
        return options[0]
    dialog = tk.Toplevel(parent)
    dialog.title(title)
    dialog.transient(parent)
    dialog.grab_set()
    tk.Label(dialog, text=prompt, anchor='w').pack(fill='x', padx=10, pady=(10, 4))
    box = tk.Listbox(dialog, height=min(10, len(options)), width=40, exportselection=False)
    for opt in options:
        box.insert(tk.END, opt)
    box.selection_set(0)
    box.pack(fill='both', expand=True, padx=10)
    result = {'value': None}

    def ok(_event=None):
        sel = box.curselection()
        if sel:
            result['value'] = options[sel[0]]
        dialog.destroy()

    box.bind('<Double-Button-1>', ok)
    buttons = tk.Frame(dialog)
    buttons.pack(pady=8)
    tk.Button(buttons, text="OK", width=10, command=ok).pack(side=tk.LEFT, padx=4)
    tk.Button(buttons, text="Cancel", width=10, command=dialog.destroy).pack(side=tk.LEFT, padx=4)
    parent.wait_window(dialog)
    return result['value']


def show_warnings(parent, warnings, title="Loaded with warnings"):
    if warnings:
        messagebox.showwarning(title, "\n\n".join(warnings), parent=parent)


class VariabilityAnalysisWindow:
    """
    Window for variability analysis, cell detection and cell selection.

    Args:
        img_array: the raw recording (frames, height, width), or None.
        method: variability method index, used when img_array is given and
            var_im isn't.
        main_window: parent Tk window.
        var_im, map_name: a variability map to start from (stage 2).
        mask: a candidate-pixel mask to start from (stage 3).
        labels: cells to start from (stage 4).
        source: short description of where the starting data came from.
        project: neclab_core.project.Project that this window reports what
            it computes or loads to (stages 0 and 2-7), or None.
        on_recording_attached: callback(stack, path, metadata) when a
            recording is attached here, so the main window can show it.
        restore: saved view state to restore (from a project):
            {"detection_mask", "threshold", "min_size", "max_size", "selected"}.
        notebook: the main window's ttk.Notebook: the view, its signals &
            correlation analysis and its 3D views are tabs of it. Without
            one they are separate windows.
    """
    def __init__(self, img_array, method, main_window, var_im=None, map_name=None,
                 mask=None, labels=None, source="", project=None, on_recording_attached=None,
                 restore=None, notebook=None):
        self.img_array = img_array
        self.method = method
        self.main_window = main_window
        self.notebook = notebook
        self.tab = None             # ui_tabs.Tab of this view (self.window is its frame)
        self.corr_tab = None        # the signals & correlation analysis tab, when open
        self.extra_tabs = []        # 3D views opened from here
        self.project = project
        self.on_recording_attached = on_recording_attached
        self.on_open_cell_view = None   # opens the Cell Signals tab (set by the main window)
        restore = restore or {}

        computed_map = var_im is None and img_array is not None and method is not None
        if computed_map:
            var_im, _th, map_name = variability.calculate_variability(img_array, method)
        self._set_map_data(var_im, map_name)
        if computed_map:
            self._report("features", {"maps": {self.method_name: self.var_im}},
                         params={"method": self.method_name})

        self.loaded_mask = None if mask is None else np.asarray(mask, dtype=bool)
        self.mask = restore.get("detection_mask")  # mask from the last threshold-based detection
        self.labels = None          # label image: 0 = background, n = cell with ID n
        self.cell_pix = {}          # {cell_id: (N, 2) array of (row, col)}
        self.detection_info = ""    # how the current cells were obtained
        self.selected_clusters = []  # selected cell IDs, in selection order
        self.scatter_objects = []
        self.rect_selector = None
        self.selection_mode = 'add'
        self.cluster_colors = {}
        self.signals_df = None      # frames x selected cells ("cell_<id>" columns), stage 5 (raw)
        self._signal_cache = {}     # {cell_id: signal} for the current cells + recording
        self._auto_signals = False  # stages 5-6 follow the selection once the window is set up
        self.norm_df = None         # the same, normalized (stage 5; = signals_df when "none")
        self.norm_description = "raw"
        self.lowest_points_used = {}  # {column: frame indices of the lowest points used}
        self.events_df = None       # peaks of the normalized signals (stage 5 events), or None
        self.analysis_result = None      # neclab_core.analysis.AnalysisResult behind norm_df/events_df
        self.current_corr_matrix = None  # correlation of the normalized signals (stage 6), or None
        self._corr_included = set()      # stage 5 cells added to stage 6 (Signals & Correlation tab); none at first
        self._corr_basis = None          # the normalized signals current_corr_matrix was computed from
        self.current_method = None       # its method, for display ("Pearson")
        self.corr_window = None
        self.corr_fig = None             # the correlation tab's figure
        self._corr_plot_kind = _CORR_PLOTS[0]   # the plot it shows (kept when it is reopened)
        self._corr_stacked = True        # time series: one row per cell (kept when it is reopened)
        self._corr_show_labels = False   # time series: title, axis labels, legend / cell names
        self._analyzer = core_analysis.Analyzer()   # normalization + events, each cell's peaks cached
        self._load_analysis_settings()
        self.current_fig = None

        self.create_window()
        for key, var in (("threshold", self.threshold_var), ("min_size", self.min_size_var),
                         ("max_size", self.max_size_var)):
            if restore.get(key) is not None:
                var.set(restore[key])
        if labels is not None:
            n = len(segmentation.cell_ids(labels))
            detection_mask = self.mask
            self._set_cells(np.asarray(labels, dtype=np.int32), f"Loaded {n} cells {source}".strip(),
                            mask=detection_mask)
            selected = [int(c) for c in restore.get("selected") or [] if int(c) in self.cell_pix]
            if selected:
                self.selected_clusters = selected
                self._restore_corr_cells()
                self.update_cluster_colors()
                self.update_selection_list()
            self.info_label.config(text=self.detection_info)
        else:
            if self.loaded_mask is not None:
                self.info_label.config(text=f"Using loaded mask {source} (threshold not used)".strip())
            elif source:
                self.info_label.config(text=f"Loaded {source}")
            self.update_display()
        self._auto_signals = True
        self._update_pipeline(selection_changed=False)   # restored selection: only stages that don't match

    # ------------------------------------------------------------ helpers

    def _set_map_data(self, var_im, name):
        self.var_im = None if var_im is None else np.asarray(var_im)
        self.processed_image = None if var_im is None else variability.sharpen(self.var_im)
        self.method_name = name or ("Variability map" if var_im is not None else "Loaded data")
        self.default_th = default_threshold_for(self.method_name, self.processed_image)

    def _report(self, stage_key, items, params=None, origin="computed", path=None):
        """Record a stage's new data in the project (if there is one)."""
        if self.project is None:
            return
        source = {"path": os.path.abspath(path)} if path else {}
        self.project.set_stage(stage_key, items, params=params, origin=origin, source=source)

    def _report_selection(self):
        if self.project is not None:
            self.project.set_ui("selected_cells", self._selected_sorted())

    def _restore_corr_cells(self):
        """Stage 6's cells as the project was saved with them (those of
        its correlation that are still in stage 5)."""
        rec = self.project.get("correlation") if self.project is not None else None
        if rec is None:
            return
        cells = rec.params.get("cells")
        if cells is None:
            corr = self.project.data("correlation")
            cells = [] if corr is None else [signals.parse_cell_column(c) for c in corr.columns]
        try:
            cells = {int(c) for c in cells}
        except (TypeError, ValueError):
            return
        self._corr_included = cells & set(self.selected_clusters)

    @property
    def frame_shape(self):
        for image in (self.var_im, self.loaded_mask, self.labels):
            if image is not None:
                return tuple(np.asarray(image).shape)
        if self.img_array is not None:
            return tuple(np.asarray(self.img_array).shape[1:])
        return None

    def _context(self):
        return stages.Context(stack=self.img_array,
                              maps=None if self.var_im is None else {self.method_name: self.var_im},
                              mask=self.loaded_mask, labels=self.labels)

    @property
    def cell_id_list(self):
        return sorted(self.cell_pix)

    def _set_cells(self, labels, info, mask=None):
        """Replace the current cells (clears the selection and the results
        of a previous correlation analysis, which were for the old cells)."""
        self.labels = labels
        self.mask = mask
        self.cell_pix = segmentation.cell_pixels(labels)
        self._signal_cache = {}
        self._analyzer.clear()
        self.detection_info = info
        self.selected_clusters = []
        self._corr_included = set()
        self.cluster_colors = self._generate_cluster_colors(self.cell_id_list)
        self._reset_correlation_results()
        self.update_display()
        self.update_selection_list()

    def _reset_correlation_results(self):
        """Close the correlation window and forget its results: they belong
        to the previous cells (from PR #52)."""
        self._close_correlation_window()
        self.signals_df = None
        self.norm_df = None
        self.norm_description = "raw"
        self.lowest_points_used = {}
        self.events_df = None
        self.analysis_result = None
        self.current_corr_matrix = None
        self._corr_basis = None
        self.current_method = None

    def _close_correlation_window(self):
        corr_window = getattr(self, 'corr_window', None)
        if corr_window is not None:
            try:
                corr_window.destroy()      # also removes its tab
            except tk.TclError:
                pass
        self.corr_window = None
        self.corr_tab = None
        self.corr_fig = None

    def _generate_cluster_colors(self, ids):
        """Random color per cell ID, excluding red (reserved for selection)."""
        rng = np.random.RandomState(42)
        colors = {}
        for cid in ids:
            hue = rng.uniform(0.08, 0.88)   # avoid red: [0.0, 0.05] and [0.92, 1.0]
            sat = rng.uniform(0.5, 1.0)
            val = rng.uniform(0.6, 1.0)
            colors[cid] = colorsys.hsv_to_rgb(hue, sat, val)
        return colors

    def _centroid_plot_xy(self, cid):
        """Centroid of a cell in plot coordinates (x = column, y = flipped row)."""
        pts = self.cell_pix[cid]
        return np.mean(pts[:, 1]), self.frame_shape[0] - np.mean(pts[:, 0])

    def _require_cells(self):
        if not self.cell_pix:
            messagebox.showwarning("Warning", "First detect cells (Clustering menu) or load them "
                                   "(Data → Load Cells...)", parent=self.window)
            return False
        return True

    def _require_stack(self, action="This"):
        if self.img_array is None:
            messagebox.showwarning(
                "Recording Needed",
                f"{action} needs the recording.\n\n"
                "Use Data → Attach Recording... to load it (its frames must be the same size).",
                parent=self.window)
            return False
        return True

    def _require_map(self, action="This"):
        if self.var_im is None:
            messagebox.showwarning(
                "Variability Map Needed",
                f"{action} needs a variability map.\n\n"
                "Use Data → Load Variability Map..., or Data → Attach Recording... to compute one.",
                parent=self.window)
            return False
        return True

    def _selected_sorted(self):
        return sorted(self.selected_clusters)

    def _corr_cells(self):
        """Stage 6's cells: the stage 5 cells (the selection) added in the
        Signals & Correlation tab (none at first), in ID order. Changing
        them there only changes stage 6, never stage 5."""
        return [c for c in self._selected_sorted() if c in self._corr_included]

    def _corr_columns(self):
        return [signals.cell_column(c) for c in self._corr_cells()]

    def _corr_df(self, df):
        """`df` (stage 5 signals, normalized signals or events) for stage 6's cells only."""
        if df is None:
            return None
        if "cell_id" in df.columns:       # events
            return df[df["cell_id"].astype(int).isin(self._corr_cells())]
        columns = [c for c in self._corr_columns() if c in df.columns]
        return df[columns]

    def _ask_open(self, item_key, title):
        return askopenfilename(parent=self.window, title=title,
                               filetypes=stages.open_filetypes(item_key))

    def _ask_save(self, item_key, title, initialfile=None):
        it = stages.item(item_key)
        default_ext = os.path.splitext(it.default_name)[1]
        return asksaveasfilename(parent=self.window, title=title,
                                 initialfile=initialfile or it.default_name,
                                 defaultextension=default_ext,
                                 filetypes=stages.save_filetypes(item_key))

    def _load(self, item_key, title, context=None):
        """Ask for a file and load/validate it. Returns stages.Loaded or None."""
        filename = self._ask_open(item_key, title)
        if not filename:
            return None
        try:
            loaded = stages.load_item(item_key, filename, context or self._context())
        except (ValidationError, ValueError, OSError) as e:
            messagebox.showerror("Can't Load File", f"{os.path.basename(filename)}:\n\n{e}", parent=self.window)
            return None
        show_warnings(self.window, loaded.warnings)
        return loaded

    def _save(self, item_key, data, title, initialfile=None):
        filename = self._ask_save(item_key, title, initialfile)
        if not filename:
            return
        try:
            written = stages.save_item(item_key, data, filename)
        except (ValidationError, ValueError, OSError) as e:
            messagebox.showerror("Can't Save", str(e), parent=self.window)
            return
        messagebox.showinfo("Saved", "Saved to:\n" + "\n".join(map(str, written)), parent=self.window)

    # ------------------------------------------------------------- layout

    def create_window(self):
        """The view: a tab of the main window (or a window, without a
        notebook) with its menus in the tab's bar."""
        self.tab = add_tab(self.notebook, self._title_text(), parent=self.main_window,
                           on_close=self._on_window_close, geometry="1400x800", stages=(2, 4))
        self.window = self.tab.frame
        self._create_menu_bar()

        main_frame = tk.Frame(self.tab.body)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.create_controls(main_frame)

        content_frame = tk.Frame(main_frame)
        content_frame.pack(fill=tk.BOTH, expand=True)

        # The selection panel is packed first so it keeps its width when
        # the tab is narrower than the plots would like.
        self.selection_frame = tk.Frame(content_frame, width=200, relief=tk.RAISED, borderwidth=1)
        self.selection_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        self.selection_frame.pack_propagate(False)
        self.create_selection_panel()

        self.viz_frame = tk.Frame(content_frame)
        self.viz_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    def _title_text(self):
        suffix = "" if self.img_array is not None else " (no recording)"
        return f"Cell Detection - {self.method_name}{suffix}"

    def _update_title(self):
        self.tab.set_title(self._title_text())

    def show(self):
        """Bring this view to the front."""
        self.tab.show()

    def exists(self):
        return self.tab is not None and self.tab.exists()

    def _create_menu_bar(self):
        """The view's menus (Data, Clustering, Selection, Visualization,
        Export), in its tab's bar."""
        menu_data = self.tab.add_menu("Data", lambda m: None)
        menu_data.add_command(label="Attach Recording...", command=self.attach_recording)
        menu_data.add_separator()
        menu_data.add_command(label="Load Variability Map...", command=self.load_map)
        menu_data.add_command(label="Load Mask...", command=self.load_mask)
        menu_data.add_command(label="Load Cells...", command=self.load_cells)
        menu_data.add_separator()
        menu_data.add_command(label="Stop Using Loaded Mask", command=self.clear_loaded_mask)

        menu_clustering = self.tab.add_menu("Clustering", lambda m: None)
        menu_clustering.add_command(label="Process Cluster (Basic)", command=self.process_clusters_basic)
        menu_clustering.add_command(label="Process Cluster (Advanced)", command=self.process_clusters_advanced)
        menu_clustering.add_separator()
        menu_clustering.add_command(label="Decompose Large Clusters (KMeans)", command=self.decompose_clusters)

        menu_seleccion = self.tab.add_menu("Selection", lambda m: None)
        menu_seleccion.add_command(label="Select All", command=self.select_all_clusters)
        menu_seleccion.add_command(label="Clear Selection", command=self.clear_selection)

        menu_visual = self.tab.add_menu("Visualization", lambda m: None)
        menu_visual.add_command(label="3D View", command=self.show_3d_surface)

        menu_exportar = self.tab.add_menu("Export", lambda m: None)
        menu_exportar.add_command(label="Save Image", command=self.save_image)
        menu_exportar.add_separator()
        menu_exportar.add_command(label="Save Variability Map...", command=self.save_map)
        menu_exportar.add_command(label="Save Mask...", command=self.save_mask)
        menu_exportar.add_command(label="Save Cells (Label Image)...", command=self.save_cells)
        menu_exportar.add_command(label="Save Signals (CSV / XLSX / NPY)...", command=self.save_selected_signals)
        menu_exportar.add_separator()
        menu_exportar.add_command(label="Use Selected (Correlations)", command=self.use_selected_clusters)

    def create_controls(self, parent):
        control_frame = tk.Frame(parent)
        control_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(control_frame, text="Threshold:").pack(side=tk.LEFT, padx=(0, 5))
        self.threshold_var = tk.IntVar(value=self.default_th)
        ttk.Spinbox(control_frame, from_=1, to=10 ** 9, textvariable=self.threshold_var,
                    width=10).pack(side=tk.LEFT, padx=(0, 15))

        tk.Label(control_frame, text="Min Size:").pack(side=tk.LEFT, padx=(0, 5))
        self.min_size_var = tk.IntVar(value=20)
        ttk.Spinbox(control_frame, from_=1, to=500, textvariable=self.min_size_var, width=8).pack(side=tk.LEFT, padx=(0, 15))

        tk.Label(control_frame, text="Max Size:").pack(side=tk.LEFT, padx=(0, 5))
        self.max_size_var = tk.IntVar(value=200)
        ttk.Spinbox(control_frame, from_=1, to=1000, textvariable=self.max_size_var, width=8).pack(side=tk.LEFT, padx=(0, 15))

        self.info_label = tk.Label(control_frame, text="Use the menu to process clusters")
        self.info_label.pack(side=tk.LEFT, padx=10)

    def create_selection_panel(self):
        tk.Label(self.selection_frame, text="Selected Cells",
                 font=("Arial", 12, "bold")).pack(pady=10)

        self.selected_listbox = tk.Listbox(self.selection_frame, height=15)
        self.selected_listbox.pack(fill=tk.BOTH, expand=True, padx=10)

        button_frame = tk.Frame(self.selection_frame)
        button_frame.pack(fill=tk.X, padx=10, pady=5)
        tk.Button(button_frame, text="Remove",
                  command=self.remove_selected_from_list).pack(fill=tk.X, pady=2)

        ttk.Separator(self.selection_frame, orient='horizontal').pack(fill='x', padx=10, pady=5)

        tk.Label(self.selection_frame, text="Region Selection",
                 font=("Arial", 10, "bold")).pack(pady=(5, 2))
        tk.Label(self.selection_frame, text="Right-click + drag\non the cluster plot",
                 font=("Arial", 8), fg='gray', justify=tk.CENTER).pack(pady=(0, 5))

        mode_frame = tk.Frame(self.selection_frame)
        mode_frame.pack(fill=tk.X, padx=10)
        self.selection_mode_var = tk.StringVar(value='add')
        tk.Radiobutton(mode_frame, text="Add", variable=self.selection_mode_var,
                       value='add', command=self._update_selection_mode).pack(side=tk.LEFT, expand=True)
        tk.Radiobutton(mode_frame, text="Remove", variable=self.selection_mode_var,
                       value='remove', command=self._update_selection_mode).pack(side=tk.LEFT, expand=True)

        self.selection_info = tk.Label(self.selection_frame,
                                       text="Click on cells\nto select",
                                       justify=tk.CENTER)
        self.selection_info.pack(pady=10)

    @staticmethod
    def _placeholder(ax, text, title):
        ax.text(0.5, 0.5, text, ha='center', va='center', transform=ax.transAxes, color='gray')
        ax.set_title(title)
        ax.axis('off')

    def update_display(self):
        """Redraw the four panels."""
        for widget in self.viz_frame.winfo_children():
            widget.destroy()
        if self.current_fig is not None:
            plt.close(self.current_fig)

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))

        # 1. Variability map
        if self.var_im is not None:
            im1 = ax1.imshow(self.var_im, cmap='viridis')
            ax1.set_title(f'{self.method_name}')
            ax1.axis('off')
            plt.colorbar(im1, ax=ax1)
        else:
            self._placeholder(ax1, 'No variability map\n(Data → Load Variability Map\nor Attach Recording)',
                              'Variability Map')

        # 2. Sharpened map (the one thresholded)
        if self.processed_image is not None:
            im2 = ax2.imshow(self.processed_image, cmap='viridis')
            ax2.set_title('Processed Image (Sharpened)')
            ax2.axis('off')
            plt.colorbar(im2, ax=ax2)
        else:
            self._placeholder(ax2, 'No variability map', 'Processed Image (Sharpened)')

        # 3. Candidate-pixel mask
        if self.loaded_mask is not None:
            ax3.imshow(self.loaded_mask, cmap='gray')
            ax3.set_title('Loaded mask (threshold not used)')
            ax3.axis('off')
        elif self.mask is not None:
            ax3.imshow(self.mask, cmap='gray')
            ax3.set_title(f'Binarization (th={self.threshold_var.get()})')
            ax3.axis('off')
        elif self.labels is not None:
            ax3.imshow(self.labels > 0, cmap='gray')
            ax3.set_title('Loaded cells (mask)')
            ax3.axis('off')
        else:
            self._placeholder(ax3, 'Apply binarization', 'Binarization')

        # 4. Cells (clickable)
        self.scatter_objects = []
        self._cluster_annotations = []
        if self.labels is not None:
            height, width = self.frame_shape
            for cid in self.cell_id_list:
                pts = self.cell_pix[cid]
                selected = cid in self.selected_clusters
                scatter = ax4.scatter(pts[:, 1], height - pts[:, 0],
                                      marker='o', s=2,
                                      alpha=1.0 if selected else 0.7,
                                      color='red' if selected else self.cluster_colors.get(cid, 'blue'),
                                      picker=True, pickradius=5,
                                      zorder=3 if selected else 2)
                self.scatter_objects.append((scatter, cid))
            ax4.set_title(f'Cells ({len(self.cell_pix)} found) - Click to select')
            ax4.set_xlabel('X')
            ax4.set_ylabel('Y')
            ax4.set_xlim(0, width)
            ax4.set_ylim(0, height)
        else:
            ax4.text(0.5, 0.5, 'Process clusters', ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('Cells - Click to select')

        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=self.viz_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        if self.labels is not None:
            canvas.mpl_connect('pick_event', self.on_cluster_click)
            # Right-button drag selects every cell whose centroid is inside the rectangle
            self.rect_selector = RectangleSelector(
                ax4, self._on_region_selected,
                useblit=True,
                button=[3],
                minspanx=5, minspany=5,
                spancoords='pixels',
                interactive=False,
                props=dict(facecolor='yellow', edgecolor='black', alpha=0.3, linewidth=1.5)
            )

        self.current_fig = fig
        self.current_canvas = canvas
        if self.selected_clusters:
            self.update_cluster_colors()

    # ------------------------------------------------- data (enter a stage)

    def attach_recording(self):
        """Load the recording these maps/masks/cells belong to (needed for signals)."""
        ctx = self._context()
        ctx.stack = None
        loaded = self._load("stack", "Attach Recording", ctx)
        if loaded is None:
            return
        self.img_array = loaded.data
        self._signal_cache = {}
        self._analyzer.clear()
        if self.on_recording_attached is not None:
            self.on_recording_attached(loaded.data, loaded.path, loaded.metadata)
        elif self.project is not None:
            self.project.set_recording(loaded.data, loaded.path, loaded.metadata)
        msg = f"Recording attached: {loaded.data.shape[0]} frames"
        if self.var_im is None:
            names = variability.method_names()
            choice = ask_choice(self.window, "Variability Map",
                                "Compute a variability map from the recording?\n"
                                "(Cancel to keep working without one.)", names)
            if choice is not None:
                var_im, _th, name = variability.calculate_variability(self.img_array, names.index(choice))
                self._set_map_data(var_im, name)
                self._report("features", {"maps": {name: var_im}}, params={"method": name})
                self.threshold_var.set(self.default_th)
                msg += f", {name} computed"
        self._update_title()
        self.info_label.config(text=msg)
        self.update_display()
        self._update_pipeline()   # stages 5-6 of the cells already selected

    def load_map(self):
        """Start from a saved variability map (stage 2)."""
        ctx = self._context()
        ctx.maps = None
        loaded = self._load("maps", "Load Variability Map", ctx)
        if loaded is None:
            return
        name = ask_choice(self.window, "Choose Map", "The file has several maps. Which one?", list(loaded.data))
        if name is None:
            return
        self.use_map(loaded.data[name], name, loaded.path)

    def use_map(self, var_im, name, path, report=True):
        """Show the variability map `var_im` (stage 2) loaded from `path`.
        report=False when the caller already recorded it in the project."""
        self._set_map_data(var_im, name)
        if report:
            self._report("features", {"maps": {name: self.var_im}}, params={"map": name},
                         origin="imported", path=path)
        self.threshold_var.set(self.default_th)
        self._update_title()
        self.info_label.config(text=f"Loaded map '{name}' from {os.path.basename(path)}")
        self.update_display()

    def use_method(self, method_index):
        """Compute and show the variability map of the recording with
        another method (the Image Processing tab's Variability Analysis
        drop-down, when this tab is already open)."""
        if not self._require_stack("A variability map"):
            return
        var_im, _th, name = variability.calculate_variability(self.img_array, method_index)
        self.method = method_index
        self._set_map_data(var_im, name)
        self._report("features", {"maps": {name: self.var_im}}, params={"method": name})
        self.threshold_var.set(self.default_th)
        self._update_title()
        self.info_label.config(text=f"{name} computed - run a Clustering method to detect the cells again")
        self.update_display()

    def use_recording(self, stack):
        """Use the recording open in the main window, if this tab has none
        and its frames are the same size. True if this tab has a recording."""
        if self.img_array is not None:
            return True
        if stack is None or (self.frame_shape is not None
                             and tuple(np.asarray(stack).shape[1:]) != self.frame_shape):
            return False
        self.img_array = stack
        self._signal_cache = {}
        self._analyzer.clear()
        self._update_title()
        self._update_pipeline()
        return True

    def load_mask(self):
        """Start from a saved candidate-pixel mask (stage 3)."""
        ctx = self._context()
        ctx.mask = None
        loaded = self._load("mask", "Load Mask", ctx)
        if loaded is None:
            return
        self.use_mask(loaded.data, loaded.path)

    def use_mask(self, mask, path, report=True):
        """Detect cells from the candidate-pixel mask `mask` (stage 3) loaded from `path`."""
        self.loaded_mask = np.asarray(mask, dtype=bool)
        if report:
            self._report("mask", {"mask": self.loaded_mask}, origin="imported", path=path)
        self.info_label.config(
            text=f"Using mask {os.path.basename(path)} (threshold not used) - run a Clustering method")
        self.update_display()

    def clear_loaded_mask(self):
        if self.loaded_mask is None:
            return
        self.loaded_mask = None
        self.info_label.config(text="Loaded mask cleared: detection uses the threshold again")
        self.update_display()

    def load_cells(self):
        """Start from saved cells (stage 4): label image, ImageJ ROIs or legacy .txt."""
        ctx = self._context()
        ctx.labels = None
        filename = self._ask_open("cells", "Load Cells")
        if not filename:
            return
        try:
            if filename.lower().endswith(('.roi', '.zip', '.txt')) and ctx.frame_shape is None:
                raise ValidationError("ImageJ ROIs and coordinate files need the image size: "
                                      "attach the recording or load a map first.")
            loaded = stages.load_item("cells", filename, ctx)
        except (ValidationError, ValueError, OSError) as e:
            messagebox.showerror("Can't Load File", f"{os.path.basename(filename)}:\n\n{e}", parent=self.window)
            return
        show_warnings(self.window, loaded.warnings)
        self.use_cells(loaded.data, filename)

    def use_cells(self, labels, path, report=True):
        """Use the cells (label image, stage 4) loaded from `path`."""
        n = len(segmentation.cell_ids(labels))
        info = f"Loaded {n} cells from {os.path.basename(path)}"
        if report:
            self._report("cells", {"cells": labels}, origin="imported", path=path)
        self._set_cells(np.asarray(labels, dtype=np.int32), info, mask=None)
        self.info_label.config(text=info)

    # ---------------------------------------------------------- detection

    def _run_detection(self, mode):
        label, split = _DETECTION_MODES[mode]
        try:
            th = self.threshold_var.get()
            min_size = self.min_size_var.get()
            max_size = self.max_size_var.get()
        except tk.TclError:
            messagebox.showerror("Error", "Threshold, Min Size and Max Size must be numbers", parent=self.window)
            return

        if self.loaded_mask is None and self.processed_image is None:
            messagebox.showwarning(
                "Nothing to Detect From",
                "Load a variability map or a mask (Data menu), or attach the recording.",
                parent=self.window)
            return
        if split != "none" and not self._require_map(f"The {label} method"):
            return

        try:
            if self.loaded_mask is not None:
                labels = segmentation.detect_cells_from_mask(
                    self.loaded_mask, self.var_im, min_size, max_size, split=split)
                mask, where = None, "loaded mask"
            else:
                labels, mask = segmentation.detect_cells(
                    self.var_im, self.processed_image, th, min_size, max_size, split=split)
                where = f"th={th}"
        except Exception as e:
            messagebox.showerror("Error", f"Cell detection failed:\n{e}", parent=self.window)
            return
        n = len(segmentation.cell_ids(labels))
        info = f"{label}: {n} cells ({where}, size {min_size}–{max_size})"
        if mask is not None:  # thresholded here (a loaded mask is already recorded)
            self._report("mask", {"mask": mask}, params={"threshold": th, "map": self.method_name})
        self._report("cells", {"cells": labels},
                     params={"method": label, "split": split, "min_size": min_size, "max_size": max_size,
                             "from": "loaded mask" if mask is None else "threshold"})
        self._set_cells(labels, info, mask=mask)
        self.info_label.config(text=info)

    def process_clusters_basic(self):
        """Threshold, connected regions, keep regions within Min/Max Size."""
        self._run_detection("basic")

    def process_clusters_advanced(self):
        """Like basic, but regions above Max Size are split around variability peaks."""
        self._run_detection("advanced")

    def decompose_clusters(self):
        """Like basic, but regions above Max Size are split with KMeans."""
        self._run_detection("kmeans")

    # ---------------------------------------------------------- selection

    def select_all_clusters(self):
        if not self._require_cells():
            return
        self.selected_clusters = self.cell_id_list
        self.update_cluster_colors()
        self.update_selection_list()

    def _update_selection_mode(self):
        self.selection_mode = self.selection_mode_var.get()

    def _on_region_selected(self, eclick, erelease):
        if self.labels is None:
            return
        x_min, x_max = sorted((eclick.xdata, erelease.xdata))
        y_min, y_max = sorted((eclick.ydata, erelease.ydata))

        changed = False
        for cid in self.cell_id_list:
            cx, cy = self._centroid_plot_xy(cid)
            if x_min <= cx <= x_max and y_min <= cy <= y_max:
                if self.selection_mode == 'add' and cid not in self.selected_clusters:
                    self.selected_clusters.append(cid)
                    changed = True
                elif self.selection_mode == 'remove' and cid in self.selected_clusters:
                    self.selected_clusters.remove(cid)
                    changed = True
        if changed:
            self.update_cluster_colors()
            self.update_selection_list()

    def on_cluster_click(self, event):
        """Toggle the clicked cell (left button, real clicks only)."""
        if not hasattr(event, 'mouseevent') or event.mouseevent is None:
            return
        if getattr(event.mouseevent, 'button', 1) != 1:
            return
        for scatter, cid in self.scatter_objects:
            if event.artist == scatter:
                if cid in self.selected_clusters:
                    self.selected_clusters.remove(cid)
                else:
                    self.selected_clusters.append(cid)
                self.update_cluster_colors()
                self.update_selection_list()
                return

    def update_cluster_colors(self):
        """Red + ID label for selected cells, their own color for the rest."""
        for ann in getattr(self, '_cluster_annotations', []):
            try:
                ann.remove()
            except Exception:
                pass
        self._cluster_annotations = []

        for scatter, cid in self.scatter_objects:
            if cid in self.selected_clusters:
                scatter.set_color('red')
                scatter.set_alpha(1.0)
                scatter.set_zorder(3)
                cx, cy = self._centroid_plot_xy(cid)
                ann = scatter.axes.annotate(
                    str(cid), (cx, cy),
                    fontsize=7, fontweight='bold', color='white',
                    ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.2', fc='red', alpha=0.8),
                    zorder=5
                )
                self._cluster_annotations.append(ann)
            else:
                scatter.set_color(self.cluster_colors.get(cid, 'blue'))
                scatter.set_alpha(0.7)
                scatter.set_zorder(2)

        if hasattr(self, 'current_canvas'):
            self.current_canvas.draw()

    def update_selection_list(self):
        self._report_selection()
        self._update_pipeline()
        self.selected_listbox.delete(0, tk.END)
        for cid in self._selected_sorted():
            self.selected_listbox.insert(tk.END, f"Cell {cid} ({len(self.cell_pix[cid])} pts)")
        self.selection_info.config(text=f"{len(self.selected_clusters)} cells\nselected")

    def remove_selected_from_list(self):
        selection = self.selected_listbox.curselection()
        if not selection:
            return
        cid = self._selected_sorted()[selection[0]]
        if cid in self.selected_clusters:
            self.selected_clusters.remove(cid)
            self.update_cluster_colors()
            self.update_selection_list()

    def clear_selection(self):
        self.selected_clusters = []
        self.update_cluster_colors()
        self.update_selection_list()

    # ------------------------------------------------- export (leave a stage)

    def save_map(self):
        if not self._require_map("Saving a variability map"):
            return
        safe = self.method_name.replace(" ", "_")
        self._save("maps", {self.method_name: self.var_im}, "Save Variability Map",
                   initialfile=f"{safe}.npz")

    def save_mask(self):
        mask = self.loaded_mask if self.loaded_mask is not None else self.mask
        if mask is None:
            messagebox.showwarning("No Mask", "Run a Clustering method first: the mask is made "
                                   "from the threshold when cells are detected.", parent=self.window)
            return
        self._save("mask", mask, "Save Mask")

    def _extract_selected(self):
        """Signals of the selected cells (frames x "cell_<id>", in ID order).

        Each cell's signal is computed once and cached until the cells or
        the recording change, so adding one cell to the selection only
        extracts that cell.
        """
        ids = self._selected_sorted()
        missing = [cid for cid in ids if cid not in self._signal_cache]
        if missing:
            new = signals.extract_signals(self.img_array, self.labels, missing)
            for col in new.columns:
                self._signal_cache[signals.parse_cell_column(col)] = new[col]
        if ids:
            df = pd.concat([self._signal_cache[cid] for cid in ids], axis=1)
        else:
            df = pd.DataFrame(index=pd.RangeIndex(self.img_array.shape[0], name="frame"))
        df.index = pd.RangeIndex(self.img_array.shape[0], name="frame")
        return df

    def _selected_signals(self):
        """Raw signals of the selected cells (frames x "cell_<id>")."""
        return self._extract_selected()

    # ---- stages 5 (signals, normalization & events) and 6 (correlation) follow the selection

    def _load_analysis_settings(self):
        """Normalization, peak and correlation settings: those the project
        was saved with, else the defaults (no normalization, no peaks,
        Pearson)."""
        rec = self.project.get("signals") if self.project is not None else None
        self.analysis_settings = core_analysis.settings_from_params(rec.params if rec is not None else None)
        self.peak_params = {}       # {method: params} last used for each peak method
        if self.analysis_settings["peak_method"] in events.PEAK_METHODS:
            self.peak_params[self.analysis_settings["peak_method"]] = dict(self.analysis_settings["peak_params"])
        rec = self.project.get("correlation") if self.project is not None else None
        method = str(rec.params.get("method") or "").lower() if rec is not None else ""
        self.corr_method = method if method in correlation.CORRELATION_METHODS else "pearson"

    def _needs_update(self, key):
        """True if stage `key` should be (re)computed: not run, out of date
        or missing. A stage that is up to date (computed or loaded) is kept."""
        return self.project is not None and self.project.status(key) not in (DONE, LOADED)

    def _clear_computed(self, key):
        rec = self.project.get(key) if self.project is not None else None
        if rec is not None and rec.origin == "computed":
            self.project.clear_stage(key)

    def _signals_stage_matches(self):
        """True if stage 5 is up to date and already holds the selected
        cells, normalized and searched for events with the current settings
        (e.g. a project was just reopened): then it is left as is, so the
        correlation computed from it stays up to date."""
        rec = self.project.get("signals") if self.project is not None else None
        if rec is None or not rec.available or self._needs_update("signals"):
            return False
        if (list(rec.params.get("cells") or []) != self._selected_sorted()
                or rec.items.get("signals") is None or rec.items.get("normalized_signals") is None):
            return False
        saved = core_analysis.settings_from_params(rec.params)
        current = {**self.analysis_settings,
                   "peak_params": dict(self.peak_params.get(self.analysis_settings["peak_method"], {}))}
        return core_analysis.settings_key(saved) == core_analysis.settings_key(current)

    def _update_pipeline(self, selection_changed=True):
        """Stages 5 and 6 follow the selection. Whenever the selected cells
        change (and the recording is loaded), their signals are extracted,
        normalized and searched for events with the last settings applied
        in the Cell Signals tab (or the project's), and recorded as stage 5;
        their correlation, with the last method chosen, is recomputed and
        recorded as stage 6, and an open correlation tab is redrawn. The
        correlation is only recomputed here, when the selection changes (or
        when a correlation type is chosen): applying another normalization doesn't.
        Stages that are still up to date (e.g. a project just reopened,
        selection_changed=False) are left as they are. With no cells
        selected both are cleared; with a single cell there is no
        correlation, so stage 6 is cleared."""
        if not self._auto_signals or self.labels is None or self.img_array is None:
            return
        self._corr_included &= set(self.selected_clusters)   # cells that left stage 5 leave stage 6 too
        window_open = self._corr_window_open()
        if not self.selected_clusters:
            self.signals_df = self.norm_df = self.events_df = None
            self.lowest_points_used = {}
            self.current_corr_matrix = self._corr_basis = None
            self._clear_computed("signals")
            self._clear_computed("correlation")
            if window_open:
                self._redraw_correlation()
            return
        need_signals = self.project is not None and not self._signals_stage_matches()
        need_corr = need_signals or (selection_changed and self._needs_update("correlation"))
        if not (need_signals or need_corr or window_open):
            return
        if not self._compute_results(corr=need_corr or not self._corr_matches_selection()):
            if window_open:
                self._redraw_correlation()
            return
        self._record_results(signals=need_signals, corr=need_corr)
        if window_open:
            self._redraw_correlation()

    def _note(self, text):
        """A message about the automatic stages, in the window's info line."""
        self.info_label.config(text=text)

    def _compute_results(self, interactive=False, corr=True):
        """Signals of the selected cells, their normalization and events
        (stage 5) and, if `corr`, their correlation (stage 6), in memory.
        `interactive`: problems are shown in dialogs (the correlation tab's
        buttons) instead of the info line. False if the signals can't be
        extracted."""
        try:
            self.signals_df = self._extract_selected()
        except Exception as e:      # e.g. recording and cells don't match
            self.signals_df = None
            self._note(f"Could not extract signals: {e}")
            return False
        self._run_analysis(interactive)
        if corr:
            self._compute_correlation()
        return True

    def _run_analysis(self, interactive=False):
        """Normalization and events of self.signals_df with self.analysis_settings. If a
        signal can't be normalized (e.g. its lowest-points baseline reaches
        zero), the raw signals are used and the user is told."""
        parent = self.corr_window if self._corr_window_open() else self.window
        try:
            result = self._analyzer.run(self.signals_df, self.analysis_settings)
        except ValueError as e:
            raw = {**self.analysis_settings, "method": "none", "smooth": False, "subtract": False}
            if interactive:
                messagebox.showwarning("Can't Normalize", f"{e}\n\nShowing the raw signals instead.",
                                       parent=parent)
                self.analysis_settings = raw
            else:
                self._note(f"Can't normalize ({e}): using the raw signals")
            result = self._analyzer.run(self.signals_df, raw)
        if result.events_error:
            if interactive:
                messagebox.showwarning("Can't Detect Peaks", result.events_error, parent=parent)
            else:
                self._note(result.events_error)
        self.analysis_result = result
        self.norm_df = result.norm_df
        self.events_df = result.events_df
        self.norm_description = result.description
        self.lowest_points_used = result.lowest_points_used

    def _compute_correlation(self):
        """Stage 6: correlation of the normalized signals of stage 6's cells (2+ cells)."""
        basis = self._corr_df(self.norm_df)
        if basis is not None and basis.shape[1] >= 2:
            self.current_corr_matrix = correlation.correlation_matrix(basis, self.corr_method)
            self.current_method = self.corr_method.capitalize()
            self._corr_basis = basis
        else:
            self.current_corr_matrix = self._corr_basis = None

    def _corr_matches_selection(self):
        """True if the correlation in memory is for stage 6's cells."""
        m = self.current_corr_matrix
        return m is not None and [str(c) for c in m.columns] == self._corr_columns()

    @property
    def corr_is_stale(self):
        """True if the correlation shown was computed from other normalized
        signals than the current ones (another normalization was applied
        since): it is updated when the selection changes, or with a
        correlation type."""
        if self.current_corr_matrix is None or self.norm_df is None:
            return False
        return self._corr_basis is None or not self._corr_basis.equals(self._corr_df(self.norm_df))

    def _correlation_for_view(self):
        """The correlation to show when the correlation tab opens, without
        recomputing it: the one in memory, or else the project's (stage 6)
        if it is for stage 6's cells. Only if there is none for these
        cells is it computed (and recorded)."""
        if self._corr_matches_selection():
            return
        rec = self.project.get("correlation") if self.project is not None else None
        stored = self.project.data("correlation") if rec is not None else None
        ids = self._corr_columns()
        if stored is not None and [str(c) for c in stored.columns] == ids and len(ids) >= 2:
            self.current_corr_matrix = stored
            method = str(rec.params.get("method") or self.corr_method)
            self.current_method = method.capitalize()
            self._corr_basis = self._corr_df(self.norm_df) if not self._needs_update("correlation") else None
            return
        self._compute_correlation()
        self._record_results(signals=False, corr=self._needs_update("correlation"))

    def _record_results(self, signals=True, corr=True):
        """Record stage 5 and/or 6 from the results in memory."""
        if self.project is None or self.signals_df is None:
            return
        if signals:
            result = self.analysis_result
            self._report("signals", {"signals": self.signals_df, **result.items},
                         params={"cells": self._selected_sorted(), "measure": "mean of cell pixels",
                                 **result.params})
        if corr:
            if self.current_corr_matrix is not None:
                self._report_correlation(self.current_corr_matrix, self.corr_method)
            else:
                self._clear_computed("correlation")

    def _report_correlation(self, corr_matrix, method):
        self._report("correlation", {"correlation": corr_matrix},
                     params={"method": method.lower(), "signals": self.norm_description,
                             "cells": [signals.parse_cell_column(c) for c in corr_matrix.columns],
                             "clustering": correlation.LINKAGE_DESCRIPTION})

    def save_selected_signals(self):
        """Save the mean signal of each selected cell (shared NecLab signals format)."""
        if not self._require_cells() or not self._require_stack("Extracting signals"):
            return
        if not self.selected_clusters:
            messagebox.showwarning("Warning", "No cells selected", parent=self.window)
            return
        self._save("signals", self._selected_signals(), "Save Signals", initialfile="cell_signals.csv")

    def save_cells(self, only_selected=None):
        """Save the cells as a label image (+ cell table .csv next to it).

        only_selected: True/False, or None to ask when there is a selection.
        """
        if not self._require_cells():
            return
        if only_selected is None:
            only_selected = False
            if self.selected_clusters:
                answer = messagebox.askyesnocancel(
                    "Save Cells",
                    f"Save only the {len(self.selected_clusters)} selected cells?\n\n"
                    f"Yes = selected cells only, No = all {len(self.cell_pix)} cells",
                    parent=self.window)
                if answer is None:
                    return
                only_selected = answer
        labels = (segmentation.subset_labels(self.labels, self.selected_clusters)
                  if only_selected else self.labels)
        self._save("cells", labels, "Save Cells")

    def _on_window_close(self):
        """Close this view with the tabs it opened (signals & correlation, 3D)."""
        self._close_correlation_window()
        for tab in self.extra_tabs:
            tab.close()
        self.extra_tabs = []
        if self.current_fig is not None:
            plt.close(self.current_fig)
            self.current_fig = None
        self.tab.close()

    close = _on_window_close

    # -------------------------------------------------------- correlation

    def use_selected_clusters(self):
        """Open the Signals & Correlation tab (stage 6). Its Selection holds
        the stage 5 cells (this tab's selection) that are correlated; cells
        removed or added back there only change stage 6, never this tab's
        selection or stage 5."""
        if not self._require_cells():
            return
        if not self._require_stack("The correlation analysis"):
            return
        if self._corr_window_open():      # already open: show it instead of making another
            self._redraw_correlation()
            self.corr_tab.show()
            return
        self.show_correlation_analysis()

    def show_correlation_analysis(self):
        """The Signals & Correlation tab (stage 6): the cells of stage 5
        (this tab's selection), the Selection whose correlation is computed
        (stage 6's cells: those of stage 5 minus the ones removed here; a
        change here affects stage 6 only), the correlation type and one
        plot at a time. The normalization and peaks (stage 5) are set in the Cell
        Signals tab. Only one at a time: opening it again replaces the
        previous one."""
        self._close_correlation_window()
        self.corr_tab = add_tab(self.notebook, f"Signals & Correlation - {self.method_name}",
                                parent=self.window, on_close=self._close_correlation_window, stages=6)
        self.corr_window = self.corr_tab.frame
        self.corr_highlight = None      # cell ID highlighted in the plot (picked in the Selection list)
        self._corr_selection_ids = []   # cell IDs of the Selection list's rows (after "(all cells)")
        self.corr_show_peaks_var = tk.BooleanVar(value=True)
        self.corr_show_points_var = tk.BooleanVar(value=False)
        self.corr_plot_var = tk.StringVar(value=self._corr_plot_kind)
        self.corr_stack_var = tk.BooleanVar(value=self._corr_stacked)
        self.corr_labels_var = tk.BooleanVar(value=self._corr_show_labels)

        def build_view(m):
            m.add_checkbutton(label="Show peaks", variable=self.corr_show_peaks_var,
                              command=self._draw_corr_plot)
            m.add_checkbutton(label="Show lowest points", variable=self.corr_show_points_var,
                              command=self._draw_corr_plot)

        def build_save(m):
            m.add_command(label="Save Plot...", command=self.save_corr_plot)
            m.add_separator()
            m.add_command(label="Export Time Series...", command=self.export_time_series)
            m.add_command(label="Export Normalized Signals...", command=self.export_normalized)
            m.add_command(label="Export Events...", command=self.export_events)
            m.add_command(label="Export Correlation...", command=self.export_correlation)
            m.add_command(label="Export Cells...", command=self.export_corr_cells)
            m.add_separator()
            m.add_command(label="Generate Report...", command=self.generate_report)

        self.corr_tab.add_menu("View", build_view)
        self.corr_tab.add_menu("Save", build_save)

        body = self.corr_tab.body
        body.rowconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)

        side = tk.Frame(body, bg=_PANEL, width=290, highlightbackground=_BORDER, highlightthickness=1)
        side.grid(row=0, column=0, sticky='nsew', padx=(8, 0), pady=8)
        side.grid_propagate(False)
        side.columnconfigure(0, weight=1)

        def section(text, row):
            tk.Label(side, text=text, font=('Arial', 8, 'bold'), bg=_PANEL, fg=_SUB).grid(
                row=row, column=0, sticky='w', padx=12, pady=(10, 2))
            tk.Frame(side, bg=_BORDER, height=1).grid(row=row + 1, column=0, sticky='ew', padx=10)
            return row + 2

        def info(row):
            label = tk.Label(side, text="", bg=_PANEL, fg=_SUB, font=('Arial', 8), justify='left',
                             anchor='w', wraplength=262)
            label.grid(row=row, column=0, sticky='ew', padx=12, pady=2)
            return label

        def listbox(row, selectmode):
            frame = tk.Frame(side, bg=_CARD, highlightbackground=_BORDER, highlightthickness=1)
            frame.grid(row=row, column=0, sticky='nsew', padx=10, pady=(2, 4))
            side.rowconfigure(row, weight=1)
            frame.rowconfigure(0, weight=1)
            frame.columnconfigure(0, weight=1)
            scroll = tk.Scrollbar(frame, relief='flat', width=10)
            scroll.grid(row=0, column=1, sticky='ns')
            box = tk.Listbox(frame, yscrollcommand=scroll.set, selectmode=selectmode, height=4,
                             exportselection=False, font=('Arial', 10), bg=_CARD, fg=_TEXT,
                             selectbackground=_ACC, selectforeground='white', relief='flat',
                             bd=0, highlightthickness=0, activestyle='none')
            box.grid(row=0, column=0, sticky='nsew')
            scroll.config(command=box.yview)
            return box

        # ---- the cells of stage 5; the ones picked here are added to stage 6's Selection
        row = section("CELLS (STAGE 5)", 0)
        self.corr_cells_info = info(row)
        row += 1
        self.corr_cells_listbox = listbox(row, tk.EXTENDED)
        self.corr_cells_listbox.bind('<Double-Button-1>', lambda e: self._corr_add_picked())
        row += 1
        buttons = tk.Frame(side, bg=_PANEL)
        buttons.grid(row=row, column=0, sticky='ew', padx=10, pady=(0, 2))
        row += 1
        for i, (text, command) in enumerate((("Add ↓", self._corr_add_picked),
                                             ("Add All", self._corr_add_all),
                                             ("Remove", self._corr_remove_picked),
                                             ("Clear", self._corr_clear))):
            buttons.columnconfigure(i, weight=1)
            tk.Button(buttons, text=text, command=command, font=('Arial', 9), padx=2).grid(
                row=0, column=i, sticky='ew', padx=1)

        # ---- the cells correlated (the selection); one can be highlighted
        row = section("SELECTION (STAGE 6)", row)
        self.corr_info_label = info(row)
        row += 1
        self.corr_selection_listbox = listbox(row, tk.BROWSE)
        self.corr_selection_listbox.bind('<<ListboxSelect>>', self._on_corr_highlight)
        self.corr_selection_listbox.bind('<Delete>', lambda e: self._corr_remove_picked())
        self.corr_selection_listbox.bind('<BackSpace>', lambda e: self._corr_remove_picked())
        row += 1

        row = section("CORRELATION (STAGE 6)", row)
        corr_frame = tk.Frame(side, bg=_PANEL)
        corr_frame.grid(row=row, column=0, sticky='ew', padx=10, pady=(4, 2))
        row += 1
        tk.Label(corr_frame, text="Type:", bg=_PANEL, fg=_TEXT, font=('Arial', 9)).grid(row=0, column=0, sticky='w')
        self.corr_method_var = tk.StringVar(value=self.corr_method.capitalize())
        method_box = ttk.Combobox(corr_frame, textvariable=self.corr_method_var, state='readonly', width=14,
                                  values=[m.capitalize() for m in correlation.CORRELATION_METHODS])
        method_box.grid(row=0, column=1, sticky='w', padx=(6, 0))
        method_box.bind('<<ComboboxSelected>>',
                        lambda e: self.calculate_correlation(self.corr_method_var.get()))
        tk.Label(corr_frame, text=f"Dendrogram: {correlation.LINKAGE_DESCRIPTION}", bg=_PANEL, fg=_SUB,
                 font=('Arial', 8), justify='left', wraplength=262).grid(
            row=1, column=0, columnspan=2, sticky='w', pady=(2, 0))

        row = section("PLOT", row)
        plot_box = ttk.Combobox(side, textvariable=self.corr_plot_var, values=list(_CORR_PLOTS),
                                state='readonly', width=34)
        plot_box.grid(row=row, column=0, sticky='ew', padx=10, pady=(4, 2))
        plot_box.bind('<<ComboboxSelected>>', lambda e: self._on_corr_plot_kind())
        row += 1
        # Options of the time series only (greyed out for the other plots).
        self._corr_series_options = []
        for text, var in (("Stack signals (one row per cell)", self.corr_stack_var),
                          ("Show labels", self.corr_labels_var)):
            check = tk.Checkbutton(side, text=text, variable=var, command=self._on_corr_series_option,
                                   bg=_PANEL, activebackground=_PANEL, font=('Arial', 9))
            check.grid(row=row, column=0, sticky='w', padx=10)
            self._corr_series_options.append(check)
            row += 1
        self._update_corr_series_options()

        tk.Label(side, text="Normalization and peaks (stage 5) are set in the Cell Signals tab.",
                 bg=_PANEL, fg=_SUB, font=('Arial', 8), justify='left', wraplength=262).grid(
            row=row, column=0, sticky='ew', padx=12, pady=(8, 2))
        row += 1
        if self.on_open_cell_view is not None:
            tk.Button(side, text="Open Cell Signals (stage 5)", command=self.on_open_cell_view,
                      font=('Arial', 9)).grid(row=row, column=0, sticky='ew', padx=10, pady=(0, 10))

        plot = tk.Frame(body, bg=_PANEL, highlightbackground=_BORDER, highlightthickness=1)
        plot.grid(row=0, column=1, sticky='nsew', padx=8, pady=8)
        self.corr_fig = Figure(figsize=(9, 7))
        self.corr_canvas = FigureCanvasTkAgg(self.corr_fig, master=plot)
        toolbar = NavigationToolbar2Tk(self.corr_canvas, plot, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.corr_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Stages 5-6 normally already follow the selection: compute stage 5
        # in memory for the plots (recording it only if it doesn't match),
        # and show the existing correlation rather than recomputing it.
        if self.selected_clusters and self._compute_results(interactive=True, corr=False):
            if self.project is not None and not self._signals_stage_matches():
                self._record_results(signals=True, corr=False)
            self._correlation_for_view()
        self._redraw_correlation()


    def _corr_window_open(self):
        try:
            return self.corr_window is not None and bool(self.corr_window.winfo_exists())
        except tk.TclError:
            return False

    # ---- the tab's lists: stage 5's cells and stage 6's (a subset of them)
    #
    # Changes made here only change stage 6: the cells of stage 5 (this
    # tab's selection) are never touched. A stage only affects the stages
    # after it.

    def _corr_selection_changed(self):
        """Stage 6's cells were changed in the correlation tab: recompute
        and record the correlation (stage 6 only) and redraw."""
        self._compute_correlation()
        self._record_results(signals=False, corr=True)
        self._redraw_correlation()

    def _corr_add_picked(self):
        """Add the stage 5 cells picked in the Cells list to stage 6."""
        if not self._corr_window_open():
            return
        ids = self._selected_sorted()
        new = {ids[i] for i in self.corr_cells_listbox.curselection()
               if i < len(ids) and ids[i] not in self._corr_included}
        if not new:
            return
        self._corr_included |= new
        self._corr_selection_changed()

    def _corr_add_all(self):
        """Correlate every cell of stage 5."""
        if not self._corr_window_open() or len(self._corr_cells()) == len(self.selected_clusters):
            return
        self._corr_included = set(self.selected_clusters)
        self._corr_selection_changed()

    def _corr_clear(self):
        """Leave every cell out of stage 6 (stage 5 keeps them)."""
        if not self._corr_window_open() or not self._corr_cells():
            return
        self._corr_included = set()
        self._corr_selection_changed()

    def _corr_remove_picked(self):
        """Remove the cell picked in the Selection list from stage 6, or,
        if none is picked there, the cells picked in the Cells list."""
        if not self._corr_window_open():
            return
        picked = self.corr_selection_listbox.curselection()
        if picked and 0 < picked[0] <= len(self._corr_selection_ids):
            remove = [self._corr_selection_ids[picked[0] - 1]]
        else:
            ids = self._selected_sorted()
            remove = [ids[i] for i in self.corr_cells_listbox.curselection() if i < len(ids)]
        remove = {cid for cid in remove if cid in self._corr_cells()}
        if not remove:
            return
        self._corr_included -= remove
        self._corr_selection_changed()

    def _on_corr_highlight(self, _event=None):
        picked = self.corr_selection_listbox.curselection()
        cid = None
        if picked and 0 < picked[0] <= len(self._corr_selection_ids):
            cid = self._corr_selection_ids[picked[0] - 1]
        if cid != self.corr_highlight:
            self.corr_highlight = cid
            self._draw_corr_plot()

    def _on_corr_plot_kind(self):
        self._corr_plot_kind = self.corr_plot_var.get()
        self._update_corr_series_options()
        self._draw_corr_plot()

    def _update_corr_series_options(self):
        state = 'normal' if self.corr_plot_var.get() == _CORR_PLOTS[0] else 'disabled'
        for check in self._corr_series_options:
            check.config(state=state)

    def _on_corr_series_option(self):
        """'Stack signals' or 'Show labels' was toggled (kept when the tab is reopened)."""
        self._corr_stacked = bool(self.corr_stack_var.get())
        self._corr_show_labels = bool(self.corr_labels_var.get())
        self._draw_corr_plot()

    def _corr_peak_counts(self):
        """{cell ID: number of peaks}, or None without a peak method."""
        if self.events_df is None:
            return None
        if not len(self.events_df):
            return {}
        return {int(k): int(v) for k, v in self.events_df["cell_id"].value_counts().items()}

    def _refresh_corr_lists(self):
        """Fill the Cells list (stage 5's cells) and the Selection list
        (stage 6's), keeping what is picked in them."""
        ids = self._selected_sorted()
        selected = self._corr_cells()
        in_selection = set(selected)
        counts = self._corr_peak_counts()

        cells = self.corr_cells_listbox
        old = getattr(self, '_corr_cells_ids', [])
        picked = {old[i] for i in cells.curselection() if i < len(old)}
        self._corr_cells_ids = ids
        cells.delete(0, tk.END)
        for i, cid in enumerate(ids):
            cells.insert(tk.END, f"Cell {cid}  ({len(self.cell_pix[cid])} px)"
                                 + ("   ✓" if cid in in_selection else ""))
            if cid in in_selection:
                cells.itemconfig(i, fg=_SUB)
            if cid in picked:
                cells.selection_set(i)
        self.corr_cells_info.config(text=f"{len(ids)} cells in stage 5 (selected in the cell detection tab) · "
                                         f"{len(selected)} correlated (double-click or Add ↓ to add)")

        if self.corr_highlight not in in_selection:
            self.corr_highlight = None
        self._corr_selection_ids = selected
        box = self.corr_selection_listbox
        box.delete(0, tk.END)
        box.insert(tk.END, "(all cells)")
        for cid in selected:
            text = f"Cell {cid}"
            if counts is not None:
                n = counts.get(cid, 0)
                text += f"   ·  {n} peak{'s' if n != 1 else ''}"
            box.insert(tk.END, text)
        index = 0 if self.corr_highlight is None else selected.index(self.corr_highlight) + 1
        box.selection_set(index)
        box.see(index)

    def _corr_info_text(self):
        n = len(self._corr_cells())
        if self.signals_df is None or self.norm_df is None or n == 0:
            return "No cells in the selection.", False
        lines = [f"{n} cell{'s' if n != 1 else ''} · {len(self.norm_df)} frames · {self.norm_description}"]
        if self.events_df is not None:
            lines.append(f"{len(self._corr_df(self.events_df))} peaks "
                         f"({self.analysis_result.settings['peak_method']})")
        else:
            lines.append("No peak method chosen")
        if self.current_corr_matrix is not None:
            lines.append(f"{self.current_method} correlation · click a cell to highlight it")
        else:
            lines.append("Add at least 2 cells for a correlation")
        stale = self.corr_is_stale
        if stale:
            lines.append("Correlation not updated for this normalization: it updates when the "
                         "selection changes, or choose the correlation type again.")
        return "\n".join(lines), stale

    def _redraw_correlation(self):
        """Refresh the correlation tab from the results in memory (after a
        selection change, new stage 5 settings or a correlation type)."""
        if not self._corr_window_open():
            return
        self._refresh_corr_lists()
        text, stale = self._corr_info_text()
        self.corr_info_label.config(text=text, fg='#b45309' if stale else _SUB)
        self.corr_method_var.set(self.corr_method.capitalize())
        self._draw_corr_plot()

    def apply_settings(self, settings):
        """Use these normalization and peak settings (see
        neclab_core.analysis.DEFAULT_SETTINGS) from now on, as chosen in
        the Cell Signals tab: recompute and record stage 5. The correlation
        (stage 6) isn't recomputed: that happens when the selection
        changes, or when a correlation type is chosen. If the normalized
        signals didn't change (e.g. only the peaks did), the correlation
        still holds and is recorded again so it stays up to date; otherwise
        it is shown as not updated, and stage 6 is out of date."""
        settings = {**core_analysis.DEFAULT_SETTINGS, **settings}
        if settings["peak_method"] in events.PEAK_METHODS:
            self.peak_params[settings["peak_method"]] = dict(settings.get("peak_params") or {})
        self.analysis_settings = settings
        if self.signals_df is None and not (self.selected_clusters and self._compute_results(
                interactive=True, corr=False)):
            return
        self._process_settings()

    def owns_signals_stage(self):
        """True if the project's stage 5 holds this tab's selected cells,
        extracted from its recording: settings for stage 5 then go
        through this tab (apply_settings), which keeps it up to date."""
        if self.project is None or self.img_array is None or self.labels is None or not self.selected_clusters:
            return False
        rec = self.project.get("signals")
        return rec is not None and list(rec.params.get("cells") or []) == self._selected_sorted()

    def _process_settings(self):
        """Recompute stage 5 with self.analysis_settings and record it (see
        apply_settings)."""
        self._run_analysis(interactive=True)
        self._record_results(signals=True, corr=False)
        if self.current_corr_matrix is not None and not self.corr_is_stale:
            self._record_results(signals=False, corr=True)
        self._redraw_correlation()

    def export_events(self):
        """Save the detected peaks (stage 5 events format)."""
        if self.events_df is None:
            messagebox.showwarning("No Events", "Choose a peak method in the Cell Signals tab first.",
                                   parent=self.corr_window if self._corr_window_open() else self.window)
            return
        self._save("events", self._corr_df(self.events_df), "Export Events", initialfile="events.csv")

    def calculate_correlation(self, method):
        """A correlation type was chosen: use `method` from now on (also
        when the selection changes), record stage 6 and redraw."""
        if self.norm_df is None or len(self._corr_cells()) < 2:
            messagebox.showwarning("Warning", "You need at least 2 cells in the selection",
                                   parent=self.corr_window if self._corr_window_open() else self.window)
            if self._corr_window_open():
                self.corr_method_var.set(self.corr_method.capitalize())
            return
        self.corr_method = method.lower()
        self._compute_correlation()
        self._record_results(signals=False, corr=True)
        self._redraw_correlation()

    # ---- the plot (one at a time, chosen in the tab's Plot list)

    def _corr_highlight_column(self, columns):
        col = None if self.corr_highlight is None else signals.cell_column(self.corr_highlight)
        return col if col in [str(c) for c in columns] else None

    def _draw_corr_plot(self):
        if not self._corr_window_open():
            return
        fig = self.corr_fig
        fig.clear()

        def message(text):
            ax = fig.add_subplot(111)
            ax.axis('off')
            ax.text(0.5, 0.5, text, ha='center', va='center', fontsize=11, color='gray',
                    transform=ax.transAxes)

        kind = self.corr_plot_var.get()
        if self.signals_df is None or self.norm_df is None or self.norm_df.shape[1] == 0:
            message("No cells in stage 5.\n\nSelect cells in the cell detection tab\n"
                    "(click, drag or Select All).")
        elif not self._corr_cells():
            message("No cells in the selection.\n\nAdd stage 5 cells with the lists on the left.")
        elif kind == _CORR_PLOTS[0]:
            self._plot_signals(fig.add_subplot(111))
        elif self.current_corr_matrix is None:
            message(f"{kind}\n\nAdd at least 2 cells to the selection for a correlation.")
        elif kind == _CORR_PLOTS[1]:
            self._plot_corr_matrix(fig, fig.add_subplot(111), self.current_corr_matrix,
                                   f'Correlation Matrix ({self.current_method})')
        elif kind == _CORR_PLOTS[2]:
            self._plot_corr_distribution(fig.add_subplot(111), self.current_corr_matrix)
        else:
            self._plot_dendrogram(fig.add_subplot(111), self.current_corr_matrix)
        for ax in fig.axes:         # the same text sizes as the Cell Signals tab
            ax.tick_params(labelsize=8)
            ax.xaxis.label.set_size(9)
            ax.yaxis.label.set_size(9)
        try:
            fig.tight_layout()
        except Exception:       # e.g. a figure too small to fit its labels
            pass
        self.corr_canvas.draw_idle()

    def _plot_signals(self, ax):
        """The time series of the selected cells: all on one axis, or, with
        'Stack signals', one row per cell on a shared scale. 'Show labels'
        off leaves only the signals and the frame numbers."""
        stacked = bool(self.corr_stack_var.get())
        show_labels = bool(self.corr_labels_var.get())
        show_points = bool(self.corr_show_points_var.get())
        points_used = getattr(self, 'lowest_points_used', {}) if show_points else {}
        points_labelled = False
        norm = self._corr_df(self.norm_df)
        show_peaks = self.events_df is not None and bool(self.corr_show_peaks_var.get())
        peaks = events.events_by_column(self._corr_df(self.events_df), norm.columns) if show_peaks else {}
        peaks_labelled = False
        columns = list(norm.columns)
        labels = [f"Cell {signals.parse_cell_column(c)}" for c in columns]
        n = len(columns)
        highlight = self._corr_highlight_column(columns)
        data = norm.to_numpy(dtype=float)
        frames = len(norm)

        # Stacked: row i (from the top) spans [n-1-i, n-i]; each signal starts at
        # its own minimum, and the largest range of all fills 80% of a row, so
        # every row has the same scale and no two rows touch.
        lows = np.nanmin(data, axis=0) if stacked and frames else np.zeros(n)
        span = float(np.nanmax(data - lows)) if stacked and frames and np.isfinite(data).any() else 0.0
        if not np.isfinite(span) or span <= 0:
            span = 1.0
        scale = _STACK_FILL / span

        def to_plot(i, values):
            if not stacked:
                return values
            return (values - lows[i]) * scale + (n - 1 - i) + (1 - _STACK_FILL) / 2

        for i, (col, label) in enumerate(zip(columns, labels)):
            values = to_plot(i, data[:, i])
            emphasized = highlight is None or col == highlight
            line, = ax.plot(values, label=label, alpha=0.85 if emphasized else 0.15,
                            linewidth=1.8 if col == highlight else 1.0, zorder=3 if emphasized else 1)
            if stacked:
                ax.axhspan(n - 1 - i, n - i, color='#f1f5f9' if i % 2 else 'white', zorder=0)
            if not emphasized:
                continue
            px = points_used.get(col)
            if px is not None and len(px):
                ax.scatter(px, values[px], s=28, color=line.get_color(), edgecolors='black', linewidths=0.6,
                           zorder=4, label=None if points_labelled else 'Lowest points used')
                points_labelled = True
            pk = peaks.get(col)
            if pk is not None and len(pk):
                ax.scatter(pk, values[pk], s=45, marker='^', color=line.get_color(), edgecolors='crimson',
                           linewidths=1.0, zorder=5, label=None if peaks_labelled else 'Peaks')
                peaks_labelled = True

        units = 'Average Intensity' if self.norm_description == "raw" else 'Normalized value'
        if stacked:
            ax.set_ylim(0, n)
            ax.set_xlim(0, max(frames - 1, 1) * (1.07 if show_labels else 1.0))   # room for the scale bar
            ax.grid(True, axis='x', alpha=0.3)
            if show_labels:
                ax.set_yticks([n - 0.5 - i for i in range(n)])
                ax.set_yticklabels(labels)
                if highlight is not None:
                    tick = ax.get_yticklabels()[columns.index(highlight)]
                    tick.set_color('crimson')
                    tick.set_fontweight('bold')
                bar = _nice_round(span * 0.4)
                x = max(frames - 1, 1) * 1.015
                y0 = (1 - _STACK_FILL) / 2
                ax.plot([x, x], [y0, y0 + bar * scale], color='black', linewidth=2.5, clip_on=False, zorder=6)
                ax.text(x, y0 + bar * scale / 2, f"  {bar:g}", va='center', ha='left', fontsize=8,
                        clip_on=False)
            else:
                ax.set_yticks([])
        else:
            ax.grid(True, alpha=0.3)
        if not show_labels:
            return
        title = (f'Time Series, one row per cell, shared scale ({self.norm_description})' if stacked
                 else f'Time Series of Selected Cells ({self.norm_description})')
        if self.events_df is not None:
            title += (f' - {len(self._corr_df(self.events_df))} peaks '
                      f'({self.analysis_result.settings["peak_method"]})')
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Frame')
        ax.set_ylabel(f'{units} (scale bar)' if stacked else units)
        if not stacked and n <= 30:
            ax.legend(fontsize=7, loc='upper right', ncol=1 if n <= 10 else 2, framealpha=0.8)

    @staticmethod
    def _corr_labels(corr_matrix):
        return [f"Cell {signals.parse_cell_column(c)}" for c in corr_matrix.columns]

    def _plot_corr_matrix(self, fig, ax, corr_matrix, title):
        labels = self._corr_labels(corr_matrix)
        n = len(labels)
        im = ax.imshow(corr_matrix.values, cmap='RdBu', vmin=-1, vmax=1)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_yticklabels(labels)
        ax.set_title(title, fontsize=10)
        if n <= 20:
            for i in range(n):
                for j in range(n):
                    ax.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}', ha="center", va="center",
                            color="black", fontweight="bold", fontsize=8 if n <= 10 else 6)
        highlight = self._corr_highlight_column(corr_matrix.columns)
        if highlight is not None:
            k = [str(c) for c in corr_matrix.columns].index(highlight)
            for rect in (Rectangle((-0.5, k - 0.5), n, 1), Rectangle((k - 0.5, -0.5), 1, n)):
                rect.set(fill=False, edgecolor='gold', linewidth=2.5, zorder=5)
                ax.add_patch(rect)
            for ticks in (ax.get_xticklabels(), ax.get_yticklabels()):
                ticks[k].set_color('crimson')
                ticks[k].set_fontweight('bold')
        fig.colorbar(im, ax=ax)

    def _plot_corr_distribution(self, ax, corr_matrix):
        values = corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)]
        bins = np.histogram_bin_edges(values, bins=20)
        ax.hist(values, bins=bins, alpha=0.7, color='skyblue', edgecolor='black', label='All pairs')
        highlight = self._corr_highlight_column(corr_matrix.columns)
        if highlight is not None:
            k = [str(c) for c in corr_matrix.columns].index(highlight)
            own = np.delete(corr_matrix.values[k], k)
            ax.hist(own, bins=bins, alpha=0.6, color='crimson', edgecolor='black',
                    label=f'Pairs with {self._corr_labels(corr_matrix)[k]}')
            ax.legend(fontsize=7)
        ax.set_title(f'Distribution of Correlations ({self.current_method})', fontsize=10)
        ax.set_xlabel('Correlation Value')
        ax.set_ylabel('Frequency')
        ax.grid(True, alpha=0.3)

    def _plot_dendrogram(self, ax, corr_matrix):
        from scipy.cluster.hierarchy import dendrogram
        labels = self._corr_labels(corr_matrix)
        try:
            dendrogram(correlation.cluster_linkage(corr_matrix), labels=labels, ax=ax,
                       leaf_rotation=90 if len(labels) > 12 else 0)
        except ValueError as e:
            ax.axis('off')
            ax.text(0.5, 0.5, f"Can't build the dendrogram:\n{e}", ha='center', va='center',
                    transform=ax.transAxes, wrap=True)
            ax.set_title('Dendrogram', fontsize=10)
            return
        highlight = self._corr_highlight_column(corr_matrix.columns)
        if highlight is not None:
            name = labels[[str(c) for c in corr_matrix.columns].index(highlight)]
            for tick in ax.get_xticklabels():
                if tick.get_text() == name:
                    tick.set_color('crimson')
                    tick.set_fontweight('bold')
        ax.set_title(f'Cell Dendrogram ({self.current_method}, {correlation.LINKAGE_DESCRIPTION})', fontsize=10)
        ax.set_xlabel('Cells')
        ax.set_ylabel('Distance')

    def save_corr_plot(self):
        """Save the plot shown in the correlation tab."""
        if not self._corr_window_open():
            return
        kind = self.corr_plot_var.get().lower().replace(" ", "_")
        filename = asksaveasfilename(
            parent=self.corr_window, title="Save Plot",
            initialfile=f'{self.method_name.replace(" ", "_")}_{kind}.png', defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"), ("SVG files", "*.svg"),
                       ("EPS files", "*.eps"), ("All Files", "*.*")])
        if filename:
            self.corr_fig.savefig(filename, dpi=300, bbox_inches='tight')

    def export_time_series(self):
        """Save the signals of the correlation tab's cells (shared NecLab signals format)."""
        if self.signals_df is None or not self._corr_cells():
            messagebox.showwarning("Warning", "No data to export")
            return
        self._save("signals", self._corr_df(self.signals_df), "Export Time Series",
                   initialfile="cell_signals.csv")

    def export_normalized(self):
        """Save the normalized signals shown in the plot (stage 5 format)."""
        if self.norm_df is None or not self._corr_cells():
            messagebox.showwarning("Warning", "No data to export")
            return
        self._save("normalized_signals", self._corr_df(self.norm_df), "Export Normalized Signals",
                   initialfile="cell_signals_norm.csv")

    def export_corr_cells(self):
        """Save the correlation tab's cells as a label image (+ cell table)."""
        ids = self._corr_cells()
        if not ids:
            messagebox.showwarning("Warning", "No cells in the selection",
                                   parent=self.corr_window if self._corr_window_open() else self.window)
            return
        self._save("cells", segmentation.subset_labels(self.labels, ids), "Export Cells")

    def export_correlation(self):
        """Save the current correlation matrix (stage 6 format)."""
        if getattr(self, 'current_corr_matrix', None) is None:
            messagebox.showwarning("Warning", "Select at least 2 cells to compute a correlation")
            return
        method = getattr(self, 'current_method', 'pearson').lower()
        self._save("correlation", self.current_corr_matrix, "Export Correlation",
                   initialfile=f"correlation_{method}.csv")

    def generate_report(self):
        """Plain-text report of the detection settings, cells and correlations."""
        if getattr(self, 'current_corr_matrix', None) is None:
            messagebox.showwarning("Warning", "First calculate a correlation")
            return
        filename = asksaveasfilename(
            initialfile='cell_analysis_report.txt',
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All Files", "*.*")]
        )
        if not filename:
            return
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("CELL ANALYSIS REPORT\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Variability method: {self.method_name}\n")
            f.write(f"Cells: {self.detection_info}\n")
            f.write(f"Cells in stage 5 (selected): {len(self.selected_clusters)}\n")
            f.write(f"Cells correlated (stage 6): {len(self._corr_cells())}\n")
            f.write(f"Signals: {self.norm_description}\n")
            if self.events_df is not None:
                settings = self.analysis_result.settings
                method, params = settings["peak_method"], core_analysis.peak_params(settings)
                f.write(f"Peaks: {method} ({', '.join(f'{k}={v}' for k, v in params.items())}), "
                        f"{len(self._corr_df(self.events_df))} in total\n")
            f.write(f"Correlation method: {self.current_method}\n")
            f.write(f"Clustering: {correlation.LINKAGE_DESCRIPTION}\n\n")

            f.write("CELL DETAILS:\n")
            f.write("-" * 25 + "\n")
            counts = (self.events_df["cell_id"].value_counts() if self.events_df is not None
                      and len(self.events_df) else {})
            for cid in self._corr_cells():
                line = f"Cell {cid}: {len(self.cell_pix[cid])} pixels"
                if self.events_df is not None:
                    line += f", {int(counts.get(cid, 0))} peaks"
                f.write(line + "\n")

            f.write(f"\nCORRELATION MATRIX ({self.current_method}):\n")
            f.write("-" * 35 + "\n")
            f.write(self.current_corr_matrix.to_string())
            f.write("\n\n")

            f.write("CORRELATION STATISTICS:\n")
            f.write("-" * 30 + "\n")
            values = self.current_corr_matrix.values[np.triu_indices_from(self.current_corr_matrix.values, k=1)]
            f.write(f"Average correlation: {np.mean(values):.3f}\n")
            f.write(f"Maximum correlation: {np.max(values):.3f}\n")
            f.write(f"Minimum correlation: {np.min(values):.3f}\n")
            f.write(f"Standard deviation: {np.std(values):.3f}\n")
        messagebox.showinfo("Success", f"Report generated at {filename}")

    # ----------------------------------------------------------- 3D / image

    def show_3d_surface(self):
        """3D view of the variability surface."""
        if not self._require_map("The 3D view"):
            return
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)

        tab = add_tab(self.notebook, f"3D View - {self.method_name}", parent=self.window,
                      after=self.window if self.notebook is not None else None, geometry="800x600")
        self.extra_tabs = [t for t in self.extra_tabs if t.exists()] + [tab]
        window_3d = tab.body

        # Subsample so the view stays responsive (at most ~100 points per side)
        step = max(1, min(self.var_im.shape) // 100)
        Z = self.var_im[::step, ::step]
        X, Y = np.meshgrid(np.arange(Z.shape[1]), np.arange(Z.shape[0]))

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        surf = ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none', alpha=0.8)
        ax.set_xlabel('X (pixels)')
        ax.set_ylabel('Y (pixels)')
        ax.set_zlabel(f'{self.method_name}')
        ax.set_title(f'Variability Surface - {self.method_name}')
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label=self.method_name)

        control_frame = tk.Frame(window_3d)
        control_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=5)
        canvas = FigureCanvasTkAgg(fig, master=window_3d)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        tab.frame.bind("<Destroy>", lambda e: plt.close(fig) if e.widget is tab.frame else None, add="+")

        def save_3d():
            filename = asksaveasfilename(
                initialfile=f'{self.method_name.replace(" ", "_")}_3D.png',
                defaultextension=".png",
                filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"),
                           ("SVG files", "*.svg"), ("EPS files", "*.eps"),
                           ("All Files", "*.*")]
            )
            if filename:
                fig.savefig(filename, dpi=300, bbox_inches='tight')
                messagebox.showinfo("Success", f"3D image saved to {filename}")

        tk.Button(control_frame, text="Save 3D Image", command=save_3d).pack(side=tk.LEFT, padx=10)
        tk.Label(control_frame, text="Use the mouse to rotate the view").pack(side=tk.LEFT, padx=10)

    def save_image(self):
        """Save the four-panel figure."""
        if self.current_fig is None:
            return
        filename = asksaveasfilename(
            initialfile=f'{self.method_name.replace(" ", "_")}_analysis.png',
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"),
                       ("SVG files", "*.svg"), ("EPS files", "*.eps"),
                       ("All Files", "*.*")]
        )
        if filename:
            self.current_fig.savefig(filename, dpi=300, bbox_inches='tight')
            messagebox.showinfo("Success", f"Image saved to {filename}")


def show_variability_analysis(img_array, method, main_window, project=None, on_recording_attached=None,
                              notebook=None):
    """Open the cell detection view for `img_array` (the raw stack) and
    `method` (a tab of `notebook`, if given)."""
    if img_array is None or len(img_array) == 0:
        messagebox.showwarning("Warning", "No image loaded")
        return None
    return VariabilityAnalysisWindow(img_array, method, main_window, project=project,
                                     on_recording_attached=on_recording_attached, notebook=notebook)


def open_detection_window(main_window, stack=None, var_im=None, map_name=None,
                          mask=None, labels=None, source="", project=None,
                          on_recording_attached=None, restore=None, notebook=None):
    """Open the cell detection view at stage 2, 3 or 4 from loaded data
    (a tab of `notebook`, if given). `stack` is the recording when it is
    open and the same frame size."""
    return VariabilityAnalysisWindow(stack, None, main_window, var_im=var_im, map_name=map_name,
                                     mask=mask, labels=labels, source=source, project=project,
                                     on_recording_attached=on_recording_attached, restore=restore,
                                     notebook=notebook)


def get_variability_methods():
    """Names of the variability methods, in menu order."""
    return variability.method_names()
