"""Tests for the Signals & Correlation tab (stage 6) of the cell detection
view: its Cells (stage 5) / Selection (stage 6) lists, where a change only
reaches stage 6, the highlighted cell and the plot chosen in its Plot list.
They need Tk and a display (e.g. xvfb-run python -m pytest tests) and are
skipped otherwise. Run with:  python -m pytest tests"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

tk = pytest.importorskip("tkinter")
import matplotlib  # noqa: E402

matplotlib.use("TkAgg")

from neclab_core import analysis  # noqa: E402
from neclab_core.project import Project  # noqa: E402


@pytest.fixture
def root():
    try:
        r = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    r.withdraw()
    yield r
    r.destroy()


def _recording_and_cells(n_cells=5, frames=200):
    """A recording whose cells (2x2 squares, IDs 1..n) blink with
    different phases, and its label image."""
    rng = np.random.default_rng(0)
    labels = np.zeros((10, 4 * n_cells), dtype=np.int32)
    stack = np.full((frames, 10, 4 * n_cells), 100.0)
    t = np.arange(frames)
    for k in range(n_cells):
        labels[4:6, 4 * k:4 * k + 2] = k + 1
        signal = 100 + 50 * np.sin(t / 10.0 + k) + rng.normal(0, 2, frames)
        stack[:, 4:6, 4 * k:4 * k + 2] = signal[:, None, None]
    return stack, labels


def _window(root):
    from tkinter import ttk
    from variability_functions import open_detection_window
    notebook = ttk.Notebook(root)
    notebook.pack()
    stack, labels = _recording_and_cells()
    project = Project()
    win = open_detection_window(root, stack=stack, labels=labels, project=project, notebook=notebook)
    return win, project


def _pick(listbox, *indices):
    listbox.selection_clear(0, tk.END)
    for i in indices:
        listbox.selection_set(i)


def test_stage6_changes_never_reach_stage5(root):
    win, project = _window(root)
    win.selected_clusters = [1, 2, 4, 5]
    win.update_selection_list()
    win.use_selected_clusters()
    assert win._corr_window_open()

    # Cells list: the stage 5 cells; Selection list: "(all cells)" then stage 6's cells (none at first).
    sel, cells = win.corr_selection_listbox, win.corr_cells_listbox
    assert sel.get(0) == "(all cells)" and sel.size() == 1
    assert cells.size() == 4 and not any(cells.get(i).endswith("✓") for i in range(4))
    assert win.current_corr_matrix is None and project.get("correlation") is None
    signals_rec = project.get("signals")
    assert signals_rec.params["cells"] == [1, 2, 4, 5]

    win._corr_add_all()
    assert [sel.get(i) for i in range(1, sel.size())] == ["Cell 1", "Cell 2", "Cell 4", "Cell 5"]
    assert cells.size() == 4 and all(cells.get(i).endswith("✓") for i in range(4))
    assert list(win.current_corr_matrix.columns) == ["cell_1", "cell_2", "cell_4", "cell_5"]
    assert project.get("signals") is signals_rec

    # Removing a cell in the correlation tab changes stage 6 only.
    _pick(sel, 2)                          # Cell 2
    win._corr_remove_picked()
    assert [sel.get(i) for i in range(1, sel.size())] == ["Cell 1", "Cell 4", "Cell 5"]
    assert not cells.get(1).endswith("✓")
    assert sorted(win.selected_clusters) == [1, 2, 4, 5]
    assert win.selected_listbox.size() == 4
    assert project.get("signals") is signals_rec
    assert project.get("signals").params["cells"] == [1, 2, 4, 5]
    assert list(win.signals_df.columns) == ["cell_1", "cell_2", "cell_4", "cell_5"]
    assert list(project.data("correlation").columns) == ["cell_1", "cell_4", "cell_5"]
    assert project.get("correlation").params["cells"] == [1, 4, 5]
    assert project.status("correlation") == "done"

    # Clear and add back: still stage 6 only.
    win._corr_clear()
    assert sel.size() == 1 and win.current_corr_matrix is None
    assert project.get("correlation") is None
    assert project.get("signals") is signals_rec and sorted(win.selected_clusters) == [1, 2, 4, 5]
    _pick(cells, 0, 2)                     # Cells 1 and 4
    win._corr_add_picked()
    assert list(project.data("correlation").columns) == ["cell_1", "cell_4"]
    win._corr_add_all()
    assert list(project.data("correlation").columns) == ["cell_1", "cell_2", "cell_4", "cell_5"]
    assert project.get("signals") is signals_rec

    # Forward: a cell selected in the detection tab joins stage 5 (and the Cells list),
    # not stage 6; a cell deselected there leaves both.
    win.selected_clusters.append(3)
    win.update_selection_list()
    assert project.get("signals").params["cells"] == [1, 2, 3, 4, 5]
    assert cells.size() == 5 and not cells.get(2).endswith("✓")
    assert [sel.get(i) for i in range(1, sel.size())] == ["Cell 1", "Cell 2", "Cell 4", "Cell 5"]
    win.selected_clusters.remove(1)
    win.update_selection_list()
    assert [sel.get(i) for i in range(1, sel.size())] == ["Cell 2", "Cell 4", "Cell 5"]
    assert list(project.data("correlation").columns) == ["cell_2", "cell_4", "cell_5"]

    win.clear_selection()
    assert sel.size() == 1 and cells.size() == 0 and win.current_corr_matrix is None
    win.select_all_clusters()
    assert cells.size() == 5 and sel.size() == 1
    assert win.corr_fig is not None
    win._on_window_close()


def test_stage6_cells_are_restored_with_the_project(root):
    from tkinter import ttk
    from variability_functions import open_detection_window
    win, project = _window(root)
    win.select_all_clusters()
    win.use_selected_clusters()
    win._corr_add_all()
    _pick(win.corr_selection_listbox, 3)   # Cell 3
    win._corr_remove_picked()
    win._on_window_close()

    notebook = ttk.Notebook(root)
    stack, labels = _recording_and_cells()
    again = open_detection_window(root, stack=stack, labels=labels, project=project, notebook=notebook,
                                  restore={"selected": project.ui["selected_cells"]})
    assert sorted(again.selected_clusters) == [1, 2, 3, 4, 5]
    assert again._corr_cells() == [1, 2, 4, 5]
    assert list(project.data("correlation").columns) == ["cell_1", "cell_2", "cell_4", "cell_5"]
    again._on_window_close()


def test_one_plot_at_a_time_with_the_highlighted_cell(root):
    win, _project = _window(root)
    win.select_all_clusters()
    win.use_selected_clusters()
    win._corr_add_all()
    win.corr_labels_var.set(True)
    win._on_corr_series_option()

    for kind in ("Time series", "Correlation matrix", "Distribution of correlations", "Dendrogram"):
        win.corr_plot_var.set(kind)
        win._on_corr_plot_kind()
        axes = [ax for ax in win.corr_fig.axes if ax.get_label() != '<colorbar>']
        assert len(axes) == 1, kind
        assert axes[0].get_title()

    # Highlight cell 3 (row 3 of the Selection list: after "(all cells)").
    _pick(win.corr_selection_listbox, 3)
    win._on_corr_highlight()
    assert win.corr_highlight == 3
    win.corr_plot_var.set("Time series")
    win._on_corr_plot_kind()
    ax = win.corr_fig.axes[0]
    widths = {line.get_label(): line.get_linewidth() for line in ax.get_lines()}
    assert widths["Cell 3"] > widths["Cell 1"]
    win.corr_plot_var.set("Dendrogram")
    win._on_corr_plot_kind()
    red = [t.get_text() for t in win.corr_fig.axes[0].get_xticklabels() if t.get_color() == 'crimson']
    assert red == ["Cell 3"]

    # The highlight goes when the cell leaves the selection; the plot kind stays when reopened.
    win.selected_clusters.remove(3)
    win.update_selection_list()
    assert win.corr_highlight is None
    win.use_selected_clusters()
    assert win.corr_plot_var.get() == "Dendrogram"
    win._on_window_close()


def test_stage5_settings_come_from_outside(root):
    """The tab has no normalization / peak controls: settings applied from
    the Cell Signals tab (apply_settings) are used and shown."""
    win, project = _window(root)
    win.select_all_clusters()
    win.use_selected_clusters()
    win._corr_add_all()
    assert not hasattr(win, "norm_method_var") and not hasattr(win, "peak_method_var")
    win.apply_settings({**analysis.DEFAULT_SETTINGS, "peak_method": "Peak Caller"})
    assert win.events_df is not None
    assert "peaks (Peak Caller)" in win.corr_info_label.cget("text")
    assert "peak" in win.corr_selection_listbox.get(1)
    assert project.get("signals").params["peak_method"] == "Peak Caller"
    win._on_window_close()


def test_stacked_time_series_on_a_shared_scale(root):
    win, _project = _window(root)
    win.select_all_clusters()
    win.use_selected_clusters()
    win._corr_add_all()
    win.corr_plot_var.set("Time series")
    win._on_corr_plot_kind()
    win.corr_labels_var.set(True)
    win._on_corr_series_option()

    ax = win.corr_fig.axes[0]
    lines = [line for line in ax.get_lines() if line.get_label().startswith("Cell ")]
    assert [line.get_label() for line in lines] == [f"Cell {i}" for i in range(1, 6)]
    n = len(lines)
    ranges = []
    for i, line in enumerate(lines):          # row i (from the top) is [n-1-i, n-i], not touching the next
        y = np.asarray(line.get_ydata(), dtype=float)
        assert n - 1 - i < y.min() and y.max() < n - i
        ranges.append(y.max() - y.min())
    # Shared scale: the plotted ranges keep the signals' own proportions.
    data = win.norm_df.to_numpy(dtype=float)
    own = data.max(axis=0) - data.min(axis=0)
    np.testing.assert_allclose(np.array(ranges) / max(ranges), own / own.max(), rtol=1e-6)
    assert [t.get_text() for t in ax.get_yticklabels()] == [f"Cell {i}" for i in range(1, 6)]
    assert ax.get_title()

    # Labels off: only the signals and the frame numbers.
    win.corr_labels_var.set(False)
    win._on_corr_series_option()
    ax = win.corr_fig.axes[0]
    assert ax.get_title() == "" and ax.get_xlabel() == "" and ax.get_ylabel() == ""
    assert len(ax.get_yticks()) == 0 and len(ax.get_xticks()) > 0
    assert ax.get_legend() is None

    # Options of the time series only; kept when the tab is reopened.
    win.corr_plot_var.set("Dendrogram")
    win._on_corr_plot_kind()
    assert all(str(c.cget("state")) == "disabled" for c in win._corr_series_options)
    win.use_selected_clusters()
    assert win.corr_stack_var.get() and not win.corr_labels_var.get()
    win._on_window_close()


def test_time_series_starts_stacked_without_labels(root):
    win, _project = _window(root)
    win.select_all_clusters()
    win.use_selected_clusters()
    assert win.corr_stack_var.get() and not win.corr_labels_var.get()
    win._corr_add_all()
    ax = win.corr_fig.axes[0]
    assert ax.get_title() == "" and len(ax.get_yticks()) == 0
    win._on_window_close()


def test_stage_tabs_are_labelled_and_in_stage_order(root):
    from tkinter import ttk
    from ui_tabs import add_tab, register_stage_tab
    notebook = ttk.Notebook(root)
    first = tk.Frame(notebook)
    notebook.add(first, text="Image Processing")
    register_stage_tab(notebook, first, "Image Processing", (0, 1))
    add_tab(notebook, "Histogram")                       # not a stage: after the stage tabs
    corr = add_tab(notebook, "Signals & Correlation", stages=6)
    detection = add_tab(notebook, "Cell Detection", stages=(2, 4))
    view3d = add_tab(notebook, "3D View", after=detection.frame)   # stays next to its stage tab
    add_tab(notebook, "Cell Signals", stages=5)
    names = [notebook.tab(t, "text").strip() for t in notebook.tabs()]
    assert names == ["Stages 0–1 · Image Processing", "Stages 2–4 · Cell Detection", "3D View",
                     "Stage 5 · Cell Signals", "Stage 6 · Signals & Correlation", "Histogram"]
    corr.set_title("Signals & Correlation - Std")
    assert notebook.tab(corr.frame, "text").strip() == "Stage 6 · Signals & Correlation - Std"
    detection.close()                    # (closes its 3D views too)
    view3d.close()
    add_tab(notebook, "Cell Detection 2", stages=(2, 4))
    names = [notebook.tab(t, "text").strip() for t in notebook.tabs()]
    assert names[:2] == ["Stages 0–1 · Image Processing", "Stages 2–4 · Cell Detection 2"]


def test_an_open_stage_tab_is_reused(root):
    """Opening a stage that already has a tab shows that tab instead of a new one."""
    win, project = _window(root)
    win.select_all_clusters()
    win.use_selected_clusters()
    frame = win.corr_tab.frame
    win.use_selected_clusters()
    assert win.corr_tab.frame is frame and frame.winfo_exists()
    titles = [win.notebook.tab(t, "text") for t in win.notebook.tabs()]
    assert sum("Signals & Correlation" in t for t in titles) == 1

    # The cell detection tab takes another variability method instead of a new tab being opened.
    win.use_method(1)
    assert project.get("features").params["method"] == win.method_name
    assert win.tab.exists() and win.cell_pix          # the cells found before are kept
    win._on_window_close()
