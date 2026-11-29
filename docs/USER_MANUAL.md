# User Manual — NecLab

Complete user manual for NecLab, the microscopy image analysis and data visualization tool developed at the LansBiodyt laboratory, Facultad de Ciencias, UNAM.

For installation instructions, see the [README](../README.md). This manual assumes the application is already installed and running (`python interface3.py`, or the precompiled executable).

> 🇲🇽 Versión en español: [MANUAL_USUARIO.md](MANUAL_USUARIO.md)

---

## Table of contents

1. [Application overview](#1-application-overview)
2. [Menu bar](#2-menu-bar)
3. [Tab: Image Processing](#3-tab-image-processing)
4. [Variability analysis and cell detection](#4-variability-analysis-and-cell-detection)
5. [Tab: Cell Signals (stage 5, one cell at a time)](#5-tab-cell-signals-stage-5-one-cell-at-a-time)
6. [Tab: Multiple Files](#6-tab-multiple-files)
7. [Tab: Dendrogram](#7-tab-dendrogram)
8. [Tab: Time Series](#8-tab-time-series)
9. [Loading a precomputed correlation matrix](#9-loading-a-precomputed-correlation-matrix)
10. [Keyboard shortcuts](#10-keyboard-shortcuts)
11. [Automatic updates](#11-automatic-updates)
12. [Method glossary](#12-method-glossary)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Application overview

NecLab has two main workflows, organized as tabs inside a single window:

- **Image processing**: load an OME-TIFF stack, adjust its display, and analyze the temporal variability of each pixel to detect and segment cells as spatial clusters.
- **Data visualization and analysis**: load numeric series (a single `.npy`/`.csv` file, or several Excel files at once) to detect peaks, smooth signals, normalize, compute correlations, and build dendrograms.

Both workflows share the same main window, which has a menu bar at the top and a tabbed `Notebook` below it. The Image Processing tab is there from startup; every other view opens as another tab of the same window, never as a separate window: Cell Detection, Signals & Correlation, Cell Signals, 3D View, Correlation Matrix, Histogram, Binarization, Multiple Files, Dendrogram and Time Series. The tabs of the pipeline stages say which stages they hold ("Stages 0–1 · Image Processing", "Stages 2–4 · Cell Detection", "Stage 5 · Cell Signals", "Stage 6 · Signals & Correlation", "Stage 6 · Correlation Matrix") and are kept in stage order, from the lowest stage on the left to the highest on the right; the other tabs come after them (a 3D View stays next to the Cell Detection tab it came from). A tab opened this way has a thin bar at the top with its own menus (if any) on the left and a **✕ Close Tab** button on the right. The application's UI is entirely in English.

---

## 2. Menu bar

### File

| Item | Action |
|---|---|
| **New Project** / **Open Project...** / **Save Project** (`Ctrl+S`) / **Save Project As...** | Start, open or save a project: the whole analysis of one recording, every stage with its settings, saved in a `.neclab` folder. See [section 4.9](#49-projects). |
| **Show Pipeline Sidebar** | Shows or hides the pipeline sidebar on the left: each stage's status (not run, done, loaded, out of date, missing), its details, a button to open or run it, and saving or loading a single stage. See [section 4.10](#410-the-pipeline-sidebar). |
| **Open Recording (OME-TIFF / TIFF / NPY)...** (`Ctrl+O`) | Loads a recording (an image stack of frames × height × width) from an OME-TIFF, a plain TIFF or a NumPy `.npy` file, switches to the "Image Processing" tab, and enables the Image menu and the Variability Analysis drop-down of that tab. Files that aren't a recording (e.g. a single 2D image) are rejected with an explanation. |
| **Open Pipeline Stage** | Starts the analysis at a later stage from a file saved earlier (or made by another program). See [section 4.8](#48-starting-from-a-saved-stage). |
| **Load Correlation Matrix** | Loads an already-computed correlation matrix (CSV/XLSX, must be square) and displays it as a dendrogram + heatmap. See [section 9](#9-loading-a-precomputed-correlation-matrix). |
| **Open Data Files (.npy / .xls / .csv)** | Starts the "Multiple Files" workflow, outside the project's pipeline: pick several files and the sheets to load from each. See [section 6](#6-tab-multiple-files). To load signals as stage 5 of the project instead, use **Open Pipeline Stage → 5 · Signals**. |
| **Exit** | Closes the application (asks for confirmation, or to save unsaved project changes). |

### Image

Disabled until an OME-TIFF image is loaded.

| Item | Action |
|---|---|
| **Auto Contrast** | Turns display-only auto contrast on/off (a check mark shows when it's on). Each frame is rescaled only as it is shown; the analysis always uses the raw data. |
| **Histogram** | Shows a histogram of per-pixel variance across the whole stack, in the "Histogram" tab. |
| **Binarize** | Opens the "Binarization" tab: the variance image binarized at a threshold you can change. |
| **Restore Original** | Turns off every display adjustment (brightness, contrast, auto contrast, threshold) and shows the image exactly as loaded. |

> **Display vs. analysis:** brightness, contrast, auto contrast and the threshold preview only change what is shown on screen. They never modify the loaded data, so the variability analysis and the exported signals are always computed from the raw image.

### Variability Analysis (in the Image Processing tab)

Not in the menu bar: it is a **Variability Analysis ▾** drop-down in the bar at the top of the "Stages 0–1 · Image Processing" tab, disabled until a recording is loaded. It lists the 7 variability methods (see [section 4](#4-variability-analysis-and-cell-detection)). Choosing one opens the "Cell Detection — &lt;method&gt;" tab for that method or, if that tab is already open, opens it and computes the new method's map in it (the cells found before are kept; run a Clustering method again to detect them on the new map).

> **One tab per stage:** a stage that already has a tab is never opened twice: its tab is brought to the front instead. Opening a map, mask or cells file (File → Open Pipeline Stage) while a Cell Detection tab is open loads it into that tab; Signals & Correlation and the project's Correlation Matrix work the same way.

### Visualization

| Item | Action |
|---|---|
| **Cell Signals (stage 5)** | Opens the "Cell Signals" tab (section 5): every cell of stage 5, each on its own with its peaks. |
| **Dendrogram** | Opens/activates the "Dendrogram" tab (section 7) for the data in the Multiple Files tab. |
| **Time Series** | Opens the "Time Series" tab (section 8) for the data in the Multiple Files tab. |

> **Note:** Dendrogram and Time Series are disabled until there is data in the Multiple Files tab: open it with `File → Open Data Files`. "Load Correlation Matrix" alone doesn't enable them.

### Help

| Item | Action |
|---|---|
| **Check for Updates** | Compares the local version against the latest commit on `main` on GitHub and offers to update the application's `.py` files. See [section 11](#11-automatic-updates). |
| **About NecLab** | Shows a dialog with the application name, repository, and contact email (sergio.cruz@ciencias.unam.mx). |

---

## 3. Tab: Image Processing

Visible from startup. Made up of an image panel (left) and a controls panel (right):

**NAVIGATION**
- **Frame**: slider to move through the frames/slices of the loaded stack. Shows "Frame: n / N".

**IMAGE ADJUSTMENTS**
- **Brightness** and **Contrast**: sliders from -100 to 100.
- **Auto Contrast: Off / On**: toggles display-only auto contrast (same as the Image menu item).
- **Reset Adjustments**: returns brightness/contrast to their defaults and turns auto contrast off.

**PROCESSING**
- **Threshold**: "Apply" checkbox to enable a binarization preview, plus a 0–255 threshold slider. The threshold applies to the displayed (8-bit) image; images with more than 8 bits are mapped to 0–255 from the stack's minimum to its maximum for display.

**INFORMATION**
- Read-only panel showing the dimensions, frame count, and data type of the loaded image.

### Typical workflow

1. `File → Open OME-TIFF` (or `Ctrl+O`) and select the file.
2. Scroll through frames with the "Frame" control to inspect the stack.
3. Adjust brightness/contrast, or turn on "Auto Contrast", to aid visual inspection (display only: the data used for analysis is not changed).
4. Optionally apply a threshold from the Image menu or the Processing panel.
5. Use the **Variability Analysis ▾** drop-down at the top of the Image Processing tab to start cell detection.

---

## 4. Variability analysis and cell detection

Choosing a method from the **Variability Analysis ▾** drop-down of the Image Processing tab opens a tab (or, if it is already open, shows it with the new method's map), "Cell Detection — &lt;method&gt;", with its own menus (Data, Clustering, Selection, Visualization, Export) in the bar at the top of the tab. Its **✕ Close Tab** button also closes the Signals & Correlation and 3D View tabs opened from it.

### 4.1 Available variability methods

| # | Method | Description | Default threshold |
|---|---|---|---|
| 1 | Range | Max − min per pixel over time | 100 |
| 2 | Population Variance | `np.var` with `ddof=0` | 120 |
| 3 | Sample Variance | `np.var` with `ddof=1` | 200 |
| 4 | Population Standard Deviation | `ddof=0` | 12 |
| 5 | Sample Standard Deviation | `ddof=1` | 5 |
| 6 | Coefficient of Variation | `std(ddof=1) / mean × 100` | 5 |
| 7 | Interquartile Range (IQR) | Q3 − Q1 | 20 |

### 4.2 Cell detection tab controls

- **Threshold**: binarization threshold for the variability image; starts at the chosen method's default (for a loaded map that isn't one of the 7 methods, at the map's 95th percentile). Not used while a loaded mask is in use.
- **Min Size** / **Max Size** (1–500 / 1–1000): minimum and maximum cluster size (in pixels) to keep.

### 4.3 Data menu

| Item | Action |
|---|---|
| **Attach Recording...** | Loads the recording that the map / mask / cells belong to (its frames must be the same size). Needed for the signals and the correlation analysis. If there is no variability map yet, it offers to compute one. |
| **Load Variability Map...** | Uses a saved map (stage 2) instead of the computed one. |
| **Load Mask...** | Uses a saved candidate-pixel mask (stage 3): the Clustering items then start from that mask instead of thresholding. |
| **Load Cells...** | Uses saved cells (stage 4): a label image saved with **Export → Save Cells**, ImageJ ROIs (`.roi`, or the `RoiSet.zip` saved by the ROI Manager; cell *n* is the *n*-th ROI), or a coordinates `.txt` file from older versions. ROI and `.txt` files need the image size, so attach the recording or load a map first. |
| **Stop Using Loaded Mask** | Goes back to thresholding the variability map. |

Every file is checked when it is loaded (size, contents, and that it matches what is already loaded); a file that can't be used is rejected with a message explaining why.

### 4.4 Clustering menu

| Item | Action |
|---|---|
| **Process Cluster (Basic)** | Binarizes the sharpened variability image with the threshold, finds connected regions, and keeps those between Min Size and Max Size. |
| **Process Cluster (Advanced)** | Same as basic, but regions larger than Max Size are split around the local maxima (peaks) of the variability image instead of being discarded. |
| **Decompose Large Clusters (KMeans)** | Same as basic, but regions larger than Max Size are split with KMeans (position + variability); parts smaller than Min Size are discarded. |

Each item runs a complete detection with the current Threshold / Min Size / Max Size (or from the loaded mask) and replaces the previous cells (and clears the selection). Advanced and KMeans need a variability map.

**Cell IDs:** every detected cell gets a permanent ID (1, 2, 3, ... in reading order of each cell's top-left pixel: top to bottom, then left to right). The same settings on the same image always give the same IDs, and these IDs are used everywhere: the plot labels, the selection list, the exported signals (`cell_<id>` columns) and the saved cells.

### 4.5 Selecting clusters

- Click cells in the plot to select them (they highlight in red, with their ID).
- **Region Selection**: hold the right mouse button and drag over the plot to add/remove several clusters at once inside a rectangle; use the Add/Remove toggle to pick the mode.
- **Selection** menu: `Select All`, `Clear Selection`.
- The list of selected clusters appears in the side panel, each with a "Remove" button.
- **Stages 5–6 follow the selection.** When the recording is loaded, every change to the selection (Select All, a click, a rectangle, Remove or Clear) right away:
  - extracts the signals of the selected cells, normalizes them and detects their peaks, and records all three as stage 5 (*Signals & events*): the raw signals, the normalized signals and the events. The normalization and peak method are the last ones applied in the correlation analysis (or the project's). By default there is no normalization and no peak detection; the normalized signals are then the raw ones as they are. Peaks are only detected again for cells that are new to the selection, as long as the settings don't change;
  - computes their correlation and records it as stage 6 (*Correlation*), with the last correlation method chosen (Pearson by default). With a single cell there is no correlation, so stage 6 is cleared.

  The pipeline sidebar shows both as *done*, and an open correlation analysis is redrawn for the new selection. Clearing the selection clears stages 5–6. Stages that are already up to date are left as they are (e.g. when a project is reopened). Without the recording, attach it with **Data → Attach Recording...** and stages 5–6 of the cells already selected are computed then.

### 4.6 3D visualization

**Visualization → 3D View** menu (in the cell detection tab): opens a "3D View" tab with a 3D surface (matplotlib) of the variability image, which can be rotated with the mouse.

### 4.7 Export

**Export** menu:
- **Save Image**: exports the current analysis image.
- **Save Variability Map...**: saves the map (stage 2) as `.npz` (keeps the method name), `.npy` or 32-bit `.tif`.
- **Save Mask...**: saves the candidate-pixel mask of the last detection (stage 3) as `.tif` (0/255) or `.npy`.
- **Save Signals (CSV / XLSX / NPY)...**: exports the signal of each selected cell (the mean of its pixels in every frame), in the NecLab signals format:
  - `.csv` / `.xlsx`: a header row `frame, cell_<id>, cell_<id>, ...` and one row per frame.
  - `.npy`: a `(frames, 1 + cells)` array whose first column is the frame number (0, 1, 2, ...), followed by the cells in ID order. A `.npy` can't store the cell IDs; use `.csv`/`.xlsx` to keep them.

  These files can be opened directly with `File → Open Data Files`: the frame column is recognised and not shown as a data column.
- **Save Cells (Label Image)...**: saves the cells as a label image (`.tif` or `.npy`: an image the size of one frame where each pixel holds the ID of its cell, 0 = background) plus a table with the same name and a `.csv` extension (`cell_id, n_pixels, centroid_row, centroid_col`). If cells are selected, it asks whether to save only those. Load it back later with **Data → Load Cells...**.
- **Use Selected (Correlations)**: opens the "Signals & Correlation — &lt;method&gt;" tab (stage 6), right next to the cell detection tab (opening it again replaces it). Its side panel has:
  - **CELLS (STAGE 5)**: the cells of stage 5, i.e. the cells selected in the cell detection tab (✓ = also in this tab's selection). Pick one or more (Ctrl/Shift-click) and click **Add ↓**, or double-click a cell, to add them back to the selection. **Add All** adds every stage 5 cell; **Remove** takes out the cell picked in the Selection list (or, if none is picked there, the cells picked in this list); **Clear** empties the selection. To have more cells here, select them in the cell detection tab.
  - **SELECTION (STAGE 6)**: the cells whose correlation is computed, each with its number of peaks, under a summary (cells, frames, normalization, peaks, correlation type). It starts empty: add the stage 5 cells to correlate with the Cells list above. **Adding or removing cells here only changes stage 6**: the cell detection tab's selection and stage 5 (the Cell Signals tab) are not touched, since a stage never changes the stages before it. The other way round, a change in the cell detection tab does reach this tab: a cell deselected there leaves both lists, and a newly selected cell appears in the Cells list (ready to be added). The cells added here are kept with the project. Click a cell to highlight it in the plot: a bold line with its peaks in the time series (the other cells fade), its row and column framed in the correlation matrix, its correlations with the other cells overlaid on the distribution, and its label in red in the dendrogram. **(all cells)** removes the highlight. Delete or Backspace removes the picked cell from this selection.
  - **CORRELATION (STAGE 6)**: **Type** Pearson, Kendall or Spearman. Choosing one (even the current one again) recomputes the correlation and records it as stage 6; it is also the type used when the selection changes.
  - **PLOT**: the plot shown, one at a time: **Time series** (the normalized signals of the selection, with their peaks), **Correlation matrix**, **Distribution of correlations** (a histogram of the correlation of every pair of cells) or **Dendrogram** (Ward linkage on the distance 1 − |r|, like every other dendrogram in NecLab). The plot chosen is kept when the tab is reopened. Two options under the list apply to the time series only (greyed out for the other plots), and are also kept:
    - **Stack signals (one row per cell)** (on by default): each cell in its own row instead of all on one axis, with the cell names on the left. All rows share one scale: each signal starts at its own lowest value, and the cell with the largest range fills 80% of a row, so rows never touch and peak sizes can be compared between cells. A scale bar in the bottom-right corner gives the size of a round amount, in the signals' units.
    - **Show labels** (off by default): the title, the axis labels and the legend (or, stacked, the cell names and the scale bar). Untick it for a clean plot with only the signals and the frame numbers.
  - **Open Cell Signals (stage 5)**: the normalization and the peaks are not set in this tab but in the Cell Signals tab (section 5); this tab always shows the signals as stage 5 last computed them.

  The tab's **View** menu has **Show peaks** and **Show lowest points** (the points used for the lowest-points baseline) for the time series. Its **Save** menu has **Save Plot...** (the plot shown), **Export Time Series...** (the raw signals of this tab's selection, same format as Save Signals), **Export Normalized Signals...** (stage 5, this tab's selection), **Export Events...** (the detected peaks of this tab's selection, stage 5), **Export Correlation...** (the current matrix, which can be reopened as stage 6), **Export Cells...** (this tab's selection as a label image) and **Generate Report...** (a text report with the settings, the cells with their peaks and the correlation statistics).

  **The correlation is only recomputed when the selection changes, or when a correlation type is chosen**: applying another normalization or peak method in the Cell Signals tab updates stage 5 but leaves the correlation as it was. If the normalized signals changed, the summary says so in orange and stage 6 shows *out of date* in the sidebar until the selection changes or a type is chosen; if only the peaks changed, the correlation still holds and stays *done*. Opening the tab shows the existing correlation without recomputing it.

Signals and the correlation analysis need the recording; without it they say so and point to **Data → Attach Recording...**.

### 4.8 Starting from a saved stage

The analysis is a chain of stages, and each one can be started from a file instead of being recomputed: save a stage's result once, and later (or on another computer) open it and continue from there. **File → Open Pipeline Stage** lists the stages that can be opened:

| Stage | What it holds | Files | Opens in |
|---|---|---|---|
| 0 · Recording | The image stack | `.ome.tif`, `.tif`, `.npy` (`File → Open Recording`) | Image Processing tab |
| 2 · Variability Map | Per-pixel variability | `.npz` (one or more named maps), `.npy`, `.tif` | Cell detection tab |
| 3 · Candidate Mask | Pixels that may belong to cells | `.tif`/`.npy` with only two values (0/1 or 0/255) | Cell detection tab |
| 4 · Cells | Label image (permanent IDs) | `.tif`/`.npy` label image, ImageJ `.roi`/`.zip`, older `.txt` | Cell detection tab |
| 5 · Signals (raw or normalized) | One column per cell, one row per frame | `.csv`, `.xlsx`, `.npy` | Cell Signals tab (section 5) |
| 6 · Correlation Matrix | Square matrix | `.csv`, `.xlsx` | Correlation view (section 9) |

- Stages 2, 3 and 4 share one menu item, **2-4 · Map, Mask or Cells**, because they all open in the cell detection tab. NecLab looks at the file and suggests the stage: `.npz` is a map; `.roi`/`.zip`/`.txt` are cells; an image with fractional or negative values is a map; a true/false image is a mask; an image with a `.csv` cell table of the same name next to it is cells. Images that could be two things (only two values: a mask or a label image with one cell; whole numbers: a label image or a map saved as integers) get a best guess. You always confirm, or pick another stage, before the file is opened.
- If a recording is open and the file's images are the same size, the recording is attached automatically. If the sizes differ, you are asked whether to continue without it.
- Whatever is missing switches off only the features that need it: e.g. starting from a mask without a recording, Basic detection works, Advanced/KMeans ask for a variability map, and signals ask for the recording.
- Signals tables from other programs are accepted: a header row is optional, and a first column named `frame`/`time`/`time_s` or holding 0, 1, 2, … is treated as time rather than as a cell. Sheets with fewer than 2 rows or no numbers are rejected with the reason.

### 4.9 Projects

A **project** keeps the whole analysis of one recording: the recording itself (referenced, not copied), and every stage you computed or loaded, with the settings used. Everything you do is recorded in the current project automatically: opening a recording, computing or loading a map or a mask, detecting or loading cells, selecting cells, extracting their signals and computing a correlation. The window title shows the project's name, with a `*` when there are unsaved changes.

- **File → Save Project** (`Ctrl+S`) saves it as a folder named `<name>.neclab`; **Save Project As...** saves a copy under another name. NecLab asks to save unsaved changes before closing, starting a new project or opening another one.
- **File → Open Project...** (choose the `.neclab` folder) restores the recording in the Image Processing tab and the cell detection tab with the cells, the selection, the threshold and the sizes used.
- **The recording isn't copied** into the project. The project remembers where it is (also relative to the project folder, so moving both together keeps working) and a quick checksum of it. If it can't be found, NecLab offers to locate it; the other stages open anyway. If the file has changed, the stages computed from it are marked out of date.

Contents of a project folder (only the stages that have data):

| Folder | Files |
|---|---|
| `manifest.json` | List of stages, their status and settings |
| `s0_raw/` | `stage.json`: where the recording is, its size and checksum |
| `s2_features/` | `maps.npz` |
| `s3_mask/` | `mask.tif` |
| `s4_cells/` | `cells.tif` (label image) + `cells.csv` (cell table) |
| `s5_signals/` | `signals_raw.csv`, `signals_norm.csv`, `events.csv` (when peaks were detected) |
| `s6_correlation/` | `correlation.csv` |

The files are the same formats as the Export menu, so they can be opened in Excel, ImageJ or Python, or with **File → Open Pipeline Stage**.

Projects saved by earlier versions, which kept the normalized signals and events apart as stage 6 (`s6_analysis/`) and the correlation as stage 7 (`s7_correlation/`), open normally: their normalized signals and events join stage 5 (or are left out, with a message, if they were out of date). A stage 6 folder saved on its own by an earlier version can be loaded with **Load Stage...** once the signals are loaded.

> The Multiple Files tab (comparing several recordings' signals) isn't part of a project; its files are opened and saved from that tab as before.

### 4.10 The pipeline sidebar

The panel on the left of the main window shows the current project and its 7 stages, and is the quickest way to move through the analysis. Hide it with its **Hide** button and show it again with **File → Show Pipeline Sidebar**; drag its right edge to resize it.

![Pipeline sidebar](images/pipeline_sidebar.png)

The top shows the project's name (`*` = unsaved changes) and where it is saved. Each stage's status is shown in color:

| Status | Meaning |
|---|---|
| not run | No data for this stage yet (gray). Stage 6 (Correlation) is shown in green while still "not run" once stage 5's signals are there: it is ready, and runs as soon as cells are added to the Selection of the Signals & Correlation tab |
| done | Computed in NecLab and up to date |
| loaded | Loaded from a file and up to date |
| out of date | Something it was computed from has changed since (e.g. you detected cells again after extracting signals, or opened a different recording): recompute it |
| missing | Its data couldn't be loaded (e.g. the recording wasn't found); the reason is shown in the details |

Click a stage to see its details: what it holds, where it came from, when it was updated, the settings used, and, for a stage not run yet, what it needs. The blue button below does the next sensible thing for that stage (double-clicking the stage does the same):

| Stage | Button |
|---|---|
| 0 · Recording | **Open Recording...**, **Show Recording** (Image Processing tab), or **Locate Recording...** when it is missing |
| 1 · Preprocessing | Not available yet |
| 2 · Variability map | **Compute Variability Map...** (asks which measure) when there's a recording; otherwise **Open Variability Map...** |
| 2–4 (with data) | **Open / Show Cell Detection Tab** |
| 3 · Candidate mask, 4 · Cells | **Open Candidate Mask... / Open Cells...** when there's nothing yet |
| 5 with data | **Open Cell Signals**: every cell on its own, with its peaks (section 5) |
| 5 with no data yet, with cells and the recording; 6 with cells and the recording | **Open Signals & Correlation**: the correlation analysis of the selected cells (asks to use all cells if none are selected) |
| 6 with data only | **View Correlation Matrix** (matrix + dendrogram) |
| 5–6 with nothing yet | **Open Signals File... / Open Correlation Matrix...** |

The buttons underneath:
- **Save Stage...** saves just that stage to a new folder (its files plus a `stage.json` with its settings).
- **Load Stage...** loads a stage saved that way, or one stage from another project folder, into the current project. It is checked against what is loaded (e.g. the cells must be the same size as the recording) and replaces that stage.
- **Clear Stage** removes the stage from the project.
- **Save Project** is the same as File → Save Project.

---

## 5. Tab: Cell Signals (stage 5, one cell at a time)

The list of every cell in stage 5 and, for the cell chosen in it, its signal on its own with the peaks found. It is the pipeline's view of stage 5 (it replaces both the old Data Visualization tab and viewing stage 5 in the Multiple Files tab). Open it with:

- the pipeline sidebar's **Open Cell Signals** (stage 5 selected),
- **Visualization → Cell Signals (stage 5)**,
- the **Open Cell Signals (stage 5)** button in the Signals & Correlation tab,
- **File → Open Pipeline Stage → 5 · Signals**, which loads a signals table as stage 5 of the project and opens this tab.

It always shows the project's current stage 5: when you select other cells in the cell detection tab, apply another normalization or peak method, or open a project, it updates by itself and keeps the same cell selected if it is still there.

### 5.1 Side panel

- **CELLS (STAGE 5)**: how many cells and frames, the normalization and how many peaks were found (and in how many cells), then the list of cells, each with its number of peaks. Click a cell, or move with the ↑/↓ keys, to show it.
- **SIGNAL PROCESSING (STAGE 5)**: how the signals are normalized before the peaks and the correlation are computed (see [section 12](#normalization-methods-correlation-analysis-window)). The default is *None*, the raw mean intensities. The normalized signals are recorded in stage 5 of the project next to the raw ones, and the settings are restored when the project is reopened.
    - **Lowest points** (2–50, default 6): how many of each signal's genuine lowest points build its baseline, a line through them. Used by *Divide by lowest-points baseline*, *Subtract lowest-points baseline* and *Smoothing*.
    - **Divide by lowest-points baseline**: each signal divided by that baseline, so its lowest points lie on a horizontal line at 1 and every value reads as "times the baseline" (the Convex Envelope normalization of earlier NecLab versions). If a signal's baseline reaches zero or below (e.g. data already normalized to 0–1), dividing would blow up: NecLab says which cell and shows the raw signals instead.
    - **Subtract lowest-points baseline** (checkbox, combines with any Normalization): after the chosen normalization, the lowest-points baseline of the *normalized* signal is subtracted, so its lowest points lie on a horizontal line at 0 and every value reads as "above the baseline", in that normalization's units (e.g. *ΔF/F0* + subtract = ΔF/F0 above a baseline that follows slow drifts; *None* + subtract = raw intensity above the baseline). With no division, it works for any signal, including ones near or below zero.
    - **Smoothing**: subtracts that baseline and adds the signal's lowest level back (the lowest points end up on a horizontal line at that level instead of 0, otherwise the same result as the checkbox above). Skipped when *Subtract lowest-points baseline* is ticked, and with *Divide by lowest-points baseline* alone, since either already removes the same baseline.
- **PEAK FINDER**: the 7 peak-detection methods (see the [glossary](#12-method-glossary)). Choosing one asks for its parameters (pre-filled with the last values used) and detects the peaks of every cell right away; **Parameters...** changes them. The peaks are found on the processed signals, i.e. after the normalization (on the raw signals when Normalization is *None*), and recorded as the stage 5 events: a table with one row per peak (`cell_id, frame, value`), saved with the project. The method and its parameters are restored when the project is reopened. Choose *None* to stop detecting peaks.
    - *Peak Caller*'s Rise % and Fall % are percentages of the signal's own value at the peak, so on signals near zero (*ΔF/F0*, *Detrend + scale to 0–1*, *Subtract lowest-points baseline*) tiny fluctuations pass the threshold; use it on raw or divided signals, or raise the percentages.
- **Apply**: recomputes stage 5 for every cell with these settings.

The settings are those of stage 5, and the only place to change them: when the cells come from a cell detection tab, applying them recomputes that tab's stage 5 (its Signals & Correlation tab follows), and they are used for the cells selected from then on. For signals loaded from a file, NecLab recomputes stage 5 from them itself. Either way, if the normalized signals changed, the correlation (stage 6) is out of date until it is recomputed (change the selection or choose a correlation type).

### 5.2 Plot area

Two plots that share the frame axis (zooming one zooms both; the toolbar underneath zooms, pans and saves):

1. **Raw signal**: the cell's mean intensity, with its peaks (red) and, when the lowest-points baseline is taken on the raw signal (no other normalization, or "Divide by lowest-points baseline"), that baseline (dashed orange) and the lowest points it goes through.
2. **Processed signal**: the signal as normalized, the one the peaks are detected on, with the same peaks and the lowest points used (purple). With no normalization it is the raw signal again.

### 5.3 Tab's local menu

- **View**: `Show peaks`, `Show lowest points & baseline`, `Previous Cell` / `Next Cell`.
- **Save**: `Save Plot of This Cell...` (PNG, PDF, SVG, TIFF), `Save This Cell's Peaks...` (frame, raw value and processed value of each peak, CSV/XLSX), `Export All Events...` (the stage 5 events table: one row per peak of every cell) and `Export Normalized Signals...`.

---

## 6. Tab: Multiple Files

Created the first time you use `File → Open Multiple Files (.xls)`. Lets you load and compare several sheets from one or more Excel files at once.

### 6.1 Loading files

1. `File → Open Multiple Files (.xls)`.
2. Select one or more Excel files in the dialog.
3. For each file, a "Select Sheets to Load" dialog appears with a checkbox per sheet (plus "Select All"/"Deselect All").
4. Sheets are read **without a header row** (columns are identified only by position: Column 1, Column 2, ...). Only columns present in **every** loaded sheet are shown.
5. Loading runs in a background thread with a progress window; wait for it to close before interacting with the tab.

### 6.2 Tab's local menu

- **Processing**
  - `Show Data Names` (default off): shows/hides per-sheet x-axis labels on both plots.
  - `Smoothing` (default **on**): applies convex-envelope smoothing to both the line plot and the heatmap.
  - `Smoothing Points...`: opens a dialog with a spinbox (2–50, default 2) for the smoothing point count.
  - `Shared Color Scale (heatmap)` (default off): uses one shared color scale across every sheet instead of auto-scaling each sheet independently.
  - **Normalization** (choose one):
    | Mode | Description |
    |---|---|
    | By Column (minimum of that column in each sheet) | divides by that column's own minimum, per sheet (default) |
    | By Sheet (minimum of the entire sheet) | divides by the minimum across the whole sheet |
    | By Column Across All Sheets (shared minimum) | divides by that column's minimum pooled across every loaded sheet |
    | Global (minimum of all columns and sheets) | divides by the minimum of the entire loaded dataset |
    | None (data already normalized) | values used as loaded, e.g. for signals saved with **Export Normalized** (stage 5) |

    A column (or sheet) whose minimum is 0 isn't divided, instead of producing infinite values. The line plot, the heatmap and `Save Smoothed Data` all use the same normalization code as the rest of NecLab.
- **Visualization**
  - `Axis Limits (Top Plot)...`: manually sets X/Y limits for the line plot ("Auto" button to revert).
  - `Color Limits (Heatmap)...`: manually sets the heatmap's color range, showing the range currently in use ("Auto" button to revert).
  - `Show Labels (Correlation)`: shows/hides axis labels on the correlation heatmap.
  - `Save Plot Image...`: saves the line plot (PNG/PDF/TIFF/SVG/EPS).
  - `Save Heatmap Image...`: saves the heatmap.
  - `Save Smoothed Data (XLSX/CSV)...`: exports **every** common column from **every** loaded sheet, processed exactly as shown on screen (interpolated, normalized per the active mode, smoothed if enabled), into a single file, each source sheet's block separated by 20 blank rows. Runs in a background thread with a progress window.
- **Save Data**
  - `Edit Classifications...`: add, rename, or delete classification labels used to tag each loaded sheet; changes propagate to every column.
  - `Save Classifications...` / `Load Classifications...`: persist/restore, per data column, which classification label is assigned to each sheet (XLSX/CSV).

### 6.3 Tab layout

- Left panel: "DATA (COLUMNS)" list of the available common columns.
- Draggable horizontal split between the left panel and the plot area (enforced minimum width).
- Draggable vertical split between:
  - **Top panel**: combined line plot — the chosen column, plotted for every loaded sheet, offset horizontally with dashed separators between sheets; classification combo boxes aligned above each sheet's segment; a "▶" button to advance to the next column.
  - **Bottom panel**: one heatmap tile per sheet (columns = data columns, rows = samples).

Both panels redraw to fill their space on window resize or when a split is released.

---

## 7. Tab: Dendrogram

Created the first time data is loaded (via `File → Open Data`) and `Visualization → Dendrogram` is used.

- Side panel: "DATA COLUMNS" list (same as Multiple Files), "SELECTION" list, "Add to Selection"/"Remove from Selection" buttons, and "Save Dendrogram Image" / "Save Dendrogram CSV" buttons.
- Plot area: top panel shows the signal of the chosen column; bottom panel shows the dendrogram of the columns in the Selection list (minimum 2). The dendrogram clusters the **correlation** between the selected signals (correlation type from the Multiple Files tab), with the clustering shared by every view: Ward linkage on the distance 1 − |r| (see [section 12](#correlation-methods)).
- "Save Dendrogram CSV" exports the signals (`Sample_Index, Signal, Dendrogram_Position`) and the linkage matrix (`Merge_Step, Child_1, Child_2, Distance, Size`; children below the number of signals are signals, the rest are earlier merges).

---

## 8. Tab: Time Series

Opened with `Visualization → Time Series` once there is data in the Multiple Files tab (see the note in [section 2](#visualization)). It shows every column of that data: each column's series across all the loaded sheets, one after the other, exactly as plotted in Multiple Files (with its normalization and smoothing).

- Its own data-column list and selection list.
- "Show Labels" checkbox.
- A single-signal preview (top) and a multi-signal overlay with a per-signal vertical offset (bottom), for visually comparing several columns at once.
- Buttons: "Save Image", "Save CSV", and **✕ Close Tab** in the tab's bar.
- Loading new data into Multiple Files while the Time Series tab is open updates it in place; choosing `Visualization → Time Series` again rebuilds it with the current Multiple Files settings.

---

## 9. Loading a precomputed correlation matrix

`File → Load Correlation Matrix` loads a correlation matrix computed externally (CSV or XLSX). It must be a square matrix; a warning is shown if any value falls outside the [-1, 1] range.

It opens in a "Correlation Matrix — &lt;file&gt;" tab (replacing a correlation matrix tab opened earlier; the pipeline sidebar's **View Correlation Matrix** uses the same tab) as a dendrogram (top) plus a correlation heatmap (bottom), with its own buttons: "Save Dendrogram", "Save Correlation Matrix" (CSV), "Save Correlation Matrix Image", "Save All". The dendrogram uses the same clustering as every other view (Ward linkage on 1 − |r|).

---

## 10. Keyboard shortcuts

| Shortcut | Action |
|---|---|
| `Ctrl+O` | Open OME-TIFF |

There is no drag-and-drop support; all file loading goes through the operating system's file dialogs.

---

## 11. Automatic updates

`Help → Check for Updates`:

1. Queries, in a background thread, the latest commit on the `main` branch of the `sergiocruzunamia/neclabunam` GitHub repository, and compares it against the locally recorded version.
2. If a newer version is found, offers to download the current versions of the application's `.py` files (`interface3.py` and the other top-level modules, plus the `neclab_core` folder) and overwrite them locally. On startup, any of these files that is missing (e.g. one added in a newer version) is downloaded too.
3. Offers to restart the application automatically afterward.

Requires an internet connection. This feature does **not** update Python dependencies or the packaged executable itself — only the `.py` source files — so it only applies to installations run from source (installation option B/C), not to precompiled executables.

---

## 12. Method glossary

### Peak detection (Peak Finder)

| Method | Technique | Parameters (default) |
|---|---|---|
| Elliptic Envelope | `sklearn.covariance.EllipticEnvelope` with `ElasticNet` detrending | Contamination (0.01) |
| Peak Caller | Custom rise/fall percentage heuristic | Rise % (5), Fall % (5), Max Lookback (10 pts), Max Lookahead (10 pts) |
| Local Outlier Factor | `sklearn.neighbors.LocalOutlierFactor` | N Neighbors (20) |
| Peak Function 4 | Elliptic Envelope + SVR | Contamination (0.01) |
| Isolation Forest | `sklearn.ensemble.IsolationForest` | Contamination (0.05) |
| Linear Model | `SGDOneClassSVM` | Nu (0.131) |
| Peak Function 7 | Lasso + Local Outlier Factor | N Neighbors (20) |

Smoothing (independent of the peak method) uses a convex envelope: it builds a piecewise-linear baseline from the signal's genuine local-convexity "lowest points" (the "Points" parameter, 2–50) and subtracts it from the raw signal. Used in Multiple Files, and as the Smoothing option of stage 5 (Signals & Correlation and Cell Signals tabs).

### Variability methods

See the table in [section 4.1](#41-available-variability-methods).

### Correlation methods

`pearson` (linear), `kendall` (rank-based, tau), `spearman` (rank-based, rho) — available in Multiple Files (and its Dendrogram tab) and in the Signals & Correlation tab.

**Clustering (dendrograms).** Every dendrogram in NecLab (Signals & Correlation tab, Dendrogram tab, correlation matrix tab) clusters the signals the same way: the distance between two signals is 1 − |r| (0 when they are perfectly correlated *or* anti-correlated, 1 when unrelated), and clusters are merged with Ward linkage. Note that anti-correlated signals are therefore grouped together.

### Normalization methods (correlation analysis window)

(Used in the Signals & Correlation tab.)

| Method | What it does |
|---|---|
| None (raw values) | Mean intensity of each cell, as extracted |
| Divide by minimum | Each signal divided by its own minimum |
| ΔF/F0 | (F − F0) / F0, with F0 = the signal's 10th percentile |
| Detrend + scale to 0–1 | Removes a linear trend (ElasticNet), then scales to 0–1 |
| Divide by lowest-points baseline | Divides by the line through the signal's genuine lowest points, so they lie on a horizontal line at 1 |

Two options can be added to any method: **Subtract lowest-points baseline** (subtracts the line through the normalized signal's lowest points, so they lie on a horizontal line at 0; no division) and **Smoothing** (the same convex-envelope subtraction with the signal's lowest level added back; see Peak detection above). The Multiple Files tab's divide-by-minimum modes use the same code.

---

## 13. Troubleshooting

See the "Troubleshooting" section of the [README](../README.md#troubleshooting) for installation and startup errors.

**Usage-specific issues:**

- **"Save Peaks CSV..." is disabled**: run a peak-detection method on a column first, and add at least one column to the Selection list.
- **The correlation heatmap doesn't appear**: you need at least 2 columns in the Selection list.
- **"Load Correlation Matrix" rejects my file**: the matrix must be square (same number of rows and columns, with matching headers).
- **Some columns from my sheets don't show up in Multiple Files**: only columns present in **every** loaded sheet are shown (matched by position, since sheets are read without headers). If one sheet has fewer columns than the others, the "extra" columns from the other sheets won't be displayed.
- **Visualization → Dendrogram / Time Series are disabled**: they activate once there is data in the Multiple Files tab (`File → Open Data Files`); "Load Correlation Matrix" alone doesn't enable them. To look at the project's signals (stage 5) use the Cell Signals tab (section 5).

If the problem persists, contact sergio.cruz@ciencias.unam.mx or open an issue on the GitHub repository.
