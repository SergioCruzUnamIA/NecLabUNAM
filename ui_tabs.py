"""
Closable tabs in the main window's notebook (user interface only).

Every view a pipeline stage opens (the cell detection view, the signals &
correlation analysis, a correlation matrix, the 3D view, ...) is a tab of
the main window rather than a separate window. `add_tab` makes one: a
frame with a thin bar at the top, where the view can put its own menus
(left) next to a "Close Tab" button (right), and a body below it.

A tab that belongs to pipeline stages (`stages=5` or `stages=(2, 4)`)
says so in its title ("Stage 5 · Cell Signals") and is kept in stage
order: the lowest stage on the left, the highest on the right; the other
tabs follow them (a tab opened `after` a stage tab stays next to it).

Without a notebook (e.g. a view used from a script) the same layout is
put in a separate window instead, so the views work either way.
"""

import tkinter as tk

BAR_BG = '#f5f5f5'
BAR_ACTIVE = '#dbeafe'
BAR_BORDER = '#e2e8f0'

_ORDER_ATTR = "_neclab_stage_order"     # notebook attribute: {tab widget name: stage order key}


def stage_label(stages):
    """"Stage 5" or "Stages 2–4" for `stages` (a number or (first, last))."""
    first, last = (stages, stages) if isinstance(stages, int) else stages
    return f"Stage {first}" if first == last else f"Stages {first}–{last}"


def _with_stage(title, stages):
    return title if stages is None else f"{stage_label(stages)} · {title}"


def _order(notebook):
    order = getattr(notebook, _ORDER_ATTR, None)
    if order is None:
        order = {}
        setattr(notebook, _ORDER_ATTR, order)
    return order


def _stage_index(notebook, key):
    """Where a tab of stage order `key` goes: before the first tab of a
    higher stage, else right after the last stage tab (and the tabs kept
    next to it), else at the end."""
    order = _order(notebook)
    tabs = list(notebook.tabs())
    for i, name in enumerate(tabs):
        if name in order and order[name] > key:
            return i
    staged = [i for i, name in enumerate(tabs) if name in order]
    return staged[-1] + 1 if staged else len(tabs)


def register_stage_tab(notebook, frame, title, stages):
    """Label a tab added without add_tab (e.g. the main window's first tab)
    with its stages, and move it to its place in stage order."""
    key = stages if isinstance(stages, int) else stages[0]
    order = _order(notebook)
    order.pop(str(frame), None)
    index = _stage_index(notebook, key)
    if index >= len(notebook.tabs()):
        notebook.insert('end', frame)
    else:
        notebook.insert(index, frame)
    order[str(frame)] = key
    notebook.tab(frame, text=f"  {_with_stage(title, stages)}  ")


class Tab:
    """A view's container: `frame` (the tab, or the window), `bar` (menus
    go here, packed side='left') and `body` (the view's content)."""

    def __init__(self, frame, bar, body, notebook, stages=None):
        self.frame = frame
        self.bar = bar
        self.body = body
        self.notebook = notebook
        self.stages = stages

    @property
    def is_tab(self):
        return self.notebook is not None

    def exists(self):
        try:
            return bool(self.frame.winfo_exists())
        except tk.TclError:
            return False

    def set_title(self, title):
        if not self.exists():
            return
        title = _with_stage(title, self.stages)
        if self.is_tab:
            self.notebook.tab(self.frame, text=f"  {title}  ")
        else:
            self.frame.title(title)

    def show(self):
        """Bring the view to the front (select its tab / raise its window)."""
        if not self.exists():
            return
        if self.is_tab:
            if str(self.frame) in self.notebook.tabs() and self.notebook.tab(self.frame, 'state') == 'hidden':
                self.notebook.tab(self.frame, state='normal')
            self.notebook.select(self.frame)
        else:
            self.frame.deiconify()
            self.frame.lift()
            self.frame.focus_force()

    def close(self):
        """Remove the tab (or close the window); destroying a notebook's
        child also removes its tab."""
        if self.exists():
            self.frame.destroy()

    def add_menu(self, label, build):
        """A drop-down menu in the bar: build(menu) fills it."""
        mb = tk.Menubutton(self.bar, text=label, font=('Segoe UI', 9), bg=BAR_BG,
                           activebackground=BAR_ACTIVE, relief='flat', bd=0, padx=8, pady=3)
        menu = tk.Menu(mb, tearoff=0, font=('Segoe UI', 9))
        build(menu)
        mb['menu'] = menu
        mb.pack(side='left')
        return menu


def add_tab(notebook, title, parent=None, after=None, select=True, hidden=False, on_close=None,
            geometry="1200x800", stages=None):
    """Create a view: a tab of `notebook` (placed in stage order when it
    belongs to `stages`, else right after the tab `after`, if given, else
    at the end), or, when notebook is None, a window over `parent`. `on_close()` runs instead of just closing when
    the Close Tab button (or the window's close box) is used. `hidden`:
    the tab is added hidden (shown by Tab.show(), e.g. once its content
    has loaded). Returns a Tab."""
    text = _with_stage(title, stages)
    if notebook is not None:
        frame = tk.Frame(notebook)
        order = _order(notebook)
        index = 'end'
        key = None
        if stages is not None:
            key = stages if isinstance(stages, int) else stages[0]
            index = _stage_index(notebook, key)
        elif after is not None:
            try:
                index = notebook.index(after) + 1
                key = order.get(str(after))   # kept next to the stage tab it was opened from
            except tk.TclError:
                index = 'end'
        if index != 'end' and index >= notebook.index('end'):
            index = 'end'
        if index == 'end':
            notebook.add(frame, text=f"  {text}  ")
        else:
            notebook.insert(index, frame, text=f"  {text}  ")
        if key is not None:
            order[str(frame)] = key
            frame.bind('<Destroy>', lambda e: order.pop(str(frame), None) if e.widget is frame else None,
                       add='+')
        if hidden:
            notebook.tab(frame, state='hidden')
    else:
        frame = tk.Toplevel(parent)
        frame.title(text)
        frame.geometry(geometry)

    bar = tk.Frame(frame, bg=BAR_BG, height=26, highlightbackground=BAR_BORDER, highlightthickness=1)
    bar.pack(side='top', fill='x')
    bar.pack_propagate(False)
    body = tk.Frame(frame)
    body.pack(side='top', fill='both', expand=True)
    tab = Tab(frame, bar, body, notebook, stages)

    close = on_close or tab.close
    tk.Button(bar, text="✕ Close Tab" if notebook is not None else "✕ Close", command=close,
              font=('Segoe UI', 9), bg=BAR_BG, activebackground=BAR_ACTIVE, relief='flat', bd=0,
              padx=8).pack(side='right')
    if notebook is None:
        frame.protocol("WM_DELETE_WINDOW", close)
    if select and not hidden:
        tab.show()
    return tab
