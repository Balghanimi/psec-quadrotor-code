"""Regenerate only Figure 1 (fig_surface) from a copy of make_figures.py.

Usage: run_fig_surface.py <make_figures copy> <revision_ijss/sim dir of commit 8702fb7> <output dir>
The copy is loaded as a module with the original sim directory on the path, FIGDIR is
redirected to <output dir>, and only fig_surface() is called (pure analytic curves of the
PSEC surface; no simulation).
"""
import importlib.util, sys
from pathlib import Path
script, sim, out = (Path(a).resolve() for a in sys.argv[1:4])
sys.path[:0] = [str(sim), str(sim.parent)]
spec = importlib.util.spec_from_file_location("make_figures_copy", script)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.FIGDIR = out
out.mkdir(parents=True, exist_ok=True)
mod.fig_surface()
