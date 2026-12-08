# notebook helpers, copied from llm/src/nbtools (notebook_cache.py needs joblib):
#     from nbtools import NotebookCache, probe, show
# importing nbtools also makes matplotlib plots dark (plot_style.py)
import nbtools.plot_style  # noqa: F401
from nbtools.notebook_cache import NotebookCache
from nbtools.probe import probe, show

__all__ = ['NotebookCache', 'probe', 'show']
