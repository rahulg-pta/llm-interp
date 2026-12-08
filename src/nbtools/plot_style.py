# Dark matplotlib plots on the VS Code editor background; applied when nbtools is imported.
try:
    import matplotlib as mpl
    import matplotlib.style
except ImportError:  # notebooks without matplotlib still import nbtools
    pass
else:
    mpl.style.use('dark_background')
    mpl.rcParams.update(
        {
            'figure.facecolor': '#1f1f1f',  # VS Code Dark Modern editor background
            'axes.facecolor': '#1f1f1f',
            'savefig.facecolor': '#1f1f1f',
        }
    )
