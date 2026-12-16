"""IMUCoCo placement analysis (v1 + v2: tolerance, marginal gain, presets)."""

from . import advice, artifacts, presets, tolerance, vids, web_export

__all__ = ['advice', 'artifacts', 'lossmap', 'presets', 'report', 'tolerance',
           'vids', 'web_export']


def __getattr__(name):
    """Lazy submodules: ``lossmap`` needs torch and ``report`` needs matplotlib.

    Importing them here would tax every caller, including ``export-html``, which
    needs neither. PEP 562 keeps ``from imuplace import lossmap`` working.
    """
    if name in ('lossmap', 'report'):
        import importlib
        return importlib.import_module('.' + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
