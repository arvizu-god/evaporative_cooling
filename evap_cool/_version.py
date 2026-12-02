"""Single source of the evap_cool package version.

``evap_cool.__version__`` and the ``metadata.package_version`` field that
``storage.save_run`` writes into every run file are both read from here.
v0.1.0 is the Zenodo-archived release (momentum cut); v0.2.0 is the
energy-cut release; v0.2.1 adds numerical_traps/ and leaves the package
code unchanged (see CHANGELOG.md).
"""

__version__ = "0.2.1"
