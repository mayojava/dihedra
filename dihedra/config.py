"""Configuration names, with compatibility for existing Lattice environments."""

import os


def env(name, default=None):
    """Prefer DIHEDRA_* settings while accepting their legacy LATTICE_* names."""
    legacy = name.replace("DIHEDRA_", "LATTICE_", 1)
    return os.environ.get(name, os.environ.get(legacy, default))
