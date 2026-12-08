"""Resonant ep -> ep pi+ pi- in the target rest frame, in collinear EPA."""
from .rate import CrossSection, total_cross_section
from .events import Events, sample_events, spin_density

__all__ = ["CrossSection", "Events", "sample_events", "spin_density", "total_cross_section"]
