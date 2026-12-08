"""Interatomic-potential bindings used by simulation recipes."""

from .dp import DPModelBinding, ModelBindingError

__all__ = ["DPModelBinding", "ModelBindingError"]
