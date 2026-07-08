"""Recognition package init — exports static and dynamic recognisers."""

from .dynamic import DynamicGestureRecognizer
from .static import StaticGestureRecognizer, StaticRule

__all__ = [
    "DynamicGestureRecognizer",
    "StaticGestureRecognizer",
    "StaticRule",
]
