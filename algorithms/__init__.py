"""Construction methods available in the viewer."""

from .skinning import build as skinning_build
from .disk_bezier import build as disk_bezier_build

ALGORITHMS = {
    "Skinning (Hermite)": skinning_build,
    "Disk Bezier": disk_bezier_build,
}

__all__ = ["ALGORITHMS", "skinning_build", "disk_bezier_build"]
