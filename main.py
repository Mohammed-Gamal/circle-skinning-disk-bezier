"""
Task 2: Shape modelling with circles.

Entry point of the desktop application. The user places circles with
the mouse and the program builds a tube like shape around them with
either of the two methods required by the task sheet:

- skinning by local Hermite arcs (Kunkli & Hoffmann, 2010),
- disk Bezier curves (Lin & Rokne, 1998).
"""

import sys

from PySide6.QtWidgets import QApplication

import presets
from viewer import ShapeViewer


def main() -> int:
    """Start the Qt application and show the viewer."""

    application = QApplication(sys.argv)
    application.setApplicationName("Shape Modeling with Circles")

    circles = presets.load(presets.DEFAULT_PRESET)

    print("Starting the shape modelling viewer.")
    print(f"Preset: {presets.DEFAULT_PRESET}")
    print(f"Circles: {len(circles)}")

    window = ShapeViewer(circles)
    window.show()

    return application.exec()


if __name__ == "__main__":
    sys.exit(main())
