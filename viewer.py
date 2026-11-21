"""
Interactive viewer for shape modelling with circles.

The window is split into a drawing canvas and a control panel. Circles
are placed with the mouse, the two construction methods run after every
change, and the result is drawn on top of the control disks.

Mouse
-----
left click            place a center, then click again to fix the radius
left drag inside      move an existing circle
left drag on the rim  resize an existing circle
right click           delete the circle under the cursor
middle drag           pan the view
wheel                 zoom around the cursor

Keyboard
--------
SPACE  cycle through the construction methods
F      toggle the translucent fill
C      toggle the contact points
T      toggle the tangent vectors
Z      undo the last placed circle
R      reset the view
DELETE clear every circle
ESC    cancel the circle currently being placed
"""

import json
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from PySide6.QtCore import QPoint, QPointF, Qt, Signal
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFont,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QRadioButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

import presets
from algorithms import ALGORITHMS
from circle_utils import Circle, ShapeResult


# ======================================================================
# Appearance, reusing the palette of the Task 1 subdivision viewer
# ======================================================================

UI_FONT = "Courier New"
UI_FONT_SIZE = 9

COLOR_BACKGROUND = "#20242B"
COLOR_PANEL = "#272C35"
COLOR_TEXT = "#E2E8F0"
COLOR_HEADING = "#8FA3B8"
COLOR_ACCENT = "#45B7D1"
COLOR_INACTIVE = "#526070"
COLOR_WARNING = "#F28B82"
COLOR_CENTER_CURVE = "#FACC15"
COLOR_CONTACT = "#83B8E2"
COLOR_GRID = "#2A2F38"

# One colour per construction method, so that both can be shown at once.
METHOD_COLORS = {
    "Skinning (Hermite)": "#45B7D1",
    "Disk Bezier": "#F28B82",
}

# Display flags offered in the panel, as (label, canvas attribute).
DISPLAY_TOGGLES = [
    ("Filled tube", "show_fill"),
    ("Control disks", "show_control_disks"),
    ("Circle numbers", "show_indices"),
    ("Contact points", "show_contacts"),
    ("Tangent vectors", "show_tangents"),
    ("Center curve", "show_center_curve"),
    ("Closed tube", "closed_tube"),
]

# Distance in pixels within which the cursor grabs a circle outline.
RIM_TOLERANCE = 8.0

MIN_RADIUS = 3.0


# ======================================================================
# Drawing canvas
# ======================================================================


class CircleCanvas(QWidget):
    """The drawing area: control disks, generated shapes, interaction."""

    circles_changed = Signal()
    status_changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setMinimumSize(640, 520)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

        # --------------------------------------------------
        # Model
        # --------------------------------------------------

        self.circles: List[Circle] = []
        self.results: List[ShapeResult] = []

        # --------------------------------------------------
        # View transform (world -> screen)
        # --------------------------------------------------

        self.scale = 1.0
        self.offset = np.array([0.0, 0.0])

        # --------------------------------------------------
        # Display options
        # --------------------------------------------------

        self.active_methods: List[str] = ["Skinning (Hermite)"]
        self.tangent_scale = 2.0
        self.arc_samples = 48
        self.bezier_samples = 400

        self.show_fill = True
        self.show_contacts = True
        self.show_tangents = False
        self.show_control_disks = True
        self.show_center_curve = True
        self.show_indices = True
        self.closed_tube = True

        # --------------------------------------------------
        # Interaction state
        # --------------------------------------------------

        self.pending_center: Optional[np.ndarray] = None
        self.cursor_world = np.array([0.0, 0.0])

        self.drag_index: Optional[int] = None
        self.drag_mode: Optional[str] = None
        self.drag_grab = np.array([0.0, 0.0])

        self.pan_anchor: Optional[QPoint] = None
        self.hover_index: Optional[int] = None

    # ------------------------------------------------------------------
    # Coordinate transforms
    # ------------------------------------------------------------------

    def to_screen(self, point: Sequence[float]) -> np.ndarray:
        """Map a world point to screen pixels."""
        point = np.asarray(point, dtype=float)
        return point * np.array([self.scale, -self.scale]) + self.offset

    def to_world(self, point: Sequence[float]) -> np.ndarray:
        """Map a screen point back to world coordinates."""
        point = np.asarray(point, dtype=float)
        return (point - self.offset) / np.array([self.scale, -self.scale])

    def to_screen_many(self, points: np.ndarray) -> np.ndarray:
        """Map an array of world points of shape (m, 2) to screen."""
        points = np.asarray(points, dtype=float)
        return points * np.array([self.scale, -self.scale]) + self.offset

    def reset_view(self):
        """Centre the view on the current circles, or on the origin."""

        self.offset = np.array([self.width() / 2.0, self.height() / 2.0])

        if not self.circles:
            self.scale = 1.0
            self.update()
            return

        centers = np.array([circle.center for circle in self.circles])
        radii = np.array([circle.radius for circle in self.circles])

        low = (centers - radii.reshape(-1, 1)).min(axis=0)
        high = (centers + radii.reshape(-1, 1)).max(axis=0)

        extent = np.maximum(high - low, 1.0)

        margin = 0.82
        self.scale = float(
            min(
                self.width() * margin / extent[0],
                self.height() * margin / extent[1],
            )
        )

        middle = 0.5 * (low + high)

        self.offset = np.array(
            [self.width() / 2.0, self.height() / 2.0]
        ) - middle * np.array([self.scale, -self.scale])

        self.update()

    # ------------------------------------------------------------------
    # Model updates
    # ------------------------------------------------------------------

    def set_circles(self, circles: Sequence[Circle], fit: bool = True):
        """Replace the whole configuration."""

        self.circles = list(circles)
        self.pending_center = None

        if fit:
            self.reset_view()

        self.rebuild()

    def clear(self):
        """Remove every circle."""
        self.circles = []
        self.pending_center = None
        self.rebuild()

    def undo(self):
        """Remove the circle that was placed last."""

        if self.pending_center is not None:
            self.pending_center = None

        elif self.circles:
            self.circles.pop()

        self.rebuild()

    def rebuild(self):
        """Run every active method and repaint."""

        self.results = []

        for name in self.active_methods:

            builder = ALGORITHMS[name]

            try:
                if name == "Skinning (Hermite)":
                    result = builder(
                        self.circles,
                        tangent_scale=self.tangent_scale,
                        samples=self.arc_samples,
                        closed=self.closed_tube,
                    )

                else:
                    result = builder(
                        self.circles,
                        samples=self.bezier_samples,
                        closed=self.closed_tube,
                        show_center_curve=self.show_center_curve,
                    )

            except Exception as error:  # keep the window alive
                result = ShapeResult(name=name)
                result.warnings.append(f"{name} failed: {error}")

            self.results.append(result)

        self.circles_changed.emit()
        self.update()

    # ------------------------------------------------------------------
    # Hit testing
    # ------------------------------------------------------------------

    def circle_at(self, screen_point: Sequence[float]):
        """
        Return ``(index, mode)`` for the circle under the cursor.

        ``mode`` is ``"rim"`` when the cursor is close to the outline
        and ``"inside"`` when it is in the interior. The newest circle
        wins, so freshly placed circles stay easy to grab.
        """

        world = self.to_world(screen_point)

        best = (None, None)

        for index in reversed(range(len(self.circles))):

            circle = self.circles[index]
            distance = float(np.linalg.norm(world - circle.center))

            rim_gap = abs(distance - circle.radius) * self.scale

            if rim_gap <= RIM_TOLERANCE:
                return index, "rim"

            if distance < circle.radius and best[0] is None:
                best = (index, "inside")

        return best

    # ------------------------------------------------------------------
    # Mouse handling
    # ------------------------------------------------------------------

    def mousePressEvent(self, event):

        position = np.array(
            [event.position().x(), event.position().y()], dtype=float
        )

        if event.button() == Qt.MiddleButton:
            self.pan_anchor = event.position().toPoint()
            self.setCursor(Qt.ClosedHandCursor)
            return

        if event.button() == Qt.RightButton:
            index, _ = self.circle_at(position)

            if index is not None:
                self.circles.pop(index)
                self.rebuild()

            return

        if event.button() != Qt.LeftButton:
            return

        # --------------------------------------------------
        # Second click of a placement: fix the radius
        # --------------------------------------------------

        if self.pending_center is not None:

            world = self.to_world(position)
            radius = float(np.linalg.norm(world - self.pending_center))

            if radius * self.scale < MIN_RADIUS:
                self.status_changed.emit("radius too small, placement ignored")
                self.pending_center = None
                self.update()
                return

            self.circles.append(
                Circle(
                    float(self.pending_center[0]),
                    float(self.pending_center[1]),
                    radius,
                )
            )

            self.pending_center = None
            self.rebuild()
            return

        # --------------------------------------------------
        # Grab an existing circle
        # --------------------------------------------------

        index, mode = self.circle_at(position)

        if index is not None:
            self.drag_index = index
            self.drag_mode = mode
            self.drag_grab = self.to_world(position) - self.circles[index].center
            return

        # --------------------------------------------------
        # Start a new placement
        # --------------------------------------------------

        self.pending_center = self.to_world(position)
        self.status_changed.emit("click again to set the radius")
        self.update()

    def mouseMoveEvent(self, event):

        position = np.array(
            [event.position().x(), event.position().y()], dtype=float
        )

        self.cursor_world = self.to_world(position)

        # --------------------------------------------------
        # Panning
        # --------------------------------------------------

        if self.pan_anchor is not None:

            current = event.position().toPoint()
            delta = current - self.pan_anchor

            self.offset = self.offset + np.array([delta.x(), delta.y()])
            self.pan_anchor = current

            self.update()
            return

        # --------------------------------------------------
        # Dragging a circle
        # --------------------------------------------------

        if self.drag_index is not None:

            circle = self.circles[self.drag_index]

            if self.drag_mode == "inside":
                new_center = self.cursor_world - self.drag_grab
                self.circles[self.drag_index] = circle.moved_to(
                    new_center[0], new_center[1]
                )

            else:
                radius = float(
                    np.linalg.norm(self.cursor_world - circle.center)
                )
                radius = max(radius, MIN_RADIUS / max(self.scale, 1e-6))
                self.circles[self.drag_index] = circle.resized_to(radius)

            self.rebuild()
            return

        # --------------------------------------------------
        # Hover feedback
        # --------------------------------------------------

        index, mode = self.circle_at(position)

        if index != self.hover_index:
            self.hover_index = index

        if self.pending_center is not None:
            self.setCursor(Qt.CrossCursor)
        elif mode == "rim":
            self.setCursor(Qt.SizeAllCursor)
        elif mode == "inside":
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setCursor(Qt.CrossCursor)

        self.update()

    def mouseReleaseEvent(self, event):

        if event.button() == Qt.MiddleButton:
            self.pan_anchor = None
            self.setCursor(Qt.CrossCursor)

        if event.button() == Qt.LeftButton:
            self.drag_index = None
            self.drag_mode = None

    def wheelEvent(self, event):
        """Zoom around the cursor so the point under it stays put."""

        steps = event.angleDelta().y() / 120.0

        if steps == 0.0:
            return

        factor = float(1.15 ** steps)

        anchor = np.array(
            [event.position().x(), event.position().y()], dtype=float
        )

        world_before = self.to_world(anchor)
        self.scale *= factor
        self.scale = float(np.clip(self.scale, 0.02, 200.0))

        world_after = self.to_world(anchor)

        self.offset = self.offset + (
            (world_after - world_before)
            * np.array([self.scale, -self.scale])
        )

        self.update()

    def keyPressEvent(self, event):

        key = event.key()

        if key == Qt.Key_Escape:
            self.pending_center = None
            self.update()

        elif key == Qt.Key_Z:
            self.undo()

        elif key == Qt.Key_R:
            self.reset_view()

        elif key == Qt.Key_Delete:
            self.clear()

        else:
            super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paintEvent(self, event):

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        painter.fillRect(self.rect(), QColor(COLOR_BACKGROUND))

        self.draw_grid(painter)

        for result, name in zip(self.results, self.active_methods):
            self.draw_result(painter, result, QColor(METHOD_COLORS[name]))

        if self.show_control_disks:
            self.draw_control_disks(painter)

        self.draw_pending(painter)
        self.draw_overlay(painter)

        painter.end()

    # --------------------------------------------------

    def draw_grid(self, painter: QPainter):
        """Draw a faint grid that follows the zoom level."""

        spacing_world = 50.0

        while spacing_world * self.scale < 28.0:
            spacing_world *= 2.0

        while spacing_world * self.scale > 140.0:
            spacing_world /= 2.0

        pen = QPen(QColor(COLOR_GRID))
        pen.setWidthF(1.0)
        painter.setPen(pen)

        top_left = self.to_world([0.0, 0.0])
        bottom_right = self.to_world([self.width(), self.height()])

        start_x = np.floor(top_left[0] / spacing_world) * spacing_world
        start_y = np.floor(bottom_right[1] / spacing_world) * spacing_world

        x = start_x
        while x <= bottom_right[0]:
            screen_x = self.to_screen([x, 0.0])[0]
            painter.drawLine(
                QPointF(screen_x, 0.0),
                QPointF(screen_x, float(self.height())),
            )
            x += spacing_world

        y = start_y
        while y <= top_left[1]:
            screen_y = self.to_screen([0.0, y])[1]
            painter.drawLine(
                QPointF(0.0, screen_y),
                QPointF(float(self.width()), screen_y),
            )
            y += spacing_world

    # --------------------------------------------------

    def draw_control_disks(self, painter: QPainter):
        """Draw the placed circles with their index labels."""

        font = QFont(UI_FONT, UI_FONT_SIZE)
        painter.setFont(font)

        for index, circle in enumerate(self.circles):

            highlighted = index == self.hover_index

            pen = QPen(
                QColor(COLOR_ACCENT if highlighted else COLOR_INACTIVE)
            )
            pen.setWidthF(2.0 if highlighted else 1.4)
            pen.setStyle(Qt.SolidLine if highlighted else Qt.DashLine)

            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)

            center = self.to_screen(circle.center)
            radius = circle.radius * self.scale

            painter.drawEllipse(
                QPointF(center[0], center[1]), radius, radius
            )

            # Centre marker.
            painter.setBrush(QBrush(QColor(COLOR_INACTIVE)))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPointF(center[0], center[1]), 2.2, 2.2)

            if self.show_indices:
                painter.setPen(QPen(QColor(COLOR_HEADING)))
                painter.drawText(
                    QPointF(center[0] + 6.0, center[1] - 6.0),
                    str(index + 1),
                )

    # --------------------------------------------------

    def draw_result(
        self,
        painter: QPainter,
        result: ShapeResult,
        color: QColor,
    ):
        """Draw one generated shape."""

        # --------------------------------------------------
        # Translucent fill of the tube
        # --------------------------------------------------

        if self.show_fill and result.outline is not None:

            polygon = QPolygonF(
                [
                    QPointF(point[0], point[1])
                    for point in self.to_screen_many(result.outline)
                ]
            )

            path = QPainterPath()
            path.addPolygon(polygon)
            path.closeSubpath()

            fill = QColor(color)
            fill.setAlpha(46)

            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(fill))
            painter.drawPath(path)

        # --------------------------------------------------
        # Curves
        # --------------------------------------------------

        for role, polyline in result.curves:

            if polyline is None or len(polyline) < 2:
                continue

            if role == "center":
                if not self.show_center_curve:
                    continue
                pen = QPen(QColor(COLOR_CENTER_CURVE))
                pen.setWidthF(1.3)
                pen.setStyle(Qt.DashLine)

            elif role == "helper":
                if not self.show_control_disks:
                    continue
                pen = QPen(QColor(COLOR_INACTIVE))
                pen.setWidthF(1.0)
                pen.setStyle(Qt.DotLine)

            else:
                pen = QPen(color)
                pen.setWidthF(2.2)
                pen.setStyle(Qt.SolidLine)
                pen.setCapStyle(Qt.RoundCap)
                pen.setJoinStyle(Qt.RoundJoin)

            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)

            screen = self.to_screen_many(polyline)

            painter.drawPolyline(
                QPolygonF([QPointF(p[0], p[1]) for p in screen])
            )

        # --------------------------------------------------
        # Tangent vectors
        # --------------------------------------------------

        if self.show_tangents and result.tangents:

            pen = QPen(QColor(COLOR_CENTER_CURVE))
            pen.setWidthF(1.1)
            painter.setPen(pen)

            for origin, vector in result.tangents:

                start = self.to_screen(origin)
                end = self.to_screen(np.asarray(origin) + np.asarray(vector))

                painter.drawLine(
                    QPointF(start[0], start[1]),
                    QPointF(end[0], end[1]),
                )

                self.draw_arrow_head(painter, start, end)

        # --------------------------------------------------
        # Contact and control points
        # --------------------------------------------------

        if self.show_contacts:

            for role, points in result.points:

                if role == "control" and not self.show_control_disks:
                    continue

                dot_color = (
                    QColor(COLOR_CONTACT)
                    if role == "contact"
                    else QColor(COLOR_HEADING)
                )

                painter.setPen(Qt.NoPen)
                painter.setBrush(QBrush(dot_color))

                for point in self.to_screen_many(points):
                    painter.drawEllipse(
                        QPointF(point[0], point[1]), 3.4, 3.4
                    )

    @staticmethod
    def draw_arrow_head(painter: QPainter, start, end):
        """Draw a small arrow head at the end of a segment."""

        direction = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
        length = float(np.hypot(direction[0], direction[1]))

        if length < 1e-6:
            return

        direction /= length
        normal = np.array([-direction[1], direction[0]])

        size = min(7.0, 0.35 * length)

        tip = np.asarray(end, dtype=float)
        left = tip - size * direction + 0.45 * size * normal
        right = tip - size * direction - 0.45 * size * normal

        painter.drawLine(
            QPointF(tip[0], tip[1]), QPointF(left[0], left[1])
        )
        painter.drawLine(
            QPointF(tip[0], tip[1]), QPointF(right[0], right[1])
        )

    # --------------------------------------------------

    def draw_pending(self, painter: QPainter):
        """Preview the circle that is currently being placed."""

        if self.pending_center is None:
            return

        center = self.to_screen(self.pending_center)
        radius = float(
            np.linalg.norm(self.cursor_world - self.pending_center)
        ) * self.scale

        pen = QPen(QColor(COLOR_ACCENT))
        pen.setWidthF(1.6)
        pen.setStyle(Qt.DashLine)

        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)

        painter.drawEllipse(
            QPointF(center[0], center[1]), max(radius, 1.0), max(radius, 1.0)
        )

        cursor = self.to_screen(self.cursor_world)

        painter.drawLine(
            QPointF(center[0], center[1]), QPointF(cursor[0], cursor[1])
        )

        painter.setPen(QPen(QColor(COLOR_TEXT)))
        painter.setFont(QFont(UI_FONT, UI_FONT_SIZE))
        painter.drawText(
            QPointF(cursor[0] + 10.0, cursor[1] - 8.0),
            f"r = {radius / max(self.scale, 1e-6):.1f}",
        )

    # --------------------------------------------------

    def draw_overlay(self, painter: QPainter):
        """Statistics in the top left and shortcuts in the bottom right."""

        painter.setFont(QFont(UI_FONT, UI_FONT_SIZE))

        lines = [
            "SHAPE INFORMATION",
            "----------------------",
            f"Circles   : {len(self.circles)}",
            f"Methods   : {', '.join(self.active_methods)}",
            f"Zoom      : {self.scale:.2f}x",
        ]

        for result in self.results:
            for label, value in result.info.items():
                lines.append(f"{label:<10}: {value}")

        painter.setPen(QPen(QColor(COLOR_TEXT)))

        y = 22.0
        for line in lines:
            painter.drawText(QPointF(14.0, y), line)
            y += 14.0

        # --------------------------------------------------
        # Warnings
        # --------------------------------------------------

        warnings: List[str] = []
        for result in self.results:
            warnings.extend(result.warnings)

        if warnings:
            painter.setPen(QPen(QColor(COLOR_WARNING)))

            y += 8.0
            painter.drawText(QPointF(14.0, y), "NOT ADMISSIBLE")
            y += 14.0
            painter.drawText(QPointF(14.0, y), "----------------------")
            y += 14.0

            for message in warnings[:6]:
                painter.drawText(QPointF(14.0, y), f"- {message}")
                y += 14.0

            if len(warnings) > 6:
                painter.drawText(
                    QPointF(14.0, y), f"- and {len(warnings) - 6} more"
                )

        # --------------------------------------------------
        # Shortcut hint
        # --------------------------------------------------

        hint = "CLICK: center then radius | RIGHT: delete | Z: undo | R: fit | WHEEL: zoom"

        painter.setPen(QPen(QColor(COLOR_HEADING)))
        painter.drawText(
            QPointF(14.0, float(self.height()) - 14.0), hint
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def to_json(self) -> str:
        """Serialise the configuration."""

        return json.dumps(
            {
                "circles": [
                    {"x": c.x, "y": c.y, "r": c.radius} for c in self.circles
                ]
            },
            indent=2,
        )

    def from_json(self, text: str):
        """Load a configuration produced by :meth:`to_json`."""

        data = json.loads(text)

        self.set_circles(
            [
                Circle(float(item["x"]), float(item["y"]), float(item["r"]))
                for item in data["circles"]
            ]
        )


# ======================================================================
# Control panel
# ======================================================================


class ControlPanel(QFrame):
    """The right hand side panel holding every option."""

    def __init__(self, canvas: CircleCanvas, parent=None):
        super().__init__(parent)

        self.canvas = canvas

        self.setFixedWidth(258)
        self.setStyleSheet(
            f"""
            QFrame {{ background: {COLOR_PANEL}; }}
            QLabel {{ color: {COLOR_TEXT}; font-family: "{UI_FONT}";
                      font-size: 11px; }}
            QCheckBox, QRadioButton {{ color: {COLOR_TEXT};
                      font-family: "{UI_FONT}"; font-size: 11px; }}
            QPushButton {{ color: {COLOR_TEXT}; background: #323944;
                      border: 1px solid {COLOR_INACTIVE}; padding: 5px;
                      font-family: "{UI_FONT}"; font-size: 11px; }}
            QPushButton:hover {{ border: 1px solid {COLOR_ACCENT}; }}
            QComboBox {{ color: {COLOR_TEXT}; background: #323944;
                      border: 1px solid {COLOR_INACTIVE}; padding: 3px;
                      font-family: "{UI_FONT}"; font-size: 11px; }}
            """
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(6)

        self.build_method_section(layout)
        self.build_preset_section(layout)
        self.build_parameter_section(layout)
        self.build_display_section(layout)
        self.build_action_section(layout)

        layout.addStretch(1)

    # ------------------------------------------------------------------

    def add_heading(self, layout: QVBoxLayout, text: str):
        """Add a section heading in the style of the Task 1 panels."""

        label = QLabel(text)
        label.setStyleSheet(
            f"color: {COLOR_HEADING}; font-family: '{UI_FONT}'; "
            "font-size: 11px; font-weight: bold; margin-top: 8px;"
        )

        layout.addWidget(label)

        rule = QFrame()
        rule.setFrameShape(QFrame.HLine)
        rule.setStyleSheet(f"color: {COLOR_INACTIVE};")

        layout.addWidget(rule)

    # ------------------------------------------------------------------

    def build_method_section(self, layout: QVBoxLayout):

        self.add_heading(layout, "CONSTRUCTION METHOD")

        self.method_group = QButtonGroup(self)

        self.method_choices = [
            ("Skinning (Hermite)", ["Skinning (Hermite)"]),
            ("Disk Bezier", ["Disk Bezier"]),
            ("Both", ["Skinning (Hermite)", "Disk Bezier"]),
        ]

        for index, (label, _) in enumerate(self.method_choices):

            button = QRadioButton(label)
            button.setChecked(index == 0)

            self.method_group.addButton(button, index)
            layout.addWidget(button)

        self.method_group.idToggled.connect(self.on_method_changed)

    def on_method_changed(self, index: int, checked: bool):

        if not checked:
            return

        self.canvas.active_methods = list(self.method_choices[index][1])
        self.canvas.rebuild()

    # ------------------------------------------------------------------

    def build_preset_section(self, layout: QVBoxLayout):

        self.add_heading(layout, "EXAMPLE CONFIGURATION")

        self.preset_box = QComboBox()
        self.preset_box.addItems(list(presets.PRESETS.keys()))
        self.preset_box.setCurrentText(presets.DEFAULT_PRESET)
        self.preset_box.currentTextChanged.connect(self.on_preset_changed)

        layout.addWidget(self.preset_box)

    def on_preset_changed(self, name: str):
        self.canvas.set_circles(presets.load(name))

    # ------------------------------------------------------------------

    def build_parameter_section(self, layout: QVBoxLayout):

        self.add_heading(layout, "PARAMETERS")

        # Shape parameter of the skinning method.
        self.scale_label = QLabel("Tangent scale : 2.00")
        layout.addWidget(self.scale_label)

        self.scale_slider = QSlider(Qt.Horizontal)
        self.scale_slider.setRange(20, 500)
        self.scale_slider.setValue(200)
        self.scale_slider.valueChanged.connect(self.on_scale_changed)

        layout.addWidget(self.scale_slider)

        # Sampling density.
        self.samples_label = QLabel("Samples/arc   : 48")
        layout.addWidget(self.samples_label)

        self.samples_slider = QSlider(Qt.Horizontal)
        self.samples_slider.setRange(8, 160)
        self.samples_slider.setValue(48)
        self.samples_slider.valueChanged.connect(self.on_samples_changed)

        layout.addWidget(self.samples_slider)

    def on_scale_changed(self, value: int):
        self.canvas.tangent_scale = value / 100.0
        self.scale_label.setText(
            f"Tangent scale : {self.canvas.tangent_scale:.2f}"
        )
        self.canvas.rebuild()

    def on_samples_changed(self, value: int):
        self.canvas.arc_samples = value
        self.canvas.bezier_samples = max(80, value * 8)
        self.samples_label.setText(f"Samples/arc   : {value}")
        self.canvas.rebuild()

    # ------------------------------------------------------------------

    def build_display_section(self, layout: QVBoxLayout):

        self.add_heading(layout, "DISPLAY")

        self.check_boxes = {}

        for label, attribute in DISPLAY_TOGGLES:

            box = QCheckBox(label)
            box.setChecked(getattr(self.canvas, attribute))

            box.toggled.connect(
                lambda checked, name=attribute: self.on_toggle(name, checked)
            )

            layout.addWidget(box)

            self.check_boxes[attribute] = box

    def on_toggle(self, attribute: str, checked: bool):
        setattr(self.canvas, attribute, checked)
        self.canvas.rebuild()

    # ------------------------------------------------------------------

    def build_action_section(self, layout: QVBoxLayout):

        self.add_heading(layout, "ACTIONS")

        row = QHBoxLayout()

        undo_button = QPushButton("Undo")
        undo_button.clicked.connect(self.canvas.undo)
        row.addWidget(undo_button)

        clear_button = QPushButton("Clear")
        clear_button.clicked.connect(self.canvas.clear)
        row.addWidget(clear_button)

        layout.addLayout(row)

        fit_button = QPushButton("Fit view")
        fit_button.clicked.connect(self.canvas.reset_view)
        layout.addWidget(fit_button)

        save_button = QPushButton("Save circles...")
        save_button.clicked.connect(self.on_save)
        layout.addWidget(save_button)

        load_button = QPushButton("Load circles...")
        load_button.clicked.connect(self.on_load)
        layout.addWidget(load_button)

    def on_save(self):

        path, _ = QFileDialog.getSaveFileName(
            self, "Save circles", "circles.json", "JSON files (*.json)"
        )

        if path:
            Path(path).write_text(self.canvas.to_json(), encoding="utf-8")

    def on_load(self):

        path, _ = QFileDialog.getOpenFileName(
            self, "Load circles", "", "JSON files (*.json)"
        )

        if path:
            self.canvas.from_json(Path(path).read_text(encoding="utf-8"))


# ======================================================================
# Main window
# ======================================================================


class ShapeViewer(QMainWindow):
    """Top level window of the application."""

    def __init__(self, circles: Optional[Sequence[Circle]] = None):
        super().__init__()

        self.setWindowTitle("Geometric Modeling - Shape Modeling with Circles")
        self.resize(1180, 820)

        self.canvas = CircleCanvas()
        self.panel = ControlPanel(self.canvas)

        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.panel, 0)

        self.setCentralWidget(container)

        self.statusBar().setStyleSheet(
            f"color: {COLOR_TEXT}; background: {COLOR_PANEL}; "
            f"font-family: '{UI_FONT}'; font-size: 11px;"
        )

        self.canvas.status_changed.connect(self.statusBar().showMessage)
        self.canvas.circles_changed.connect(self.on_circles_changed)

        self.build_shortcuts()

        self.canvas.set_circles(
            list(circles) if circles else presets.load(presets.DEFAULT_PRESET)
        )

    # ------------------------------------------------------------------

    def build_shortcuts(self):
        """Register the window level keyboard shortcuts."""

        definitions = [
            ("Space", self.cycle_method),
            ("F", lambda: self.toggle("show_fill")),
            ("C", lambda: self.toggle("show_contacts")),
            ("T", lambda: self.toggle("show_tangents")),
        ]

        for sequence, slot in definitions:

            action = QAction(self)
            action.setShortcut(QKeySequence(sequence))
            action.triggered.connect(slot)

            self.addAction(action)

    def toggle(self, attribute: str):
        """Flip a display flag and keep the panel check boxes in sync."""

        value = not getattr(self.canvas, attribute)

        setattr(self.canvas, attribute, value)

        # Mirror the change in the panel without re-triggering it.
        box = self.panel.check_boxes[attribute]

        box.blockSignals(True)
        box.setChecked(value)
        box.blockSignals(False)

        self.canvas.rebuild()

    def cycle_method(self):
        """Step to the next entry of the method selector."""

        current = self.panel.method_group.checkedId()
        following = (current + 1) % len(self.panel.method_choices)

        self.panel.method_group.button(following).setChecked(True)

    # ------------------------------------------------------------------

    def on_circles_changed(self):
        """Report the current state in the status bar."""

        count = len(self.canvas.circles)

        warnings = sum(len(result.warnings) for result in self.canvas.results)

        if count < 2:
            message = "place at least two circles"

        elif warnings:
            message = (
                f"{count} circles - {warnings} admissibility problem(s)"
            )

        else:
            message = f"{count} circles - admissible configuration"

        self.statusBar().showMessage(message)
