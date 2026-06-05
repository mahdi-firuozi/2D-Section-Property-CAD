
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

from PyQt6.QtCore import Qt, QPointF, QRectF, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QColor,
    QBrush,
    QCursor,
    QDoubleValidator,
    QFont,
    QIcon,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFormLayout,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

EPS = 1e-9


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def snap(v: float, grid: float) -> float:
    if grid <= EPS:
        return v
    return round(v / grid) * grid


def polygon_area_centroid_inertia(points: List[QPointF]) -> Tuple[float, float, float, float, float]:
    """
    Returns (A, Cx, Cy, Ixx_c, Iyy_c, Ixy_c) for a simple polygon in scene coordinates.
    The polygon may be provided in CW or CCW order. Results are normalized to geometric sign-invariant values.
    """
    if len(points) < 3:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    n = len(points)
    a2 = 0.0
    cx_num = 0.0
    cy_num = 0.0
    ixx0 = 0.0
    iyy0 = 0.0
    ixy0 = 0.0

    for i in range(n):
        x1, y1 = points[i].x(), points[i].y()
        x2, y2 = points[(i + 1) % n].x(), points[(i + 1) % n].y()
        cross = x1 * y2 - x2 * y1
        a2 += cross
        cx_num += (x1 + x2) * cross
        cy_num += (y1 + y2) * cross
        ixx0 += (y1 * y1 + y1 * y2 + y2 * y2) * cross
        iyy0 += (x1 * x1 + x1 * x2 + x2 * x2) * cross
        ixy0 += (x1 * y2 + 2.0 * x1 * y1 + 2.0 * x2 * y2 + x2 * y1) * cross

    if abs(a2) <= EPS:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    a_signed = 0.5 * a2
    cx = cx_num / (3.0 * a2)
    cy = cy_num / (3.0 * a2)

    ixx0 *= 1.0 / 12.0
    iyy0 *= 1.0 / 12.0
    ixy0 *= 1.0 / 24.0

    # Normalize orientation so results are geometric and not dependent on vertex winding.
    if a_signed < 0:
        a_signed = -a_signed
        ixx0 = -ixx0
        iyy0 = -iyy0
        ixy0 = -ixy0

    ixx_c = ixx0 - a_signed * cy * cy
    iyy_c = iyy0 - a_signed * cx * cx
    ixy_c = ixy0 - a_signed * cx * cy
    return a_signed, cx, cy, ixx_c, iyy_c, ixy_c


def points_from_rect(x1: float, y1: float, x2: float, y2: float) -> List[QPointF]:
    left = min(x1, x2)
    right = max(x1, x2)
    bottom = min(y1, y2)
    top = max(y1, y2)
    return [
        QPointF(left, bottom),
        QPointF(right, bottom),
        QPointF(right, top),
        QPointF(left, top),
    ]


def triangle_right_points(x1: float, y1: float, x2: float, y2: float) -> List[QPointF]:
    left = min(x1, x2)
    right = max(x1, x2)
    bottom = min(y1, y2)
    top = max(y1, y2)
    return [
        QPointF(left, bottom),
        QPointF(right, bottom),
        QPointF(left, top),
    ]


def triangle_isosceles_points(x1: float, y1: float, x2: float, y2: float) -> List[QPointF]:
    left = min(x1, x2)
    right = max(x1, x2)
    bottom = min(y1, y2)
    top = max(y1, y2)
    mid = 0.5 * (left + right)
    return [
        QPointF(left, bottom),
        QPointF(right, bottom),
        QPointF(mid, top),
    ]


def ellipse_properties(cx: float, cy: float, rx: float, ry: float) -> Tuple[float, float, float, float, float, float]:
    if rx <= EPS or ry <= EPS:
        return 0.0, cx, cy, 0.0, 0.0, 0.0
    area = math.pi * rx * ry
    ixx_c = math.pi * rx * (ry ** 3) / 4.0
    iyy_c = math.pi * (rx ** 3) * ry / 4.0
    return area, cx, cy, ixx_c, iyy_c, 0.0


def circle_properties(cx: float, cy: float, r: float) -> Tuple[float, float, float, float, float, float]:
    if r <= EPS:
        return 0.0, cx, cy, 0.0, 0.0, 0.0
    area = math.pi * r * r
    i = math.pi * (r ** 4) / 4.0
    return area, cx, cy, i, i, 0.0


@dataclass
class SectionResult:
    area: float = 0.0
    cx: float = 0.0
    cy: float = 0.0
    ix: float = 0.0
    iy: float = 0.0
    ixy: float = 0.0
    j: float = 0.0
    i_max: float = 0.0
    i_min: float = 0.0
    theta_deg: float = 0.0
    valid: bool = False
    message: str = ""


class ShapeItem(QGraphicsPathItem):
    def __init__(self, shape_type: str, sign: int, data: dict):
        super().__init__()
        self.shape_type = shape_type
        self.sign = 1 if sign >= 0 else -1
        self.data = data
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setPen(QPen(QColor(30, 30, 30), 1.6))
        self.setBrush(QBrush(QColor(0, 120, 215, 80) if self.sign > 0 else QColor(220, 80, 80, 80)))
        self.setZValue(1.0 if self.sign > 0 else 0.9)

    def composite_properties(self) -> Tuple[float, float, float, float, float, float]:
        t = self.shape_type
        s = float(self.sign)
        if t == "rectangle":
            x1, y1, x2, y2 = self.data["x1"], self.data["y1"], self.data["x2"], self.data["y2"]
            pts = points_from_rect(x1, y1, x2, y2)
            a, cx, cy, ixx, iyy, ixy = polygon_area_centroid_inertia(pts)
        elif t == "circle":
            cx, cy, r = self.data["cx"], self.data["cy"], self.data["r"]
            a, cx, cy, ixx, iyy, ixy = circle_properties(cx, cy, r)
        elif t == "ellipse":
            cx, cy, rx, ry = self.data["cx"], self.data["cy"], self.data["rx"], self.data["ry"]
            a, cx, cy, ixx, iyy, ixy = ellipse_properties(cx, cy, rx, ry)
        elif t == "right_triangle":
            pts = triangle_right_points(self.data["x1"], self.data["y1"], self.data["x2"], self.data["y2"])
            a, cx, cy, ixx, iyy, ixy = polygon_area_centroid_inertia(pts)
        elif t == "isosceles_triangle":
            pts = triangle_isosceles_points(self.data["x1"], self.data["y1"], self.data["x2"], self.data["y2"])
            a, cx, cy, ixx, iyy, ixy = polygon_area_centroid_inertia(pts)
        elif t == "polygon":
            pts = self.data["points"]
            a, cx, cy, ixx, iyy, ixy = polygon_area_centroid_inertia(pts)
        else:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        a *= s
        ixx *= s
        iyy *= s
        ixy *= s
        return a, cx, cy, ixx, iyy, ixy

    def bounding_geometry(self) -> QRectF:
        return self.path().boundingRect()


class GridScene(QGraphicsScene):
    def __init__(self, parent=None, grid_size: float = 20.0):
        super().__init__(parent)
        self.grid_size = grid_size
        self.grid_major = 5
        self.setSceneRect(-1500, -1500, 3000, 3000)

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        super().drawBackground(painter, rect)

        left = math.floor(rect.left() / self.grid_size) * self.grid_size
        right = math.ceil(rect.right() / self.grid_size) * self.grid_size
        top = math.floor(rect.top() / self.grid_size) * self.grid_size
        bottom = math.ceil(rect.bottom() / self.grid_size) * self.grid_size

        minor_pen = QPen(QColor(225, 225, 225), 0)
        major_pen = QPen(QColor(200, 200, 200), 0)
        axis_pen = QPen(QColor(70, 70, 70), 0.0)
        axis_pen.setWidthF(0.0)

        painter.save()
        for x in range(int(left), int(right) + 1, int(self.grid_size)):
            if x == 0:
                painter.setPen(axis_pen)
            elif int(abs(x) / self.grid_size) % self.grid_major == 0:
                painter.setPen(major_pen)
            else:
                painter.setPen(minor_pen)
            painter.drawLine(QPointF(x, top), QPointF(x, bottom))

        for y in range(int(top), int(bottom) + 1, int(self.grid_size)):
            if y == 0:
                painter.setPen(axis_pen)
            elif int(abs(y) / self.grid_size) % self.grid_major == 0:
                painter.setPen(major_pen)
            else:
                painter.setPen(minor_pen)
            painter.drawLine(QPointF(left, y), QPointF(right, y))

        # axes
        painter.setPen(QPen(QColor(60, 60, 60), 0))
        painter.drawLine(QPointF(left, 0), QPointF(right, 0))
        painter.drawLine(QPointF(0, top), QPointF(0, bottom))
        painter.restore()


class CanvasView(QGraphicsView):
    shapeCommitted = pyqtSignal()
    selectionChangedExternally = pyqtSignal()

    def __init__(self, scene: GridScene, main_window: "MainWindow"):
        super().__init__(scene)
        self.main_window = main_window
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setMouseTracking(True)

        self._preview_item: Optional[QGraphicsPathItem] = None
        self._polygon_preview_item: Optional[QGraphicsPathItem] = None
        self._drawing = False
        self._start_scene = QPointF()
        self._current_scene = QPointF()
        self._polygon_points: List[QPointF] = []

        self.reset_view()

    def reset_view(self) -> None:
        self.resetTransform()

    def snap_scene_point(self, p: QPointF) -> QPointF:
        g = self.scene().grid_size
        x = clamp(snap(p.x(), g), self.scene().sceneRect().left(), self.scene().sceneRect().right())
        y = clamp(snap(p.y(), g), self.scene().sceneRect().top(), self.scene().sceneRect().bottom())
        return QPointF(x, y)

    def current_tool(self) -> str:
        return self.main_window.current_tool

    def current_sign(self) -> int:
        return self.main_window.current_sign

    def _ensure_preview(self) -> QGraphicsPathItem:
        if self._preview_item is None:
            item = QGraphicsPathItem()
            item.setPen(QPen(QColor(0, 0, 0), 1.2, Qt.PenStyle.DashLine))
            item.setBrush(QBrush(QColor(120, 120, 120, 40)))
            item.setZValue(5.0)
            self.scene().addItem(item)
            self._preview_item = item
        return self._preview_item

    def _clear_preview(self) -> None:
        if self._preview_item is not None:
            self.scene().removeItem(self._preview_item)
            self._preview_item = None
        if self._polygon_preview_item is not None:
            self.scene().removeItem(self._polygon_preview_item)
            self._polygon_preview_item = None

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.snap_scene_point(self.mapToScene(event.pos()))
            tool = self.current_tool()
            if tool == "polygon":
                if not self._drawing:
                    self._drawing = True
                    self._polygon_points = [scene_pos]
                else:
                    if (scene_pos - self._polygon_points[-1]).manhattanLength() < 1e-6:
                        return
                    self._polygon_points.append(scene_pos)
                self._update_polygon_preview(scene_pos)
                event.accept()
                return

            self._drawing = True
            self._start_scene = scene_pos
            self._current_scene = scene_pos
            self._update_shape_preview(scene_pos)
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            event.accept()
            return
        elif event.button() == Qt.MouseButton.RightButton and self.current_tool() == "polygon":
            self.finish_polygon()
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        scene_pos = self.snap_scene_point(self.mapToScene(event.pos()))
        self.main_window.update_cursor_coords(scene_pos)
        if self._drawing:
            tool = self.current_tool()
            if tool == "polygon":
                self._update_polygon_preview(scene_pos)
            else:
                self._current_scene = scene_pos
                self._update_shape_preview(scene_pos)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._drawing and self.current_tool() != "polygon":
            scene_pos = self.snap_scene_point(self.mapToScene(event.pos()))
            self._current_scene = scene_pos
            self._finalize_drag_shape()
            self._drawing = False
            self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.current_tool() == "polygon" and self._drawing:
            self.finish_polygon()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self.current_tool() == "polygon":
            self.finish_polygon()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self.cancel_drawing()
            event.accept()
            return
        super().keyPressEvent(event)

    def cancel_drawing(self) -> None:
        self._drawing = False
        self._polygon_points = []
        self._clear_preview()
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)

    def _update_shape_preview(self, scene_pos: QPointF) -> None:
        tool = self.current_tool()
        s = self._start_scene
        e = scene_pos
        path = QPainterPath()

        if tool == "rectangle":
            rect = QRectF(s, e).normalized()
            if rect.width() <= EPS or rect.height() <= EPS:
                self._ensure_preview().setPath(QPainterPath())
                return
            path.addRect(rect)
        elif tool == "circle":
            rect = QRectF(s, e).normalized()
            side = min(rect.width(), rect.height())
            if side <= EPS:
                self._ensure_preview().setPath(QPainterPath())
                return
            if e.x() >= s.x():
                x = rect.left()
            else:
                x = rect.right() - side
            if e.y() >= s.y():
                y = rect.bottom() - side
            else:
                y = rect.top()
            square = QRectF(x, y, side, side)
            path.addEllipse(square)
        elif tool == "ellipse":
            rect = QRectF(s, e).normalized()
            if rect.width() <= EPS or rect.height() <= EPS:
                self._ensure_preview().setPath(QPainterPath())
                return
            path.addEllipse(rect)
        elif tool == "right_triangle":
            pts = triangle_right_points(s.x(), s.y(), e.x(), e.y())
            poly = QPolygonF(pts)
            path.addPolygon(poly)
            path.closeSubpath()
        elif tool == "isosceles_triangle":
            pts = triangle_isosceles_points(s.x(), s.y(), e.x(), e.y())
            poly = QPolygonF(pts)
            path.addPolygon(poly)
            path.closeSubpath()
        else:
            return

        item = self._ensure_preview()
        item.setPath(path)

    def _update_polygon_preview(self, scene_pos: QPointF) -> None:
        if not self._polygon_points:
            return
        points = self._polygon_points + [scene_pos]
        path = QPainterPath()
        path.moveTo(points[0])
        for p in points[1:]:
            path.lineTo(p)
        if len(points) >= 3:
            path.lineTo(points[0])
        if self._polygon_preview_item is None:
            item = QGraphicsPathItem()
            item.setPen(QPen(QColor(0, 0, 0), 1.2, Qt.PenStyle.DashLine))
            item.setBrush(QBrush(QColor(120, 120, 120, 35)))
            item.setZValue(5.0)
            self.scene().addItem(item)
            self._polygon_preview_item = item
        self._polygon_preview_item.setPath(path)

    def finish_polygon(self) -> None:
        if len(self._polygon_points) < 3:
            self.cancel_drawing()
            return

        pts = self._polygon_points[:]
        if (pts[-1] - pts[0]).manhattanLength() <= EPS:
            pts = pts[:-1]
        if len(pts) < 3:
            self.cancel_drawing()
            return

        area, _, _, _, _, _ = polygon_area_centroid_inertia(pts)
        if area <= EPS:
            self.cancel_drawing()
            return

        path = QPainterPath()
        path.moveTo(pts[0])
        for p in pts[1:]:
            path.lineTo(p)
        path.closeSubpath()
        self._add_shape_item("polygon", {"points": pts}, path)
        self.cancel_drawing()

    def _finalize_drag_shape(self) -> None:
        tool = self.current_tool()
        s = self._start_scene
        e = self._current_scene

        if tool == "rectangle":
            rect = QRectF(s, e).normalized()
            if rect.width() <= EPS or rect.height() <= EPS:
                self.cancel_drawing()
                return
            data = {"x1": rect.left(), "y1": rect.bottom(), "x2": rect.right(), "y2": rect.top()}
            path = QPainterPath()
            path.addRect(rect)
        elif tool == "circle":
            rect = QRectF(s, e).normalized()
            side = min(rect.width(), rect.height())
            if side <= EPS:
                self.cancel_drawing()
                return
            if e.x() >= s.x():
                x = rect.left()
            else:
                x = rect.right() - side
            if e.y() >= s.y():
                y = rect.bottom() - side
            else:
                y = rect.top()
            square = QRectF(x, y, side, side)
            cx = square.center().x()
            cy = square.center().y()
            data = {"cx": cx, "cy": cy, "r": side / 2.0}
            path = QPainterPath()
            path.addEllipse(square)
        elif tool == "ellipse":
            rect = QRectF(s, e).normalized()
            if rect.width() <= EPS or rect.height() <= EPS:
                self.cancel_drawing()
                return
            data = {"cx": rect.center().x(), "cy": rect.center().y(), "rx": rect.width() / 2.0, "ry": rect.height() / 2.0}
            path = QPainterPath()
            path.addEllipse(rect)
        elif tool == "right_triangle":
            pts = triangle_right_points(s.x(), s.y(), e.x(), e.y())
            a, _, _, _, _, _ = polygon_area_centroid_inertia(pts)
            if a <= EPS:
                self.cancel_drawing()
                return
            data = {"x1": s.x(), "y1": s.y(), "x2": e.x(), "y2": e.y()}
            path = QPainterPath()
            poly = QPolygonF(pts)
            path.addPolygon(poly)
            path.closeSubpath()
        elif tool == "isosceles_triangle":
            pts = triangle_isosceles_points(s.x(), s.y(), e.x(), e.y())
            a, _, _, _, _, _ = polygon_area_centroid_inertia(pts)
            if a <= EPS:
                self.cancel_drawing()
                return
            data = {"x1": s.x(), "y1": s.y(), "x2": e.x(), "y2": e.y()}
            path = QPainterPath()
            poly = QPolygonF(pts)
            path.addPolygon(poly)
            path.closeSubpath()
        else:
            self.cancel_drawing()
            return

        self._add_shape_item(tool, data, path)
        self.cancel_drawing()

    def _add_shape_item(self, shape_type: str, data: dict, path: QPainterPath) -> None:
        item = ShapeItem(shape_type, self.current_sign(), data)
        item.setPath(path)
        self.scene().addItem(item)
        self.main_window.register_shape(item)
        self.main_window.schedule_recompute()

    def set_tool(self, tool: str) -> None:
        self.cancel_drawing()
        self.main_window.current_tool = tool
        cursor = Qt.CursorShape.CrossCursor if tool in {
            "rectangle",
            "circle",
            "ellipse",
            "right_triangle",
            "isosceles_triangle",
            "polygon",
        } else Qt.CursorShape.ArrowCursor
        self.setCursor(QCursor(cursor))
        self.main_window.statusBar().showMessage(f"Tool: {tool.replace('_', ' ').title()}")

    def finish_current_polygon_if_any(self) -> None:
        if self.current_tool() == "polygon":
            self.finish_polygon()

    def selected_shape_items(self) -> List[ShapeItem]:
        selected = []
        for item in self.scene().selectedItems():
            if isinstance(item, ShapeItem):
                selected.append(item)
        return selected


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("2D Section Property CAD")
        self.resize(1560, 980)

        self.current_tool = "select"
        self.current_sign = 1
        self.shape_items: List[ShapeItem] = []
        self.centroid_marker_items: List[QGraphicsItem] = []
        self._recompute_pending = False

        self.scene = GridScene(self)
        self.view = CanvasView(self.scene, self)
        self.setCentralWidget(self.view)

        self._build_toolbar()
        self._build_dock()
        self._build_statusbar()
        self._apply_theme()
        self._setup_shortcuts()

        self.update_results(SectionResult(message="Draw a shape to begin."))

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow { background: #f4f6f8; }
            QToolBar {
                spacing: 6px;
                padding: 6px;
                background: #ffffff;
                border-bottom: 1px solid #d0d7de;
            }
            QToolButton {
                padding: 6px 10px;
                border: 1px solid #cfd8dc;
                border-radius: 8px;
                background: #ffffff;
            }
            QToolButton:checked {
                background: #dbeafe;
                border-color: #60a5fa;
            }
            QDockWidget {
                titlebar-close-icon: none;
                titlebar-normal-icon: none;
            }
            QGroupBox {
                font-weight: 600;
                border: 1px solid #d0d7de;
                border-radius: 10px;
                margin-top: 10px;
                background: #ffffff;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
            }
            QTableWidget {
                background: #ffffff;
                gridline-color: #e5e7eb;
                border: 1px solid #d0d7de;
                border-radius: 8px;
            }
            QLabel {
                color: #1f2937;
            }
            QStatusBar {
                background: #ffffff;
                border-top: 1px solid #d0d7de;
            }
            """
        )

    def _build_toolbar(self) -> None:
        bar = QToolBar("Tools")
        bar.setMovable(False)
        bar.setIconSize(bar.iconSize())
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, bar)

        self.tool_actions = {}

        def add_tool(name: str, label: str, checkable: bool = True):
            action = QAction(label, self)
            action.setCheckable(checkable)
            action.triggered.connect(lambda checked=False, n=name: self.select_tool(n))
            bar.addAction(action)
            self.tool_actions[name] = action
            return action

        add_tool("select", "Select", True)
        bar.addSeparator()
        add_tool("rectangle", "Rectangle")
        add_tool("circle", "Circle")
        add_tool("ellipse", "Ellipse")
        add_tool("right_triangle", "Right Triangle")
        add_tool("isosceles_triangle", "Isosceles Triangle")
        add_tool("polygon", "Polygon")
        bar.addSeparator()

        self.union_action = QAction("Add Shape", self)
        self.union_action.setCheckable(True)
        self.union_action.setChecked(True)
        self.union_action.triggered.connect(lambda: self.set_sign_mode(1))
        bar.addAction(self.union_action)

        self.cutout_action = QAction("Subtract Shape", self)
        self.cutout_action.setCheckable(True)
        self.cutout_action.triggered.connect(lambda: self.set_sign_mode(-1))
        bar.addAction(self.cutout_action)

        bar.addSeparator()

        delete_action = QAction("Delete Selected", self)
        delete_action.triggered.connect(self.delete_selected_shapes)
        bar.addAction(delete_action)

        clear_action = QAction("Clear Canvas", self)
        clear_action.triggered.connect(self.clear_canvas)
        bar.addAction(clear_action)

        calc_action = QAction("Calculate", self)
        calc_action.triggered.connect(self.compute_and_update)
        bar.addAction(calc_action)

        center_action = QAction("Zoom Fit", self)
        center_action.triggered.connect(self.fit_canvas)
        bar.addAction(center_action)

        self.tool_actions["select"].setChecked(True)

    def _build_dock(self) -> None:
        dock = QDockWidget("Section Properties", self)
        dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        mode_box = QGroupBox("Drawing Settings")
        mode_layout = QFormLayout(mode_box)
        self.grid_spin = QSpinBox()
        self.grid_spin.setRange(2, 200)
        self.grid_spin.setValue(int(self.scene.grid_size))
        self.grid_spin.valueChanged.connect(self.on_grid_changed)
        mode_layout.addRow("Grid spacing", self.grid_spin)

        self.snap_checkbox = QCheckBox("Enable snapping")
        self.snap_checkbox.setChecked(True)
        mode_layout.addRow("", self.snap_checkbox)

        self.auto_calc_checkbox = QCheckBox("Auto-calculate")
        self.auto_calc_checkbox.setChecked(True)
        mode_layout.addRow("", self.auto_calc_checkbox)

        layout.addWidget(mode_box)

        results_box = QGroupBox("Calculated Properties")
        results_layout = QVBoxLayout(results_box)
        self.results_table = QTableWidget(0, 2)
        self.results_table.setHorizontalHeaderLabels(["Property", "Value"])
        self.results_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.results_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.results_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        results_layout.addWidget(self.results_table)
        layout.addWidget(results_box, 1)

        shapes_box = QGroupBox("Shapes")
        shapes_layout = QVBoxLayout(shapes_box)
        self.shapes_table = QTableWidget(0, 3)
        self.shapes_table.setHorizontalHeaderLabels(["Type", "Sign", "Status"])
        self.shapes_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.shapes_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.shapes_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.shapes_table.verticalHeader().setVisible(False)
        self.shapes_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.shapes_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        shapes_layout.addWidget(self.shapes_table)
        layout.addWidget(shapes_box, 1)

        buttons_row = QHBoxLayout()
        calc_btn = QPushButton("Calculate")
        calc_btn.clicked.connect(self.compute_and_update)
        buttons_row.addWidget(calc_btn)

        fit_btn = QPushButton("Fit View")
        fit_btn.clicked.connect(self.fit_canvas)
        buttons_row.addWidget(fit_btn)
        layout.addLayout(buttons_row)

        dock.setWidget(panel)

    def _build_statusbar(self) -> None:
        bar = QStatusBar()
        self.setStatusBar(bar)
        self.coord_label = QLabel("x: 0.00, y: 0.00")
        self.tool_label = QLabel("Tool: Select")
        bar.addPermanentWidget(self.tool_label)
        bar.addPermanentWidget(self.coord_label)

    def _setup_shortcuts(self) -> None:
        self.addAction(self._shortcut_action("Ctrl+1", lambda: self.select_tool("select")))
        self.addAction(self._shortcut_action("Ctrl+2", lambda: self.select_tool("rectangle")))
        self.addAction(self._shortcut_action("Ctrl+3", lambda: self.select_tool("circle")))
        self.addAction(self._shortcut_action("Ctrl+4", lambda: self.select_tool("ellipse")))
        self.addAction(self._shortcut_action("Ctrl+5", lambda: self.select_tool("right_triangle")))
        self.addAction(self._shortcut_action("Ctrl+6", lambda: self.select_tool("isosceles_triangle")))
        self.addAction(self._shortcut_action("Ctrl+7", lambda: self.select_tool("polygon")))
        self.addAction(self._shortcut_action("Del", self.delete_selected_shapes))
        self.addAction(self._shortcut_action("Ctrl+L", self.clear_canvas))
        self.addAction(self._shortcut_action("Ctrl+R", self.compute_and_update))

    def _shortcut_action(self, shortcut: str, callback):
        act = QAction(self)
        act.setShortcut(QKeySequence(shortcut))
        act.triggered.connect(callback)
        return act

    def on_grid_changed(self, value: int) -> None:
        self.scene.grid_size = float(value)
        self.scene.update()
        if self.auto_calc_checkbox.isChecked():
            self.schedule_recompute()

    def set_sign_mode(self, sign: int) -> None:
        self.current_sign = 1 if sign >= 0 else -1
        self.union_action.setChecked(self.current_sign > 0)
        self.cutout_action.setChecked(self.current_sign < 0)
        mode = "Add Shape" if self.current_sign > 0 else "Subtract Shape"
        self.statusBar().showMessage(f"Mode: {mode}")

    def select_tool(self, tool: str) -> None:
        for k, a in self.tool_actions.items():
            a.setChecked(k == tool)
        self.view.set_tool(tool)
        self.tool_label.setText(f"Tool: {tool.replace('_', ' ').title()}")
        if tool == "select":
            self.view.setCursor(Qt.CursorShape.ArrowCursor)
        else:
            self.view.setCursor(Qt.CursorShape.CrossCursor)

    def register_shape(self, item: ShapeItem) -> None:
        self.shape_items.append(item)
        self._refresh_shapes_table()

    def unregister_shape(self, item: ShapeItem) -> None:
        if item in self.shape_items:
            self.shape_items.remove(item)
        self._refresh_shapes_table()

    def _refresh_shapes_table(self) -> None:
        self.shapes_table.setRowCount(0)
        for i, item in enumerate(self.shape_items):
            row = self.shapes_table.rowCount()
            self.shapes_table.insertRow(row)
            self.shapes_table.setItem(row, 0, QTableWidgetItem(item.shape_type.replace("_", " ").title()))
            self.shapes_table.setItem(row, 1, QTableWidgetItem("+" if item.sign > 0 else "−"))
            status = "Selected" if item.isSelected() else "Ready"
            self.shapes_table.setItem(row, 2, QTableWidgetItem(status))

    def update_cursor_coords(self, scene_pos: QPointF) -> None:
        self.coord_label.setText(f"x: {scene_pos.x():.2f}, y: {scene_pos.y():.2f}")

    def clear_canvas(self) -> None:
        for item in list(self.shape_items):
            self.scene.removeItem(item)
        self.shape_items.clear()
        self._clear_centroid_marker()
        self._refresh_shapes_table()
        self.update_results(SectionResult(message="Canvas cleared."))
        self.scene.update()

    def delete_selected_shapes(self) -> None:
        selected = self.view.selected_shape_items()
        if not selected:
            return
        for item in selected:
            self.scene.removeItem(item)
            self.unregister_shape(item)
        self.schedule_recompute()

    def fit_canvas(self) -> None:
        self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def _clear_centroid_marker(self) -> None:
        for item in self.centroid_marker_items:
            self.scene.removeItem(item)
        self.centroid_marker_items.clear()

    def _draw_centroid_marker(self, cx: float, cy: float) -> None:
        self._clear_centroid_marker()
        size = 18.0
        pen = QPen(QColor(200, 20, 20), 2.0)
        pen.setCosmetic(True)

        h1 = self.scene.addLine(cx - size, cy, cx + size, cy, pen)
        h2 = self.scene.addLine(cx, cy - size, cx, cy + size, pen)
        for item in (h1, h2):
            item.setZValue(10.0)
            self.centroid_marker_items.append(item)

    def schedule_recompute(self) -> None:
        if self._recompute_pending:
            return
        self._recompute_pending = True
        QApplication.instance().processEvents()
        self._recompute_pending = False
        if self.auto_calc_checkbox.isChecked():
            self.compute_and_update()

    def compute_and_update(self) -> None:
        result = self.compute_section_properties()
        self.update_results(result)

    def compute_section_properties(self) -> SectionResult:
        if not self.shape_items:
            self._clear_centroid_marker()
            return SectionResult(message="No shapes on canvas.")

        signed_area = 0.0
        sx = 0.0
        sy = 0.0
        shapes_data = []

        for item in self.shape_items:
            a, cx, cy, ixx_c, iyy_c, ixy_c = item.composite_properties()
            if abs(a) <= EPS:
                continue
            shapes_data.append((a, cx, cy, ixx_c, iyy_c, ixy_c))
            signed_area += a
            sx += a * cx
            sy += a * cy

        if signed_area <= EPS:
            self._clear_centroid_marker()
            return SectionResult(message="Error: Total Area cannot be zero or negative", valid=False)

        cx_total = sx / signed_area
        cy_total = sy / signed_area

        ix_origin = 0.0
        iy_origin = 0.0
        ixy_origin = 0.0
        for a, cx, cy, ixx_c, iyy_c, ixy_c in shapes_data:
            dx = cx - cx_total
            dy = cy - cy_total
            ix_origin += ixx_c + a * (cy ** 2)
            iy_origin += iyy_c + a * (cx ** 2)
            ixy_origin += ixy_c + a * (cx * cy)

        ix_c = ix_origin - signed_area * (cy_total ** 2)
        iy_c = iy_origin - signed_area * (cx_total ** 2)
        ixy_c = ixy_origin - signed_area * cx_total * cy_total

        j = ix_c + iy_c

        avg = 0.5 * (ix_c + iy_c)
        rad = math.sqrt(max(0.0, ((ix_c - iy_c) / 2.0) ** 2 + ixy_c ** 2))
        i_max = avg + rad
        i_min = avg - rad

        if abs(ix_c - iy_c) <= EPS and abs(ixy_c) <= EPS:
            theta_deg = 0.0
        else:
            theta = 0.5 * math.atan2(-2.0 * ixy_c, iy_c - ix_c)
            theta_deg = math.degrees(theta)

        self._draw_centroid_marker(cx_total, cy_total)

        return SectionResult(
            area=signed_area,
            cx=cx_total,
            cy=cy_total,
            ix=ix_c,
            iy=iy_c,
            ixy=ixy_c,
            j=j,
            i_max=i_max,
            i_min=i_min,
            theta_deg=theta_deg,
            valid=True,
            message="Section properties updated successfully.",
        )

    def update_results(self, result: SectionResult) -> None:
        rows = []

        if result.valid:
            rows.extend(
                [
                    ("Area A", f"{result.area:.6f}"),
                    ("Centroid x_c", f"{result.cx:.6f}"),
                    ("Centroid y_c", f"{result.cy:.6f}"),
                    ("I_x (centroidal)", f"{result.ix:.6f}"),
                    ("I_y (centroidal)", f"{result.iy:.6f}"),
                    ("I_xy (centroidal)", f"{result.ixy:.6f}"),
                    ("Polar Moment J", f"{result.j:.6f}"),
                    ("I_max", f"{result.i_max:.6f}"),
                    ("I_min", f"{result.i_min:.6f}"),
                    ("Principal Angle θ (deg)", f"{result.theta_deg:.6f}"),
                ]
            )
        else:
            rows.append(("Status", result.message or "Unable to compute section properties."))

        self.results_table.setRowCount(0)
        for prop, value in rows:
            row = self.results_table.rowCount()
            self.results_table.insertRow(row)
            self.results_table.setItem(row, 0, QTableWidgetItem(prop))
            self.results_table.setItem(row, 1, QTableWidgetItem(value))

        self.statusBar().showMessage(result.message or "Ready", 4000)

    def closeEvent(self, event):
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("2D Section Property CAD")
    app.setOrganizationName("OpenAI")
    font = QFont("Segoe UI", 10)
    app.setFont(font)
    win = MainWindow()
    win.show()
    win.fit_canvas()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
