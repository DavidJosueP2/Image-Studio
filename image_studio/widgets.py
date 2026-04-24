from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSlider, QStyle, QVBoxLayout, QWidget

from .processing import ChannelSettings


CHANNEL_UI = {
    "R": {"name": "Rojo", "color": "#ef4444"},
    "G": {"name": "Verde", "color": "#22c55e"},
    "B": {"name": "Azul", "color": "#3b82f6"},
}


def numpy_to_pixmap(image: np.ndarray) -> QPixmap:
    array = np.ascontiguousarray(image)
    if array.ndim == 2:
        height, width = array.shape
        qimage = QImage(
            array.data,
            width,
            height,
            array.strides[0],
            QImage.Format.Format_Grayscale8,
        )
        return QPixmap.fromImage(qimage.copy())

    height, width, _ = array.shape
    qimage = QImage(
        array.data,
        width,
        height,
        array.strides[0],
        QImage.Format.Format_RGB888,
    )
    return QPixmap.fromImage(qimage.copy())


class AspectRatioLabel(QLabel):
    def __init__(self, empty_text: str = "Sin imagen") -> None:
        super().__init__(empty_text)
        self._base_pixmap: QPixmap | None = None
        self._empty_text = empty_text
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.setMinimumHeight(180)
        self.setObjectName("imageLabel")

    def set_pixmap(self, pixmap: QPixmap | None) -> None:
        self._base_pixmap = pixmap
        if pixmap is None:
            self.setText(self._empty_text)
            self.setPixmap(QPixmap())
            return

        self.setText("")
        self._apply_scaled_pixmap()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._apply_scaled_pixmap()

    def _apply_scaled_pixmap(self) -> None:
        if self._base_pixmap is None:
            return
        scaled = self._base_pixmap.scaled(
            self.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.setPixmap(scaled)


class ImageCard(QFrame):
    def __init__(self, title: str, minimum_height: int = 260) -> None:
        super().__init__()
        self.setObjectName("card")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("cardTitle")
        layout.addWidget(self.title_label)

        self.image_label = AspectRatioLabel()
        self.image_label.setMinimumHeight(minimum_height)
        layout.addWidget(self.image_label, 1)

        self.caption_label = QLabel("Esperando imagen")
        self.caption_label.setObjectName("caption")
        self.caption_label.setWordWrap(True)
        layout.addWidget(self.caption_label)

    def set_image(self, image: np.ndarray | None, caption: str = "") -> None:
        pixmap = None if image is None else numpy_to_pixmap(image)
        self.image_label.set_pixmap(pixmap)
        self.caption_label.setText(caption or " ")


class HistogramView(QWidget):
    def __init__(self, accent_color: str) -> None:
        super().__init__()
        self.setMinimumHeight(210)
        self._accent = QColor(accent_color)
        self._base_histogram = np.zeros(256, dtype=np.float32)
        self._adjusted_histogram = np.zeros(256, dtype=np.float32)
        self._view_min = 0.0
        self._view_max = 255.0
        self._view_count_min = 0.0
        self._view_count_max: float | None = None
        self._selection_start: QPointF | None = None
        self._selection_end: QPointF | None = None
        self._pan_start: QPointF | None = None
        self._pan_start_min = 0.0
        self._pan_start_max = 255.0
        self._pan_start_count_min = 0.0
        self._pan_start_count_max = 1.0
        self.setMouseTracking(True)
        self.setToolTip(
            "Arrastra un rectangulo para ampliar. Rueda para zoom, boton derecho "
            "para mover y doble clic para reiniciar."
        )

    def set_histograms(self, base_histogram: np.ndarray, adjusted_histogram: np.ndarray) -> None:
        self._base_histogram = base_histogram
        self._adjusted_histogram = adjusted_histogram
        self.update()

    def reset_view(self) -> None:
        self._view_min = 0.0
        self._view_max = 255.0
        self._view_count_min = 0.0
        self._view_count_max = None
        self._selection_start = None
        self._selection_end = None
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        outer_rect = self.rect().adjusted(4, 4, -4, -4)
        plot_rect = self._plot_rect()

        painter.fillRect(outer_rect, QColor("#241a12"))

        min_count, max_count = self._visible_count_range()

        self._draw_histogram(
            painter,
            plot_rect,
            self._base_histogram,
            QColor("#aa8b65"),
            min_count,
            max_count,
            0.35,
        )
        self._draw_histogram(
            painter,
            plot_rect,
            self._adjusted_histogram,
            self._accent,
            min_count,
            max_count,
            0.95,
        )
        self._draw_axis_labels(painter, plot_rect, min_count, max_count)
        self._draw_selection(painter, plot_rect)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        plot_rect = self._plot_rect()
        position = event.position()
        if not plot_rect.contains(position):
            return

        if event.button() == Qt.MouseButton.LeftButton:
            clipped = self._clipped_point(position, plot_rect)
            self._selection_start = clipped
            self._selection_end = clipped
            self.update()
            return

        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            min_count, max_count = self._visible_count_range()
            self._pan_start = position
            self._pan_start_min = self._view_min
            self._pan_start_max = self._view_max
            self._pan_start_count_min = min_count
            self._pan_start_count_max = max_count

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        plot_rect = self._plot_rect()

        if self._selection_start is not None:
            self._selection_end = self._clipped_point(event.position(), plot_rect)
            self.update()
            return

        if self._pan_start is not None and event.buttons() & (
            Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton
        ):
            span = self._pan_start_max - self._pan_start_min
            count_span = self._pan_start_count_max - self._pan_start_count_min
            if span >= 255.0 and self._view_count_max is None:
                return
            delta_x = event.position().x() - self._pan_start.x()
            delta_y = event.position().y() - self._pan_start.y()
            delta_value = delta_x / max(plot_rect.width(), 1.0) * span
            delta_count = delta_y / max(plot_rect.height(), 1.0) * count_span
            self._set_visible_range(
                self._pan_start_min - delta_value,
                self._pan_start_max - delta_value,
                self._pan_start_count_min + delta_count,
                self._pan_start_count_max + delta_count,
            )

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._selection_start is not None:
            plot_rect = self._plot_rect()
            selection = self._selection_rect(plot_rect)
            self._selection_start = None
            self._selection_end = None

            if selection.width() >= 6.0 and selection.height() >= 6.0:
                start_value = self._x_to_value(selection.left(), plot_rect)
                end_value = self._x_to_value(selection.right(), plot_rect)
                min_count = self._y_to_count(selection.bottom(), plot_rect)
                max_count = self._y_to_count(selection.top(), plot_rect)
                self._set_visible_range(start_value, end_value, min_count, max_count)
            else:
                self.update()
            return

        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._pan_start = None

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if self._plot_rect().contains(event.position()):
            self.reset_view()

    def wheelEvent(self, event) -> None:  # noqa: N802
        plot_rect = self._plot_rect()
        if not plot_rect.contains(event.position()):
            return

        delta = event.angleDelta().y()
        if delta == 0:
            return

        factor = 0.82 if delta > 0 else 1.22
        center = self._x_to_value(event.position().x(), plot_rect)
        count_center = self._y_to_count(event.position().y(), plot_rect)
        min_count, max_count = self._visible_count_range()
        new_min = center - (center - self._view_min) * factor
        new_max = center + (self._view_max - center) * factor
        new_count_min = count_center - (count_center - min_count) * factor
        new_count_max = count_center + (max_count - count_center) * factor
        self._set_visible_range(new_min, new_max, new_count_min, new_count_max)
        event.accept()

    def _draw_histogram(
        self,
        painter: QPainter,
        plot_rect: QRectF,
        histogram: np.ndarray,
        color: QColor,
        min_count: float,
        max_count: float,
        opacity: float,
    ) -> None:
        painter.save()
        painter.setClipRect(plot_rect)
        color = QColor(color)
        color.setAlphaF(opacity)
        pen = QPen(color, 1.6)
        painter.setPen(pen)

        path = QPainterPath()
        path.moveTo(plot_rect.bottomLeft())
        first_value = max(0, int(np.floor(self._view_min)))
        last_value = min(255, int(np.ceil(self._view_max)))
        for value in range(first_value, last_value + 1):
            x = self._value_to_x(value, plot_rect)
            x = float(np.clip(x, plot_rect.left(), plot_rect.right()))
            y = self._count_to_y(float(histogram[value]), plot_rect, min_count, max_count)
            y = float(np.clip(y, plot_rect.top(), plot_rect.bottom()))
            path.lineTo(QPointF(x, y))
        path.lineTo(plot_rect.bottomRight())
        path.closeSubpath()

        fill = QColor(color)
        fill.setAlphaF(opacity * 0.3)
        painter.fillPath(path, fill)
        painter.drawPath(path)
        painter.restore()

    def _draw_axis_labels(
        self,
        painter: QPainter,
        plot_rect: QRectF,
        min_count: float,
        max_count: float,
    ) -> None:
        painter.setPen(QColor("#ead8bd"))
        painter.drawText(
            QRectF(plot_rect.left(), plot_rect.bottom() + 2, 24, 16),
            Qt.AlignLeft,
            str(int(round(self._view_min))),
        )
        painter.drawText(
            QRectF(plot_rect.right() - 24, plot_rect.bottom() + 2, 24, 16),
            Qt.AlignRight,
            str(int(round(self._view_max))),
        )
        painter.drawText(
            QRectF(plot_rect.left(), plot_rect.top() - 2, 72, 16),
            Qt.AlignLeft | Qt.AlignTop,
            str(int(round(max_count))),
        )
        if min_count > 0.0:
            painter.drawText(
                QRectF(plot_rect.right() - 72, plot_rect.top() - 2, 72, 16),
                Qt.AlignRight | Qt.AlignTop,
                str(int(round(min_count))),
            )

    def _draw_selection(self, painter: QPainter, plot_rect: QRectF) -> None:
        if self._selection_start is None or self._selection_end is None:
            return

        selection_rect = self._selection_rect(plot_rect)
        painter.fillRect(selection_rect, QColor(255, 250, 241, 58))
        painter.setPen(QPen(QColor("#fffaf1"), 1))
        painter.drawRect(selection_rect)

    def _value_to_x(self, value: float, plot_rect: QRectF) -> float:
        span = max(self._view_max - self._view_min, 1.0)
        return plot_rect.left() + (plot_rect.width() * (value - self._view_min) / span)

    def _x_to_value(self, position_x: float, plot_rect: QRectF) -> float:
        ratio = (position_x - plot_rect.left()) / max(plot_rect.width(), 1.0)
        return self._view_min + float(np.clip(ratio, 0.0, 1.0)) * (
            self._view_max - self._view_min
        )

    def _count_to_y(
        self,
        count: float,
        plot_rect: QRectF,
        min_count: float,
        max_count: float,
    ) -> float:
        span = max(max_count - min_count, 1.0)
        return plot_rect.bottom() - (plot_rect.height() * (count - min_count) / span)

    def _y_to_count(self, position_y: float, plot_rect: QRectF) -> float:
        min_count, max_count = self._visible_count_range()
        ratio = (plot_rect.bottom() - position_y) / max(plot_rect.height(), 1.0)
        return min_count + float(np.clip(ratio, 0.0, 1.0)) * (max_count - min_count)

    def _set_visible_range(
        self,
        min_value: float,
        max_value: float,
        min_count: float,
        max_count: float,
    ) -> None:
        min_value, max_value = sorted((float(min_value), float(max_value)))
        span = max_value - min_value

        full_count_max = self._histogram_max_for_range(min_value, max_value)
        min_count, max_count = sorted((float(min_count), float(max_count)))
        count_span = max_count - min_count

        if span >= 255.0 and min_count <= 0.0 and max_count >= full_count_max:
            self.reset_view()
            return

        min_span = 3.0
        if span < min_span:
            center = (min_value + max_value) / 2.0
            min_value = center - (min_span / 2.0)
            max_value = center + (min_span / 2.0)
            span = min_span

        if min_value < 0.0:
            min_value = 0.0
            max_value = span
        if max_value > 255.0:
            max_value = 255.0
            min_value = 255.0 - span

        count_span = max_count - min_count
        min_count_span = max(1.0, full_count_max * 0.02)
        if count_span < min_count_span:
            center = (min_count + max_count) / 2.0
            min_count = center - (min_count_span / 2.0)
            max_count = center + (min_count_span / 2.0)
            count_span = min_count_span

        if min_count < 0.0:
            max_count -= min_count
            min_count = 0.0
        if max_count > full_count_max:
            min_count -= max_count - full_count_max
            max_count = full_count_max
        if count_span >= full_count_max:
            min_count = 0.0
            max_count = full_count_max
        else:
            min_count = max(0.0, min_count)
            max_count = min(full_count_max, max_count)

        self._view_min = max(0.0, min_value)
        self._view_max = min(255.0, max_value)
        self._view_count_min = min_count
        self._view_count_max = max_count
        self.update()

    def _selection_rect(self, plot_rect: QRectF) -> QRectF:
        if self._selection_start is None:
            return QRectF()

        end = self._selection_end or self._selection_start
        start = self._clipped_point(self._selection_start, plot_rect)
        end = self._clipped_point(end, plot_rect)
        return QRectF(start, end).normalized()

    @staticmethod
    def _clipped_point(point: QPointF, plot_rect: QRectF) -> QPointF:
        return QPointF(
            float(np.clip(point.x(), plot_rect.left(), plot_rect.right())),
            float(np.clip(point.y(), plot_rect.top(), plot_rect.bottom())),
        )

    def _visible_count_range(self) -> tuple[float, float]:
        return self._view_count_min, self._view_count_max or self._visible_histogram_max()

    def _visible_histogram_max(self) -> float:
        return self._histogram_max_for_range(self._view_min, self._view_max)

    def _histogram_max_for_range(self, min_value: float, max_value: float) -> float:
        first_value = max(0, int(np.floor(min_value)))
        last_value = min(255, int(np.ceil(max_value))) + 1
        base_visible = self._base_histogram[first_value:last_value]
        adjusted_visible = self._adjusted_histogram[first_value:last_value]
        return max(
            float(base_visible.max()) if base_visible.size else 0.0,
            float(adjusted_visible.max()) if adjusted_visible.size else 0.0,
            1.0,
        )

    def _plot_rect(self) -> QRectF:
        outer_rect = QRectF(self.rect().adjusted(4, 4, -4, -4))
        return outer_rect.adjusted(10, 10, -10, -18)


@dataclass(slots=True)
class SliderRow:
    label: QLabel
    slider: QSlider
    value: QLabel


class ChannelControlCard(QFrame):
    settingsChanged = Signal(str, object)

    def __init__(self, channel_key: str) -> None:
        super().__init__()
        self.channel_key = channel_key
        channel_data = CHANNEL_UI[channel_key]
        self.setObjectName("card")
        self._default_min = 0
        self._default_max = 255

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(9)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(8)

        title = QLabel(f"Histograma {channel_data['name']}")
        title.setObjectName("cardTitle")
        title_row.addWidget(title, 1)

        self.reset_button = QPushButton()
        self.reset_button.setObjectName("iconButton")
        self.reset_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload)
        )
        self.reset_button.setIconSize(QSize(17, 17))
        self.reset_button.setFixedSize(QSize(30, 30))
        self.reset_button.setToolTip("Reiniciar canal")
        self.reset_button.clicked.connect(lambda: self.reset_defaults())
        title_row.addWidget(self.reset_button)
        layout.addLayout(title_row)

        self.histogram_view = HistogramView(channel_data["color"])
        layout.addWidget(self.histogram_view, 1)

        self.min_row = self._build_slider_row("Min entrada", 0, 254, 0)
        self.max_row = self._build_slider_row("Max entrada", 1, 255, 255)
        layout.addLayout(self._row_layout(self.min_row))
        layout.addLayout(self._row_layout(self.max_row))

        self.info_label = QLabel("Mueve min y max para estirar el contraste.")
        self.info_label.setObjectName("caption")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        self.min_row.slider.valueChanged.connect(self._on_min_changed)
        self.max_row.slider.valueChanged.connect(self._on_max_changed)
        self._refresh_labels()

    def set_histograms(self, base_histogram: np.ndarray, adjusted_histogram: np.ndarray) -> None:
        self.histogram_view.set_histograms(base_histogram, adjusted_histogram)

    def set_auto_range(self, min_value: int, max_value: int, emit_change: bool = False) -> None:
        self._default_min = int(np.clip(min_value, 0, 254))
        self._default_max = int(np.clip(max(max_value, self._default_min + 1), 1, 255))
        self.min_row.slider.blockSignals(True)
        self.max_row.slider.blockSignals(True)
        self.min_row.slider.setValue(self._default_min)
        self.max_row.slider.setValue(self._default_max)
        self.min_row.slider.blockSignals(False)
        self.max_row.slider.blockSignals(False)
        self._refresh_labels()
        self.histogram_view.reset_view()
        if emit_change:
            self._emit_settings_changed()

    def set_stretch_info(
        self,
        original_min: int,
        original_max: int,
        min_value: int,
        max_value: int,
        output_min: int,
        output_max: int,
    ) -> None:
        self.info_label.setText(
            f"Original: {original_min}-{original_max} | "
            f"Aplicado: {min_value}-{max_value} | "
            f"Salida: min={output_min}, max={output_max}"
        )

    def reset_defaults(self, emit_change: bool = True) -> None:
        self.set_auto_range(self._default_min, self._default_max, emit_change=emit_change)

    def current_settings(self) -> ChannelSettings:
        return ChannelSettings(
            min_input=self.min_row.slider.value(),
            max_input=self.max_row.slider.value(),
        )

    def _on_min_changed(self, value: int) -> None:
        if value >= self.max_row.slider.value():
            self.max_row.slider.blockSignals(True)
            self.max_row.slider.setValue(min(255, value + 1))
            self.max_row.slider.blockSignals(False)
        self._refresh_labels()
        self._emit_settings_changed()

    def _on_max_changed(self, value: int) -> None:
        if value <= self.min_row.slider.value():
            self.min_row.slider.blockSignals(True)
            self.min_row.slider.setValue(max(0, value - 1))
            self.min_row.slider.blockSignals(False)
        self._refresh_labels()
        self._emit_settings_changed()

    def _emit_settings_changed(self) -> None:
        self.settingsChanged.emit(self.channel_key, self.current_settings())

    def _refresh_labels(self) -> None:
        self.min_row.value.setText(str(self.min_row.slider.value()))
        self.max_row.value.setText(str(self.max_row.slider.value()))

    @staticmethod
    def _build_slider_row(label_text: str, minimum: int, maximum: int, value: int) -> SliderRow:
        label = QLabel(label_text)
        label.setObjectName("controlLabel")
        slider = QSlider(Qt.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(value)
        slider.setSingleStep(1)
        value_label = QLabel(str(value))
        value_label.setObjectName("valuePill")
        value_label.setAlignment(Qt.AlignCenter)
        value_label.setMinimumWidth(44)
        return SliderRow(label=label, slider=slider, value=value_label)

    @staticmethod
    def _row_layout(row: SliderRow) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(row.label)
        layout.addWidget(row.slider, 1)
        layout.addWidget(row.value)
        return layout
