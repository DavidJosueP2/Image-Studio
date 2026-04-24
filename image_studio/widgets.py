from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget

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
        self.setMinimumHeight(150)
        self._accent = QColor(accent_color)
        self._base_histogram = np.zeros(256, dtype=np.float32)
        self._adjusted_histogram = np.zeros(256, dtype=np.float32)

    def set_histograms(self, base_histogram: np.ndarray, adjusted_histogram: np.ndarray) -> None:
        self._base_histogram = base_histogram
        self._adjusted_histogram = adjusted_histogram
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        outer_rect = self.rect().adjusted(4, 4, -4, -4)
        plot_rect = self._plot_rect()

        painter.fillRect(outer_rect, QColor("#241a12"))
        painter.setPen(QPen(QColor("#8a6740"), 1))
        painter.drawRect(QRectF(outer_rect))

        max_value = max(
            float(self._base_histogram.max()),
            float(self._adjusted_histogram.max()),
            1.0,
        )

        self._draw_histogram(
            painter,
            plot_rect,
            self._base_histogram,
            QColor("#aa8b65"),
            max_value,
            0.35,
        )
        self._draw_histogram(
            painter,
            plot_rect,
            self._adjusted_histogram,
            self._accent,
            max_value,
            0.95,
        )
        self._draw_axis_labels(painter, plot_rect)

    def _draw_histogram(
        self,
        painter: QPainter,
        plot_rect: QRectF,
        histogram: np.ndarray,
        color: QColor,
        max_value: float,
        opacity: float,
    ) -> None:
        painter.save()
        color = QColor(color)
        color.setAlphaF(opacity)
        pen = QPen(color, 1.6)
        painter.setPen(pen)

        path = QPainterPath()
        path.moveTo(plot_rect.bottomLeft())
        for value in range(256):
            x = self._value_to_x(value, plot_rect)
            bar_height = (histogram[value] / max_value) * plot_rect.height()
            path.lineTo(QPointF(x, plot_rect.bottom() - bar_height))
        path.lineTo(plot_rect.bottomRight())
        path.closeSubpath()

        fill = QColor(color)
        fill.setAlphaF(opacity * 0.3)
        painter.fillPath(path, fill)
        painter.drawPath(path)
        painter.restore()

    def _draw_axis_labels(self, painter: QPainter, plot_rect: QRectF) -> None:
        painter.setPen(QColor("#ead8bd"))
        painter.drawText(
            QRectF(plot_rect.left(), plot_rect.bottom() + 2, 24, 16),
            Qt.AlignLeft,
            "0",
        )
        painter.drawText(
            QRectF(plot_rect.right() - 24, plot_rect.bottom() + 2, 24, 16),
            Qt.AlignRight,
            "255",
        )

    @staticmethod
    def _value_to_x(value: int, plot_rect: QRectF) -> float:
        return plot_rect.left() + (plot_rect.width() * value / 255.0)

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
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        title = QLabel(f"Histograma {channel_data['name']}")
        title.setObjectName("cardTitle")
        layout.addWidget(title)

        self.histogram_view = HistogramView(channel_data["color"])
        layout.addWidget(self.histogram_view)

        self.min_row = self._build_slider_row("Min entrada", 0, 254, 0)
        self.max_row = self._build_slider_row("Max entrada", 1, 255, 255)
        layout.addLayout(self._row_layout(self.min_row))
        layout.addLayout(self._row_layout(self.max_row))

        self.info_label = QLabel("Mueve min y max para estirar el contraste.")
        self.info_label.setObjectName("caption")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        self.reset_button = QPushButton("Reset canal")
        self.reset_button.setObjectName("secondaryButton")
        self.reset_button.clicked.connect(self.reset_defaults)
        layout.addWidget(self.reset_button)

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
