from __future__ import annotations

from time import perf_counter
from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .processing import (
    ChannelSettings,
    CropSettings,
    apply_tonal_remap,
    colorize_channel,
    compute_histogram,
    crop_with_mask,
    load_image_rgb,
    merge_rgb_channels,
    save_image,
    split_rgb_channels,
    to_binary_black_white,
)
from .widgets import CHANNEL_UI, ChannelControlCard, ImageCard


class ImageStudioWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Image Studio RGB")
        self.resize(1320, 860)

        self.loaded_path: Path | None = None
        self.original_image: np.ndarray | None = None
        self.original_channels: dict[str, np.ndarray] = {}
        self.original_histograms: dict[str, np.ndarray] = {}
        self.modified_channels: dict[str, np.ndarray] = {}
        self.reconstructed_image: np.ndarray | None = None
        self.masked_image: np.ndarray | None = None
        self.binary_image: np.ndarray | None = None
        self.cropped_image: np.ndarray | None = None
        self._suspend_processing = False

        self.processing_timer = QTimer(self)
        self.processing_timer.setInterval(30)
        self.processing_timer.setSingleShot(True)
        self.processing_timer.timeout.connect(self.process_pipeline)

        self._build_ui()
        self._reset_processing_controls()
        self._apply_styles()
        self._set_ui_enabled(False)

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(18, 18, 18, 18)
        root_layout.setSpacing(18)
        self.setCentralWidget(root)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.NoFrame)
        root_layout.addWidget(self.scroll_area, 1)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(12)
        self.scroll_area.setWidget(content)

        top_images_row = QHBoxLayout()
        top_images_row.setSpacing(12)
        self.original_card = ImageCard("Imagen original", minimum_height=320)
        self.reconstructed_card = ImageCard("Imagen reconstruida en color", minimum_height=320)
        top_images_row.addWidget(self.original_card, 1)
        top_images_row.addWidget(self.reconstructed_card, 1)
        content_layout.addLayout(top_images_row)

        content_layout.addWidget(self._section_label("Canales RGB originales"))
        originals_row = QHBoxLayout()
        originals_row.setSpacing(12)
        self.original_channel_cards: dict[str, ImageCard] = {}
        for channel_key in ("R", "G", "B"):
            card = ImageCard(f"Canal {CHANNEL_UI[channel_key]['name']}", minimum_height=190)
            originals_row.addWidget(card, 1)
            self.original_channel_cards[channel_key] = card
        content_layout.addLayout(originals_row)

        content_layout.addWidget(self._section_label("Histogramas y estiramiento"))
        histograms_row = QHBoxLayout()
        histograms_row.setSpacing(12)
        self.channel_controls: dict[str, ChannelControlCard] = {}
        for channel_key in ("R", "G", "B"):
            control_card = ChannelControlCard(channel_key)
            control_card.settingsChanged.connect(self._on_channel_settings_changed)
            histograms_row.addWidget(control_card, 1)
            self.channel_controls[channel_key] = control_card
        content_layout.addLayout(histograms_row)

        content_layout.addWidget(self._section_label("Canales RGB modificados"))
        modified_row = QHBoxLayout()
        modified_row.setSpacing(12)
        self.modified_channel_cards: dict[str, ImageCard] = {}
        for channel_key in ("R", "G", "B"):
            card = ImageCard(f"Canal {CHANNEL_UI[channel_key]['name']} ajustado", minimum_height=190)
            modified_row.addWidget(card, 1)
            self.modified_channel_cards[channel_key] = card
        content_layout.addLayout(modified_row)

        content_layout.addWidget(self._section_label("Procesamiento posterior"))
        post_row = QHBoxLayout()
        post_row.setSpacing(12)
        self.cropped_card = ImageCard("Imagen recortada", minimum_height=240)
        self.binary_card = ImageCard("Blanco y negro binario", minimum_height=240)
        post_row.addWidget(self.cropped_card, 1)
        post_row.addWidget(self.binary_card, 1)
        content_layout.addLayout(post_row)

        self.side_panel = self._build_side_panel()
        root_layout.addWidget(self.side_panel)

    def _build_side_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("sidePanel")
        panel.setFixedWidth(260)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        panel_title = QLabel("Controles")
        panel_title.setObjectName("panelTitle")
        layout.addWidget(panel_title)

        self.load_button = QPushButton("Cargar imagen")
        self.load_button.setObjectName("primaryButton")
        self.load_button.clicked.connect(self.open_image)
        layout.addWidget(self.load_button)

        self.reset_button = QPushButton("Reiniciar ajustes")
        self.reset_button.setObjectName("secondaryButton")
        self.reset_button.clicked.connect(self.reset_processing)
        layout.addWidget(self.reset_button)

        layout.addWidget(self._separator())
        layout.addWidget(self._section_label("Binaria"))

        self.threshold_slider, self.threshold_value = self._create_side_slider(
            layout,
            "Umbral B/N",
            0,
            255,
            128,
            self._on_binary_control_changed,
        )

        layout.addWidget(self._separator())
        layout.addWidget(self._section_label("Recorte"))

        self.mask_width_slider, self.mask_width_value = self._create_side_slider(
            layout,
            "Mascara X",
            1,
            40,
            8,
            self._on_crop_control_changed,
        )
        self.mask_height_slider, self.mask_height_value = self._create_side_slider(
            layout,
            "Mascara Y",
            1,
            40,
            8,
            self._on_crop_control_changed,
        )

        layout.addWidget(self._separator())
        layout.addWidget(self._section_label("Descarga"))

        self.save_color_button = QPushButton("Guardar color final")
        self.save_color_button.clicked.connect(lambda: self.save_variant("color"))
        self.save_color_button.setObjectName("secondaryButton")
        layout.addWidget(self.save_color_button)

        self.save_binary_button = QPushButton("Guardar binaria")
        self.save_binary_button.clicked.connect(lambda: self.save_variant("binary"))
        self.save_binary_button.setObjectName("secondaryButton")
        layout.addWidget(self.save_binary_button)

        self.save_crop_button = QPushButton("Guardar recortada")
        self.save_crop_button.clicked.connect(lambda: self.save_variant("crop"))
        self.save_crop_button.setObjectName("secondaryButton")
        layout.addWidget(self.save_crop_button)

        layout.addWidget(self._separator())
        layout.addWidget(self._section_label("Estado"))

        self.file_label = QLabel("Archivo: sin cargar")
        self.file_label.setWordWrap(True)
        self.file_label.setObjectName("infoText")
        layout.addWidget(self.file_label)

        self.dimension_label = QLabel("Dimensiones: -")
        self.dimension_label.setObjectName("infoText")
        layout.addWidget(self.dimension_label)

        self.status_label = QLabel("Carga una imagen para comenzar.")
        self.status_label.setWordWrap(True)
        self.status_label.setObjectName("infoText")
        layout.addWidget(self.status_label)

        layout.addStretch(1)
        return panel

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QWidget {
                background: #f4ecde;
                color: #17120d;
                font-size: 10.5pt;
            }
            QMainWindow {
                background: #f4ecde;
            }
            #card, #sidePanel {
                background: #fffaf1;
                border: 1px solid #c8b391;
                border-radius: 6px;
            }
            #sidePanel {
                background: #f8f1e4;
            }
            #cardTitle, #panelTitle {
                font-size: 12pt;
                font-weight: 700;
                letter-spacing: 0.04em;
            }
            #caption, #infoText {
                color: #5a3f23;
            }
            #sectionLabel {
                font-size: 11pt;
                font-weight: 700;
                color: #3b2411;
                margin-left: 2px;
                padding-top: 2px;
            }
            #imageLabel {
                background: #fffdf7;
                border: none;
                border-radius: 4px;
                color: #76553a;
                padding: 10px;
            }
            #primaryButton, #secondaryButton {
                min-height: 42px;
                border-radius: 4px;
                border: 1px solid #7c5b34;
                padding: 0 14px;
                font-weight: 600;
            }
            #primaryButton {
                background: #18392b;
                color: #ffffff;
                border-color: #18392b;
            }
            #primaryButton:hover {
                background: #21523f;
            }
            #secondaryButton {
                background: #fffaf1;
                color: #2f1d10;
            }
            #secondaryButton:hover {
                background: #f3e6d2;
            }
            #iconButton {
                background: transparent;
                border: 1px solid #ceb58d;
                border-radius: 4px;
                padding: 0;
            }
            #iconButton:hover {
                background: #f3e6d2;
            }
            #controlLabel {
                min-width: 112px;
                color: #5a3f23;
            }
            #valuePill {
                background: #efe1c8;
                border: 1px solid #ceb58d;
                border-radius: 3px;
                color: #2f1d10;
                font-weight: 600;
                padding: 4px 8px;
            }
            QSlider::groove:horizontal {
                height: 6px;
                border-radius: 0px;
                background: #cdb797;
            }
            QSlider::handle:horizontal {
                width: 14px;
                margin: -6px 0;
                border-radius: 2px;
                background: #18392b;
                border: 1px solid #0f241b;
            }
            """
        )

    def _set_ui_enabled(self, enabled: bool) -> None:
        for widget in (
            self.reset_button,
            self.save_color_button,
            self.save_binary_button,
            self.save_crop_button,
            self.threshold_slider,
            self.mask_width_slider,
            self.mask_height_slider,
        ):
            widget.setEnabled(enabled)

        for control_card in self.channel_controls.values():
            control_card.setEnabled(enabled)

    def _on_channel_settings_changed(self, channel_key: str, settings: ChannelSettings) -> None:
        del channel_key, settings
        self.schedule_processing("Actualizando estiramiento RGB...")

    def _on_binary_control_changed(self, value: int) -> None:
        del value
        self.threshold_value.setText(str(self.threshold_slider.value()))
        self.schedule_processing("Actualizando imagen binaria...")

    def _on_crop_control_changed(self, value: int) -> None:
        del value
        self.mask_width_value.setText(str(self.mask_width_slider.value()))
        self.mask_height_value.setText(str(self.mask_height_slider.value()))
        self.schedule_processing("Actualizando recorte...")

    def open_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Selecciona una imagen",
            str(self.loaded_path.parent if self.loaded_path else Path.cwd()),
            "Imagenes (*.png *.jpg *.jpeg)",
        )
        if not file_path:
            return

        try:
            image = load_image_rgb(file_path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Error al cargar", str(exc))
            return

        self.loaded_path = Path(file_path)
        self.original_image = image
        self.original_channels = split_rgb_channels(image)
        self.original_histograms = {
            channel_key: compute_histogram(channel)
            for channel_key, channel in self.original_channels.items()
        }

        self._suspend_processing = True
        for control_card in self.channel_controls.values():
            control_card.reset_defaults(emit_change=False)
        self._reset_processing_controls()
        self._suspend_processing = False

        self._set_ui_enabled(True)
        self.file_label.setText(f"Archivo: {self.loaded_path.name}")
        self.dimension_label.setText(
            f"Dimensiones: {image.shape[1]} x {image.shape[0]} px"
        )
        self.original_card.set_image(
            image,
            f"Vista original en RGB | {image.shape[1]} x {image.shape[0]} px",
        )

        for channel_key, channel in self.original_channels.items():
            self.original_channel_cards[channel_key].set_image(
                colorize_channel(channel, channel_key),
                f"Contribucion del canal {CHANNEL_UI[channel_key]['name'].lower()}",
            )
            self.channel_controls[channel_key].set_auto_range(
                int(channel.min()),
                int(channel.max()),
                emit_change=False,
            )
            self.channel_controls[channel_key].set_histograms(
                self.original_histograms[channel_key],
                self.original_histograms[channel_key],
            )

        self.process_pipeline()

    def reset_processing(self) -> None:
        if self.original_image is None:
            return

        self._suspend_processing = True
        for control_card in self.channel_controls.values():
            control_card.reset_defaults(emit_change=False)
        self._reset_processing_controls()
        self._suspend_processing = False
        self.status_label.setText("Ajustes reiniciados. Recalculando pipeline...")
        self.process_pipeline()

    def schedule_processing(self, status_message: str) -> None:
        if self._suspend_processing or self.original_image is None:
            return
        self.status_label.setText(status_message)
        self.processing_timer.start()

    def process_pipeline(self) -> None:
        if self.original_image is None:
            return

        start_time = perf_counter()
        self.modified_channels = {}
        for channel_key, channel in self.original_channels.items():
            settings = self.channel_controls[channel_key].current_settings()
            adjusted_channel = apply_tonal_remap(channel, settings)
            self.modified_channels[channel_key] = adjusted_channel

            adjusted_histogram = compute_histogram(adjusted_channel)
            self.channel_controls[channel_key].set_histograms(
                self.original_histograms[channel_key],
                adjusted_histogram,
            )
            self.channel_controls[channel_key].set_stretch_info(
                int(channel.min()),
                int(channel.max()),
                settings.min_input,
                settings.max_input,
                int(adjusted_channel.min()),
                int(adjusted_channel.max()),
            )
            self.modified_channel_cards[channel_key].set_image(
                colorize_channel(adjusted_channel, channel_key),
                self._channel_caption(channel, adjusted_channel, settings),
            )

        self.reconstructed_image = merge_rgb_channels(self.modified_channels)
        self.masked_image = crop_with_mask(
            self.reconstructed_image,
            self.current_crop_settings(),
        )
        self.binary_image = to_binary_black_white(
            self.masked_image,
            self.threshold_slider.value(),
        )
        self.cropped_image = self.masked_image

        self.reconstructed_card.set_image(
            self.reconstructed_image,
            "Union de los tres canales tras el estiramiento de contraste.",
        )
        self.cropped_card.set_image(
            self.masked_image,
            self._crop_caption(),
        )
        self.binary_card.set_image(
            self.binary_image,
            f"Resultado final: mascara aplicada y umbral = {self.threshold_slider.value()}",
        )
        elapsed_ms = (perf_counter() - start_time) * 1000.0
        self.status_label.setText(f"Pipeline actualizado en {elapsed_ms:.1f} ms.")

    def save_variant(self, variant: str) -> None:
        image_map = {
            "color": self.reconstructed_image,
            "binary": self.binary_image,
            "crop": self.cropped_image,
        }
        image = image_map[variant]
        if image is None:
            QMessageBox.warning(self, "Sin datos", "Primero carga una imagen.")
            return

        default_name = self._default_save_name(variant)
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar resultado",
            str(default_name),
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp)",
        )
        if not file_path:
            return

        try:
            save_image(file_path, image)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Error al guardar", str(exc))
            return

        self.status_label.setText(f"Imagen guardada en {Path(file_path).name}")

    def current_crop_settings(self) -> CropSettings:
        return CropSettings(
            mask_width=self.mask_width_slider.value(),
            mask_height=self.mask_height_slider.value(),
        )

    def _reset_processing_controls(self) -> None:
        self.threshold_slider.blockSignals(True)
        self.threshold_slider.setValue(128)
        self.threshold_slider.blockSignals(False)
        self.threshold_value.setText("128")

        self.mask_width_slider.blockSignals(True)
        self.mask_height_slider.blockSignals(True)
        self.mask_width_slider.setValue(8)
        self.mask_height_slider.setValue(8)
        self.mask_width_slider.blockSignals(False)
        self.mask_height_slider.blockSignals(False)
        self.mask_width_value.setText("8")
        self.mask_height_value.setText("8")

    def _default_save_name(self, variant: str) -> Path:
        base = self.loaded_path.stem if self.loaded_path else "resultado"
        suffix = {
            "color": "_rgb_reconstruida.png",
            "binary": "_binaria.png",
            "crop": "_recortada.png",
        }[variant]
        directory = self.loaded_path.parent if self.loaded_path else Path.cwd()
        return directory / f"{base}{suffix}"

    @staticmethod
    def _channel_caption(channel: np.ndarray, adjusted_channel: np.ndarray, settings: ChannelSettings | None = None) -> str:
        applied_min = int(channel.min()) if settings is None else settings.min_input
        applied_max = int(channel.max()) if settings is None else settings.max_input
        return (
            f"Entrada {applied_min}-{applied_max} | "
            f"Salida {int(adjusted_channel.min())}-{int(adjusted_channel.max())}"
        )

    def _crop_caption(self) -> str:
        settings = self.current_crop_settings()
        return f"Mascara de recorte = {settings.mask_width} x {settings.mask_height}"

    @staticmethod
    def _section_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("sectionLabel")
        return label

    @staticmethod
    def _separator() -> QFrame:
        separator = QFrame()
        separator.setFrameShape(QFrame.HLine)
        separator.setStyleSheet("color: #ceb58d;")
        return separator

    @staticmethod
    def _create_side_slider(
        parent_layout: QVBoxLayout,
        label_text: str,
        minimum: int,
        maximum: int,
        value: int,
        callback,
    ) -> tuple[QSlider, QLabel]:
        label = QLabel(label_text)
        label.setObjectName("controlLabel")
        parent_layout.addWidget(label)

        row = QHBoxLayout()
        row.setSpacing(10)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(value)
        slider.valueChanged.connect(callback)
        row.addWidget(slider, 1)

        value_label = QLabel(str(value))
        value_label.setObjectName("valuePill")
        value_label.setAlignment(Qt.AlignCenter)
        value_label.setMinimumWidth(46)
        row.addWidget(value_label)
        parent_layout.addLayout(row)
        return slider, value_label


def main() -> int:
    app = QApplication.instance() or QApplication([])
    _configure_app_font(app)
    window = ImageStudioWindow()
    window.show()
    return app.exec()


def _configure_app_font(app: QApplication) -> None:
    font_path = Path(__file__).resolve().parents[1] / "Onest" / "Onest-VariableFont_wght.ttf"
    if font_path.exists():
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        if font_id != -1:
            families = QFontDatabase.applicationFontFamilies(font_id)
            if families:
                app.setFont(QFont(families[0], 10))
                return

    app.setFont(QFont("Segoe UI", 10))
