# Image Studio RGB

Aplicacion de escritorio en Python para analisis y mejora de imagenes mediante:

- separacion de canales RGB
- histogramas con estiramiento de contraste por canal
- reconstruccion RGB en tiempo real
- recorte configurable por mascara `X x Y`
- conversion a blanco y negro binario despues de aplicar la mascara
- exportacion de resultados

## Requisitos

- Python 3.10 o superior
- Dependencias del archivo `requirements.txt`

## Instalacion

```bash
python -m pip install -r requirements.txt
```

## Ejecucion

```bash
python main.py
```

## Flujo de trabajo

1. Carga una imagen PNG, JPG o JPEG.
2. Observa los canales RGB originales y sus histogramas.
3. Ajusta `Min entrada` y `Max entrada` por canal para controlar el estiramiento de contraste.
4. Arrastra un rectangulo sobre un histograma para ampliar solo esa zona; usa la rueda para acercar o alejar, boton derecho para mover y doble clic para reiniciar.
5. Define el tamano de la mascara `X x Y` para el recorte.
6. Define el `Umbral B/N` para generar la imagen binaria desde la imagen con mascara.
7. Revisa la imagen reconstruida, la version con mascara y la version binaria final.
8. Guarda las variantes finales desde la barra lateral.

## Implementacion

### Redistribucion tonal por canal

Cada canal usa estiramiento de contraste. La idea es tomar un minimo y maximo de entrada y expandirlos al rango completo `[0, 255]`.

Formula base:

```text
salida = ((canal - min_entrada) / (max_entrada - min_entrada)) * 255
```

### Reconstruccion RGB

Tras modificar cada canal por separado, la imagen final en color se obtiene apilando de nuevo los canales ajustados en orden `R`, `G` y `B`.

### Recorte

El recorte trabaja sobre la imagen reconstruida con una mascara espacial `X x Y`:

```text
imagen_con_mascara = reducir y ampliar imagen reconstruida segun X x Y
```

1. La imagen se reduce tomando como referencia el ancho y alto de la mascara.
2. La imagen reducida se amplifica al tamano original con `INTER_NEAREST`.
3. Valores mas grandes en `X` o `Y` producen bloques mas visibles en esa direccion.

### Conversion a blanco y negro

La imagen con mascara se convierte a luminancia y luego se binariza con un umbral:

```text
gris = 0.299 * R + 0.587 * G + 0.114 * B
binaria = 0 si gris < umbral, 255 si gris >= umbral
```

## Estructura

```text
main.py
image_studio/
  app.py
  processing.py
  widgets.py
requirements.txt
```
