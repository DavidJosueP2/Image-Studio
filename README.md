# Image Studio RGB

Aplicacion de escritorio en Python para analisis y mejora de imagenes mediante:

- separacion de canales RGB
- histogramas con estiramiento de contraste por canal
- reconstruccion RGB en tiempo real
- conversion a blanco y negro binario
- pixelacion configurable por mascara `X x Y`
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
4. Define el `Umbral B/N` para generar la imagen binaria.
5. Define el tamano de la mascara `X x Y` para el pixelado.
6. Revisa la imagen reconstruida, la version binaria y la version pixelada.
7. Guarda las variantes finales desde la barra lateral.

## Implementacion

### Redistribucion tonal por canal

Cada canal usa estiramiento de contraste. La idea es tomar un minimo y maximo de entrada y expandirlos al rango completo `[0, 255]`.

Formula base:

```text
salida = ((canal - min_entrada) / (max_entrada - min_entrada)) * 255
```

### Reconstruccion RGB

Tras modificar cada canal por separado, la imagen final en color se obtiene apilando de nuevo los canales ajustados en orden `R`, `G` y `B`.

### Conversion a blanco y negro

La imagen reconstruida se convierte primero a luminancia y luego se binariza con un umbral:

```text
gris = 0.299 * R + 0.587 * G + 0.114 * B
binaria = 0 si gris < umbral, 255 si gris >= umbral
```

### Pixelacion

La pixelacion trabaja sobre la imagen binaria con una mascara espacial `X x Y`:

1. La imagen se reduce tomando como referencia el ancho y alto de la mascara.
2. La imagen reducida se vuelve a binarizar.
3. La imagen reducida se amplifica al tamano original con `INTER_NEAREST`.
4. Valores mas grandes en `X` o `Y` producen bloques mas visibles en esa direccion.

## Estructura

```text
main.py
image_studio/
  app.py
  processing.py
  widgets.py
requirements.txt
```
