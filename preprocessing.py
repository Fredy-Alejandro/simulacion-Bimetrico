import cv2


def preprocess(img):
    """Convierte la imagen a escala de grises y mejora el contraste con CLAHE.

    Acepta imágenes BGR (3 canales) o ya en gris (1 canal, como las de FVC2002).
    """
    if img is None:
        raise ValueError("Imagen de entrada vacía")
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)
