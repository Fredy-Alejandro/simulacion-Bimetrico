import cv2
import numpy as np

RATIO = 0.75  # prueba de razón de Lowe


def match(desc1, desc2, ratio=RATIO):
    """Compara descriptores con BFMatcher (distancia de Hamming) y filtra con la
    prueba de razón de Lowe. Devuelve la lista de coincidencias buenas."""
    if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
        return []
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    pares = bf.knnMatch(desc1, desc2, k=2)
    return [p[0] for p in pares if len(p) == 2 and p[0].distance < ratio * p[1].distance]


def inliers(kps1, kps2, matches, tol=5.0):
    """Coincidencias consistentes geométricamente (RANSAC, transformación
    similar: rotación + traslación + escala). Se usa como puntaje alternativo."""
    if len(matches) < 3:
        return 0
    src = np.float32([kps1[m.queryIdx].pt for m in matches])
    dst = np.float32([kps2[m.trainIdx].pt for m in matches])
    _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=tol)
    return 0 if mask is None else int(mask.sum())


def decision(puntaje, umbral):
    """Acepta la huella si el puntaje alcanza el umbral declarado."""
    return puntaje >= umbral
