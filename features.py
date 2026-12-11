import cv2

N_FEATURES = 2000 # Numero maximo de puntos 


def extract_orb(gray, nfeatures=N_FEATURES):
    """Extrae puntos clave y descriptores usando ORB (FAST + BRIEF orientado)."""
    orb = cv2.ORB_create(nfeatures=nfeatures)
    kps, desc = orb.detectAndCompute(gray, None)
    return kps, desc