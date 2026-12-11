"""Genera una base PILOTO sintética (solo para probar que el código corre).
Parte de las 6 fotos de dedos y crea 4 'impresiones' por dedo con rotación,
desplazamiento, ruido y brillo. NO son resultados científicos."""
import sys, os, cv2, numpy as np
rng = np.random.default_rng(1)
src, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
for n, f in enumerate(sorted(os.listdir(src)), start=101):
    im = cv2.imread(os.path.join(src, f), cv2.IMREAD_GRAYSCALE)
    h, w = im.shape; s = 400 / min(h, w)
    im = cv2.resize(im, None, fx=s, fy=s)
    h, w = im.shape; cy, cx = h // 2, w // 2
    for k in range(1, 5):
        M = cv2.getRotationMatrix2D((cx, cy), rng.uniform(-15, 15), 1)
        M[:, 2] += rng.uniform(-15, 15, 2)
        v = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        v = np.clip(v * rng.uniform(.85, 1.15) + rng.normal(0, 6, v.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(out, f"{n}_{k}.png"), v[cy-190:cy+190, cx-190:cx+190])
