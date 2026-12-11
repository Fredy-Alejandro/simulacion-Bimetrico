"""Validación con el protocolo FVC.

Estructura esperada de la carpeta de datos (FVC2002 DB1_A): archivos NNN_K.ext
(NNN = dedo 101-200, K = impresión 1-8), p. ej. 101_1.tif ... 200_8.tif.

Pares genuinos : todas las parejas de impresiones distintas del mismo dedo
                 (100 x C(8,2) = 2.800).
Pares impostores: primera impresión de cada dedo contra la primera de los
                 demás dedos (C(100,2) = 4.950).
"""
import csv
import itertools
import os
import re
import cv2
import numpy as np

from preprocessing import preprocess
from features import extract_orb
from matcher import match, inliers

PATRON = re.compile(r"^(\d+)_(\d+)\.(tif|tiff|png|bmp|jpg)$", re.IGNORECASE)


def cargar_base(carpeta):
    """Devuelve {(dedo, impresion): (kps, desc)} con las imágenes preprocesadas."""
    base = {}
    for nombre in sorted(os.listdir(carpeta)):
        m = PATRON.match(nombre)
        if not m:
            continue
        img = cv2.imread(os.path.join(carpeta, nombre), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        kps, desc = extract_orb(preprocess(img))
        base[(int(m.group(1)), int(m.group(2)))] = (kps, desc)
    if not base:
        raise SystemExit(f"No se encontraron imágenes NNN_K.ext en {carpeta}")
    return base


def pares_fvc(base):
    dedos = sorted({d for d, _ in base})
    genuinos, impostores = [], []
    for d in dedos:
        imp = sorted(k for (dd, k) in base if dd == d)
        genuinos += [((d, a), (d, b)) for a, b in itertools.combinations(imp, 2)]
    primeras = {d: (d, min(k for (dd, k) in base if dd == d)) for d in dedos}
    impostores = [(primeras[a], primeras[b]) for a, b in itertools.combinations(dedos, 2)]
    return genuinos, impostores


def puntajes(base, pares):
    """Devuelve dos arreglos: coincidencias (ratio test) e inliers (RANSAC)."""
    coin, inl = [], []
    for a, b in pares:
        kp1, d1 = base[a]
        kp2, d2 = base[b]
        ms = match(d1, d2)
        coin.append(len(ms))
        inl.append(inliers(kp1, kp2, ms))
    return np.array(coin), np.array(inl)


def curvas(gen, imp):
    """FAR y FRR para cada umbral posible (el sistema acepta si puntaje >= umbral)."""
    umbrales = np.arange(0, int(max(gen.max(), imp.max())) + 2)
    far = np.array([(imp >= t).mean() for t in umbrales])   # sobre intentos impostores
    frr = np.array([(gen < t).mean() for t in umbrales])    # sobre intentos genuinos
    return umbrales, far, frr


def eer(umbrales, far, frr):
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), int(umbrales[i]), float(far[i]), float(frr[i])


def evaluar(carpeta, dev=None, salida="results"):
    """Evalúa la base de prueba. Si se indica `dev` (p. ej. DB1_B), el umbral
    operativo se elige allí (EER del conjunto de desarrollo) y se informan
    FAR y FRR de la base de prueba en ese umbral."""
    os.makedirs(salida, exist_ok=True)
    base = cargar_base(carpeta)
    genuinos, impostores = pares_fvc(base)
    print(f"Imágenes: {len(base)} | pares genuinos: {len(genuinos)} | impostores: {len(impostores)}")
    if dev:
        base_dev = cargar_base(dev)
        gen_dev, imp_dev = pares_fvc(base_dev)

    resumen = {}
    for nombre, idx in (("coincidencias", 0), ("inliers", 1)):
        g = puntajes(base, genuinos)[idx]
        i = puntajes(base, impostores)[idx]
        u, far, frr = curvas(g, i)
        e, t, f1, f2 = eer(u, far, frr)
        print(f"[{nombre}] EER = {e*100:.2f} %  (umbral = {t}; FAR = {f1*100:.2f} %, FRR = {f2*100:.2f} %)")
        if dev:
            gd = puntajes(base_dev, gen_dev)[idx]
            idv = puntajes(base_dev, imp_dev)[idx]
            ud, fard, frrd = curvas(gd, idv)
            _, t_op, _, _ = eer(ud, fard, frrd)
            far_op = float((i >= t_op).mean())
            frr_op = float((g < t_op).mean())
            print(f"[{nombre}] umbral operativo (DB de desarrollo) = {t_op}: "
                  f"FAR = {far_op*100:.2f} %, FRR = {frr_op*100:.2f} % en la base de prueba")
        resumen[nombre] = (e, t, f1, f2)
        with open(os.path.join(salida, f"far_frr_{nombre}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["umbral", "FAR", "FRR"])
            w.writerows(zip(u, far, frr))
        with open(os.path.join(salida, f"puntajes_{nombre}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["tipo", "puntaje"])
            w.writerows([["genuino", int(x)] for x in g] + [["impostor", int(x)] for x in i])
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.figure(figsize=(6, 4))
            plt.plot(u, far * 100, label="FAR")
            plt.plot(u, frr * 100, label="FRR")
            plt.axvline(t, ls="--", color="gray", label=f"EER = {e*100:.1f} % (umbral {t})")
            plt.xlabel("Umbral (" + nombre + ")")
            plt.ylabel("Tasa de error (%)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(salida, f"curvas_{nombre}.png"), dpi=200)
            plt.close()
        except ImportError:
            print("matplotlib no está instalado: se omite la gráfica (pip install matplotlib).")
    return resumen
