import os
import sys
import cv2

from preprocessing import preprocess
from features import extract_orb
from matcher import match, decision
from evaluate import evaluar

UMBRAL_DEFECTO = 30  # solo para la demostración; el umbral final sale de evaluar()


def demo(reg_dir, ver_dir, umbral):
    os.makedirs("results", exist_ok=True)
    for reg in sorted(os.listdir(reg_dir)):
        for ver in sorted(os.listdir(ver_dir)):
            img1 = cv2.imread(os.path.join(reg_dir, reg))
            img2 = cv2.imread(os.path.join(ver_dir, ver))
            if img1 is None or img2 is None:
                print(f"No se pudo cargar {reg} o {ver}")
                continue
            kp1, d1 = extract_orb(preprocess(img1))
            kp2, d2 = extract_orb(preprocess(img2))
            ms = sorted(match(d1, d2), key=lambda m: m.distance)
            ok = decision(len(ms), umbral)
            print(f"{reg} vs {ver}: {len(kp1)}/{len(kp2)} puntos, {len(ms)} coincidencias, "
                  f"umbral {umbral} -> {'ACEPTADA' if ok else 'RECHAZADA'}")
            vis = cv2.drawMatches(img1, kp1, img2, kp2, ms[:30], None, flags=2)
            cv2.imwrite(os.path.join("results", f"comparacion_{reg}_{ver}.png"), vis)


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "demo":
        demo(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else UMBRAL_DEFECTO)
    elif len(sys.argv) >= 3 and sys.argv[1] == "evaluar":
        evaluar(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        print(__doc__)

