# Verificador de huellas con ORB (prototipo académico)
1. Instalar: `pip install -r requirements.txt`
2. Descargar FVC2002 DB1 (A y B) del sitio oficial y dejar las imágenes como `NNN_K.tif` en `data/fvc2002_db1_a` y `data/fvc2002_db1_b`.
3. Evaluar: `python src\main.py evaluar data\fvc2002_db1_a data\fvc2002_db1_b`
4. Resultados (CSV y curvas) quedan en `results/`.
Demo visual: `python src\main.py demo data\registration data\verification 30`
`make_pilot.py` solo sirve para probar que el código corre (datos sintéticos, no son resultados).
