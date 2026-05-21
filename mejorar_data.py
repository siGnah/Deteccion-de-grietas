from pathlib import Path
import shutil
import cv2
import numpy as np


# =========================
# CONFIGURACIÓN
# =========================
DATASET_ORIGEN = Path("data")
DATASET_SALIDA = Path("data_mejorada")

EXTS = {".jpg", ".jpeg", ".png", ".webp"}

# Si el lado menor es menor que esto, se considera pequeña
MIN_LADO = 700

# Si la varianza del Laplaciano es menor que esto, se considera borrosa
UMBRAL_BORROSIDAD = 80.0

# Lado menor deseado luego del reescalado
LADO_OBJETIVO = 1000


# =========================
# UTILIDADES
# =========================
def cargar_imagen(ruta):
   img = cv2.imread(str(ruta))

   if img is None:
      raise ValueError(f"No se pudo leer la imagen: {ruta}")

   return img


def medir_borrosidad(img):
   gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
   return cv2.Laplacian(gris, cv2.CV_64F).var()


def es_baja_calidad(img):
   h, w = img.shape[:2]
   lado_menor = min(h, w)
   blur = medir_borrosidad(img)

   pequena = lado_menor < MIN_LADO
   borrosa = blur < UMBRAL_BORROSIDAD

   return pequena or borrosa, lado_menor, blur


def reescalar_si_hace_falta(img):
   h, w = img.shape[:2]
   lado_menor = min(h, w)

   if lado_menor >= LADO_OBJETIVO:
      return img

   factor = LADO_OBJETIVO / lado_menor
   nuevo_w = int(w * factor)
   nuevo_h = int(h * factor)

   # Para ampliar, OpenCV recomienda INTER_CUBIC o INTER_LINEAR
   return cv2.resize(img, (nuevo_w, nuevo_h), interpolation=cv2.INTER_CUBIC)


def denoise_color(img):
   return cv2.fastNlMeansDenoisingColored(
      img,
      None,
      6,   # h
      6,   # hColor
      7,   # templateWindowSize
      21   # searchWindowSize
   )


def mejorar_contraste_clahe(img):
   lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
   l, a, b = cv2.split(lab)

   clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
   l2 = clahe.apply(l)

   lab2 = cv2.merge((l2, a, b))
   return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)


def enfocar(img):
   # Unsharp mask simple
   blur = cv2.GaussianBlur(img, (0, 0), 1.2)
   sharpened = cv2.addWeighted(img, 1.5, blur, -0.5, 0)
   return sharpened


def mejorar_imagen(img):
   mejorada = reescalar_si_hace_falta(img)
   mejorada = denoise_color(mejorada)
   mejorada = mejorar_contraste_clahe(mejorada)
   mejorada = enfocar(mejorada)
   return mejorada


def guardar_imagen(ruta_salida, img):
   ruta_salida.parent.mkdir(parents=True, exist_ok=True)
   ok = cv2.imwrite(str(ruta_salida), img)

   if not ok:
      raise ValueError(f"No se pudo guardar la imagen: {ruta_salida}")


# =========================
# PROCESAMIENTO
# =========================
def procesar_dataset():
   if not DATASET_ORIGEN.exists():
      raise FileNotFoundError(f"No existe la carpeta: {DATASET_ORIGEN}")

   DATASET_SALIDA.mkdir(exist_ok=True)

   total = 0
   mejoradas = 0
   copiadas = 0
   errores = 0

   for clase_dir in DATASET_ORIGEN.iterdir():
      if not clase_dir.is_dir():
         continue

      print(f"\nProcesando clase: {clase_dir.name}")

      for ruta in clase_dir.rglob("*"):
         if ruta.suffix.lower() not in EXTS:
            continue

         total += 1

         try:
            img = cargar_imagen(ruta)
            baja, lado_menor, blur = es_baja_calidad(img)

            ruta_relativa = ruta.relative_to(DATASET_ORIGEN)
            ruta_salida = DATASET_SALIDA / ruta_relativa

            if baja:
               img_mejorada = mejorar_imagen(img)
               guardar_imagen(ruta_salida, img_mejorada)
               mejoradas += 1

               print(
                  f"[MEJORADA] {ruta_relativa} | "
                  f"lado menor={lado_menor} | blur={blur:.2f}"
               )
            else:
               ruta_salida.parent.mkdir(parents=True, exist_ok=True)
               shutil.copy2(ruta, ruta_salida)
               copiadas += 1

               print(
                  f"[COPIADA]  {ruta_relativa} | "
                  f"lado menor={lado_menor} | blur={blur:.2f}"
               )

         except Exception as e:
            errores += 1
            print(f"[ERROR] {ruta}: {e}")

   print("\n====================")
   print("RESUMEN")
   print("====================")
   print(f"Total procesadas: {total}")
   print(f"Mejoradas:        {mejoradas}")
   print(f"Copiadas tal cual:{copiadas}")
   print(f"Errores:          {errores}")
   print(f"Salida en:        {DATASET_SALIDA}")


if __name__ == "__main__":
   procesar_dataset()