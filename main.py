from pathlib import Path
from collections import Counter
import argparse
import sys

import cv2
import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix


EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def cargar_imagen(ruta):
   ruta = Path(ruta)

   if not ruta.exists():
      raise FileNotFoundError(f"No existe la imagen: {ruta}")

   if ruta.suffix.lower() not in EXTS:
      raise ValueError(f"Formato no permitido: {ruta.suffix}")

   img = cv2.imread(str(ruta))

   if img is None:
      raise ValueError("La imagen no pudo leerse. Puede estar dañada.")

   return img


def redimensionar(img, ancho=800):
   h, w = img.shape[:2]

   if w <= ancho:
      return img

   escala = ancho / w
   nuevo_alto = int(h * escala)

   return cv2.resize(img, (ancho, nuevo_alto))


def detectar_grieta(img):
   img = redimensionar(img)

   gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
   blur = cv2.GaussianBlur(gris, (5, 5), 0)

   kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
   blackhat = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, kernel)

   _, mask = cv2.threshold(
      blackhat,
      0,
      255,
      cv2.THRESH_BINARY + cv2.THRESH_OTSU
   )

   k = np.ones((3, 3), np.uint8)
   mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
   mask = cv2.dilate(mask, k, iterations=1)

   contornos, _ = cv2.findContours(
      mask,
      cv2.RETR_EXTERNAL,
      cv2.CHAIN_APPROX_SIMPLE
   )

   h, w = mask.shape
   area_img = h * w

   filtrados = []

   for c in contornos:
      area = cv2.contourArea(c)

      if area < 20:
         continue

      if area > area_img * 0.30:
         continue

      x, y, cw, ch = cv2.boundingRect(c)

      if cw < 3 and ch < 3:
         continue

      filtrados.append(c)

   anotada = img.copy()
   cv2.drawContours(anotada, filtrados, -1, (0, 0, 255), 2)

   return anotada, mask, filtrados, gris


def extraer_caracteristicas(img):
   anotada, mask, contornos, gris = detectar_grieta(img)

   h, w = mask.shape
   area_img = h * w

   if not contornos:
      features = np.array([
         0, 0, 0, 0, 0,
         0, 0, 0, 0, 0
      ], dtype=float)

      return features, anotada, mask

   areas = [cv2.contourArea(c) for c in contornos]
   longitudes = [cv2.arcLength(c, False) for c in contornos]
   cajas = [cv2.boundingRect(c) for c in contornos]

   total_area = sum(areas)
   max_area = max(areas)

   total_longitud = sum(longitudes)
   max_longitud = max(longitudes)

   max_w = max(caja[2] for caja in cajas)
   max_h = max(caja[3] for caja in cajas)

   aspectos = []

   for _, _, cw, ch in cajas:
      if cw > 0 and ch > 0:
         aspectos.append(max(cw / ch, ch / cw))

   max_aspecto = max(aspectos) if aspectos else 0

   pixeles_grieta = np.count_nonzero(mask)
   proporcion_pixeles = pixeles_grieta / area_img

   zona_grieta = gris[mask > 0]
   zona_fondo = gris[mask == 0]

   if len(zona_grieta) > 0 and len(zona_fondo) > 0:
      diferencia_oscuridad = float(np.mean(zona_fondo) - np.mean(zona_grieta)) / 255
   else:
      diferencia_oscuridad = 0

   features = np.array([
      len(contornos),
      proporcion_pixeles,
      total_area / area_img,
      max_area / area_img,
      total_longitud / (h + w),
      max_longitud / (h + w),
      max_w / w,
      max_h / h,
      max_aspecto,
      diferencia_oscuridad
   ], dtype=float)

   return features, anotada, mask


def cargar_dataset(data_dir):
   data_dir = Path(data_dir)

   if not data_dir.exists():
      raise FileNotFoundError(f"No existe la carpeta de datos: {data_dir}")

   X = []
   y = []

   carpetas = [p for p in data_dir.iterdir() if p.is_dir()]

   if not carpetas:
      raise ValueError("La carpeta de datos no tiene subcarpetas de clases.")

   for carpeta in carpetas:
      etiqueta = carpeta.name

      for ruta in carpeta.rglob("*"):
         if ruta.suffix.lower() not in EXTS:
            continue

         try:
            img = cargar_imagen(ruta)
            features, _, _ = extraer_caracteristicas(img)

            X.append(features)
            y.append(etiqueta)

         except Exception as e:
            print(f"[ADVERTENCIA] No se pudo procesar {ruta}: {e}")

   if not X:
      raise ValueError("No se encontraron imágenes válidas para entrenar.")

   if len(set(y)) < 2:
      raise ValueError("Necesitas al menos dos clases para entrenar.")

   return np.array(X), np.array(y)


def entrenar(data_dir, modelo_path):
   X, y = cargar_dataset(data_dir)

   conteo = Counter(y)

   print("Imágenes por clase:")

   for clase, cantidad in conteo.items():
      print(f"{clase}: {cantidad}")

   modelo = Pipeline([
      ("scaler", StandardScaler()),
      ("clf", RandomForestClassifier(
         n_estimators=300,
         random_state=42,
         class_weight="balanced"
      ))
   ])

   if len(X) < 8 or min(conteo.values()) < 2:
      modelo.fit(X, y)
      print("Modelo entrenado.")
      print("Advertencia: hay pocos datos. La precisión no será confiable.")

   else:
      X_train, X_test, y_train, y_test = train_test_split(
         X,
         y,
         test_size=0.25,
         random_state=42,
         stratify=y
      )

      modelo.fit(X_train, y_train)

      pred = modelo.predict(X_test)

      print("\nEvaluación del modelo:")
      print(classification_report(y_test, pred))

      print("Matriz de confusión:")
      print(modelo.classes_)
      print(confusion_matrix(y_test, pred, labels=modelo.classes_))

   joblib.dump(modelo, modelo_path)

   print(f"\nModelo guardado en: {modelo_path}")


def predecir_con_modelo(modelo, features):
   etiqueta = modelo.predict([features])[0]
   confianza = None

   if hasattr(modelo, "predict_proba"):
      probs = modelo.predict_proba([features])[0]
      clases = modelo.classes_

      indice = int(np.argmax(probs))
      etiqueta = clases[indice]
      confianza = float(probs[indice])

   return etiqueta, confianza


def limpiar_tipo_grieta(etiqueta):
   nombres = {
      "grieta_fina": "fina",
      "grieta_media": "media",
      "grieta_grave": "grave"
   }

   return nombres.get(etiqueta, etiqueta)


def predecir(imagen_path, modelo_binario_path, modelo_tipos_path, salida_dir="salida"):
   modelo_binario_path = Path(modelo_binario_path)
   modelo_tipos_path = Path(modelo_tipos_path)

   if not modelo_binario_path.exists():
      raise FileNotFoundError(
         f"No existe el modelo binario: {modelo_binario_path}"
      )

   if not modelo_tipos_path.exists():
      raise FileNotFoundError(
         f"No existe el modelo de tipos de grieta: {modelo_tipos_path}"
      )

   salida_dir = Path(salida_dir)
   salida_dir.mkdir(exist_ok=True)

   img = cargar_imagen(imagen_path)

   features, anotada, mask = extraer_caracteristicas(img)

   modelo_binario = joblib.load(modelo_binario_path)

   etiqueta_binaria, confianza_binaria = predecir_con_modelo(
      modelo_binario,
      features
   )

   if etiqueta_binaria == "sin_grieta":
      resultado = "Sin grieta"

      if confianza_binaria is not None:
         resultado += f" ({confianza_binaria:.2%})"

   else:
      modelo_tipos = joblib.load(modelo_tipos_path)

      etiqueta_tipo, confianza_tipo = predecir_con_modelo(
         modelo_tipos,
         features
      )

      tipo = limpiar_tipo_grieta(etiqueta_tipo)

      resultado = f"Con grieta: Tipo de grieta {tipo}"

      if confianza_tipo is not None:
         resultado += f" ({confianza_tipo:.2%})"

   cv2.putText(
      anotada,
      resultado,
      (20, 40),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.8,
      (0, 0, 255),
      2
   )

   nombre = Path(imagen_path).stem

   ruta_anotada = salida_dir / f"{nombre}_resultado.jpg"
   ruta_mask = salida_dir / f"{nombre}_mask.jpg"

   cv2.imwrite(str(ruta_anotada), anotada)
   cv2.imwrite(str(ruta_mask), mask)

   print(f"Clasificación: {resultado}")
   print(f"Imagen con detección: {ruta_anotada}")
   print(f"Máscara generada: {ruta_mask}")


def main():
   parser = argparse.ArgumentParser(
      description="Detector de grietas en dos etapas"
   )

   sub = parser.add_subparsers(dest="cmd")

   p_train = sub.add_parser("train", help="Entrenar modelo")
   p_train.add_argument("--data", default="data")
   p_train.add_argument("--model", default="modelo_grietas.joblib")

   p_pred = sub.add_parser("predict", help="Predecir una imagen")
   p_pred.add_argument("--image", required=True)
   p_pred.add_argument("--binary-model", default="modelo_binario.joblib")
   p_pred.add_argument("--type-model", default="modelo_grietas.joblib")
   p_pred.add_argument("--out", default="salida")

   args = parser.parse_args()

   try:
      if args.cmd == "train":
         entrenar(args.data, args.model)

      elif args.cmd == "predict":
         predecir(
            args.image,
            args.binary_model,
            args.type_model,
            args.out
         )

      else:
         parser.print_help()

   except Exception as e:
      print(f"[ERROR] {e}")
      sys.exit(1)


if __name__ == "__main__":
   main()