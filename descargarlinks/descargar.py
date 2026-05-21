from pathlib import Path
from urllib.parse import urlparse, unquote
import hashlib
import re
import requests


carpeta = Path("imagenes")
carpeta.mkdir(exist_ok=True)

headers = {
   "User-Agent": "Mozilla/5.0"
}


def limpiar_nombre(nombre):
   nombre = re.sub(r"[^a-zA-Z0-9_-]", "_", nombre)
   nombre = nombre.strip("_")

   if not nombre:
      nombre = "imagen"

   return nombre


def obtener_extension(url, content_type):
   extension = url.split("?")[0].split(".")[-1].lower()

   if extension in ["jpg", "jpeg", "png", "webp"]:
      return extension

   if "jpeg" in content_type or "jpg" in content_type:
      return "jpg"

   if "png" in content_type:
      return "png"

   if "webp" in content_type:
      return "webp"

   return "jpg"


def crear_ruta_unica(carpeta, url, extension):
   nombre_url = Path(unquote(urlparse(url).path)).name

   if not nombre_url:
      nombre_url = "imagen"

   archivo = Path(nombre_url)

   if archivo.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
      base = archivo.stem
   else:
      base = archivo.name

   base = limpiar_nombre(base)

   codigo = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]

   ruta = carpeta / f"{base}_{codigo}.{extension}"

   contador = 2

   while ruta.exists():
      ruta = carpeta / f"{base}_{codigo}_{contador}.{extension}"
      contador += 1

   return ruta


with open("links.txt", "r", encoding="utf-8") as archivo:
   links = [linea.strip() for linea in archivo if linea.strip()]


links_vistos = set()

for i, url in enumerate(links, start=1):
   if url in links_vistos:
      print(f"[REPETIDO] Se omite: {url}")
      continue

   links_vistos.add(url)

   try:
      r = requests.get(url, headers=headers, timeout=15)

      if r.status_code != 200:
         print(f"No se pudo descargar: {url} | Código: {r.status_code}")
         continue

      content_type = r.headers.get("Content-Type", "").lower()

      if "image" not in content_type:
         print(f"No parece ser imagen directa: {url} | Tipo: {content_type}")
         continue

      extension = obtener_extension(url, content_type)

      ruta = crear_ruta_unica(carpeta, url, extension)

      with open(ruta, "wb") as img:
         img.write(r.content)

      print(f"Descargada: {ruta}")

   except Exception as e:
      print(f"Error con {url}: {e}")