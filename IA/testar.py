import sys
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
from PIL import Image, ImageOps
from rembg import remove, new_session
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMG_SIZE = (224, 224)
MODELO = "classificador_latinha_MobNet_3_sem_fundo_25_epochs.keras"
session = new_session("u2net")


def remover_fundo(caminho):
    img = Image.open(caminho)
    img = ImageOps.exif_transpose(img).convert("RGB")   # corrige a rotação do celular
    recortada = remove(img, session=session)             # RGBA, fundo transparente
    fundo = Image.new("RGBA", recortada.size, (128, 128, 128, 255))
    fundo.alpha_composite(recortada)                     # cola em fundo cinza 128
    return fundo.convert("RGB")


def prever(caminho_imagem):
    modelo = load_model(MODELO)

    img = remover_fundo(caminho_imagem)
    img.save("debug_sem_fundo.png")                      # para você conferir o recorte
    img = img.resize(IMG_SIZE)

    x = np.array(img, dtype="float32")
    x = preprocess_input(x)                              # modelo v4 usa isso, não / 255
    x = np.expand_dims(x, axis=0)

    pred = modelo.predict(x, verbose=0)[0][0]

    # class_indices: {'latinhas': 0, 'nao_latinhas': 1}
    if pred < 0.5:
        print(f"É LATINHA (confiança: {(1 - pred) * 100:.1f}%)")
    else:
        print(f"NÃO é latinha (confiança: {pred * 100:.1f}%)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Uso: python prever_latinha.py caminho/da/imagem.jpg")
        sys.exit(1)
    prever(sys.argv[1])