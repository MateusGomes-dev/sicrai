"""
Gera um dataset diversificado a partir de poucas fotos originais.

Uso:
    python3 gerar_dataset.py latinha  fotos/latinha
    python3 gerar_dataset.py outros   fotos/outros  outra_pasta/foto.jpg

Estrutura criada (uma vez; nas próximas execuções só adiciona):

    dataset_final/
    ├── train/
    │   ├── latinha/
    │   └── outros/
    ├── validation/
    │   ├── latinha/
    │   └── outros/
    ├── test/
    │   ├── latinha/
    │   └── outros/
    └── registro.json   (controle das fotos originais já processadas)

Regras importantes:
- A divisão em train/validation/test é feita nas fotos ORIGINAIS, e só depois
  cada foto é aumentada dentro da sua própria divisão. Assim, cópias da mesma
  foto nunca ficam em divisões diferentes (isso inflaria a precisão do teste).
- Uma foto original já processada é ignorada nas próximas execuções.
- Nenhum arquivo existente é sobrescrito.
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

# ---------- Configuração ----------

PASTA_SAIDA = Path(__file__).parent / "dataset_final"
REGISTRO = PASTA_SAIDA / "registro.json"

DIVISOES = ["train", "validation", "test"]
PROPORCOES = {"train": 0.70, "validation": 0.15, "test": 0.15}

# Quantas versões aumentadas gerar POR foto original, em cada divisão.
# (a foto original também é copiada, sem alteração)
AUMENTOS_PADRAO = {"train": 20, "validation": 5, "test": 5}

EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Intensidade das alterações (a câmera é fixa e a luz é controlada,
# então as variações são moderadas)
ANGULO_MAX = 30          # graus
ZOOM_MIN, ZOOM_MAX = 0.85, 1.15
BRILHO = (0.75, 1.25)
CONTRASTE = (0.80, 1.20)
SATURACAO = (0.85, 1.15)
NITIDEZ = (0.80, 1.20)

TAMANHO_SAIDA = None     # por exemplo (224, 224); None mantém o tamanho original


# ---------- Utilidades ----------

def hash_arquivo(caminho):
    h = hashlib.sha1()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(65536), b""):
            h.update(bloco)
    return h.hexdigest()


def carregar_registro():
    if REGISTRO.exists():
        with open(REGISTRO, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def salvar_registro(registro):
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRO.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(registro, f, indent=2, ensure_ascii=False)
    tmp.replace(REGISTRO)


def listar_imagens(caminhos):
    achadas = []
    for c in caminhos:
        c = Path(c)
        if c.is_dir():
            achadas += sorted(p for p in c.rglob("*") if p.suffix.lower() in EXTENSOES)
        elif c.is_file() and c.suffix.lower() in EXTENSOES:
            achadas.append(c)
        else:
            print(f"Ignorado (não encontrado ou formato inválido): {c}")
    return achadas


def escolher_divisao(registro, classe):
    """Escolhe a divisão mais 'atrasada' em relação às proporções desejadas."""
    contagem = {d: 0 for d in DIVISOES}
    for info in registro.values():
        if info["classe"] == classe:
            contagem[info["divisao"]] += 1

    total = sum(contagem.values()) + 1
    return max(DIVISOES, key=lambda d: PROPORCOES[d] * total - contagem[d])


def caminho_livre(pasta, nome):
    """Nunca sobrescreve: se o nome existir, acrescenta um número."""
    destino = pasta / nome
    n = 1
    while destino.exists():
        destino = pasta / f"{Path(nome).stem}_{n}{Path(nome).suffix}"
        n += 1
    return destino


# ---------- Aumento de dados ----------

def cor_das_bordas(img):
    arr = np.asarray(img)
    bordas = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    return tuple(int(v) for v in bordas.mean(axis=0))


def aumentar(img, rng):
    w, h = img.size
    fundo = cor_das_bordas(img)

    # Espelhamentos
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    if rng.random() < 0.3:
        img = ImageOps.flip(img)

    # Rotação (os cantos vazios são preenchidos com a cor do fundo)
    angulo = rng.uniform(-ANGULO_MAX, ANGULO_MAX)
    img = img.rotate(angulo, resample=Image.BICUBIC, fillcolor=fundo)

    # Zoom e deslocamento
    escala = rng.uniform(ZOOM_MIN, ZOOM_MAX)
    if escala >= 1:
        cw, ch = int(w / escala), int(h / escala)
        x = rng.randint(0, w - cw)
        y = rng.randint(0, h - ch)
        img = img.crop((x, y, x + cw, y + ch)).resize((w, h), Image.BICUBIC)
    else:
        nw, nh = int(w * escala), int(h * escala)
        pequena = img.resize((nw, nh), Image.BICUBIC)
        tela = Image.new("RGB", (w, h), fundo)
        tela.paste(pequena, (rng.randint(0, w - nw), rng.randint(0, h - nh)))
        img = tela

    # Cor e luz
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(*BRILHO))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(*CONTRASTE))
    img = ImageEnhance.Color(img).enhance(rng.uniform(*SATURACAO))
    img = ImageEnhance.Sharpness(img).enhance(rng.uniform(*NITIDEZ))

    # Desfoque leve (às vezes)
    if rng.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.2)))

    # Ruído (às vezes)
    if rng.random() < 0.4:
        arr = np.asarray(img).astype(np.float32)
        ruido = np.random.normal(0, rng.uniform(3, 8), arr.shape)
        img = Image.fromarray(np.clip(arr + ruido, 0, 255).astype(np.uint8))

    return img


def salvar(img, pasta, nome):
    if TAMANHO_SAIDA:
        img = img.resize(TAMANHO_SAIDA, Image.BICUBIC)
    destino = caminho_livre(pasta, nome)
    img.save(destino, "JPEG", quality=95)


# ---------- Principal ----------

def main():
    ap = argparse.ArgumentParser(description="Gera dataset aumentado e organizado.")
    ap.add_argument("classe", help="nome da classe (ex.: latinha, outros)")
    ap.add_argument("origem", nargs="+", help="pasta(s) ou arquivo(s) com as fotos originais")
    ap.add_argument("--aug-train", type=int, default=AUMENTOS_PADRAO["train"],
                    help="versões aumentadas por foto original em train")
    ap.add_argument("--aug-val", type=int, default=AUMENTOS_PADRAO["validation"],
                    help="versões aumentadas por foto original em validation")
    ap.add_argument("--aug-test", type=int, default=AUMENTOS_PADRAO["test"],
                    help="versões aumentadas por foto original em test (0 = só originais)")
    args = ap.parse_args()

    aumentos = {"train": args.aug_train, "validation": args.aug_val, "test": args.aug_test}
    classe = args.classe.strip()

    imagens = listar_imagens(args.origem)
    if not imagens:
        print("Nenhuma imagem encontrada.")
        sys.exit(1)

    for d in DIVISOES:
        (PASTA_SAIDA / d / classe).mkdir(parents=True, exist_ok=True)

    registro = carregar_registro()
    novas = repetidas = 0

    for caminho in imagens:
        h = hash_arquivo(caminho)

        if h in registro:
            info = registro[h]
            if info["classe"] != classe:
                print(f"AVISO: {caminho.name} já foi usada na classe '{info['classe']}'. Ignorada.")
            repetidas += 1
            continue

        divisao = escolher_divisao(registro, classe)
        pasta = PASTA_SAIDA / divisao / classe
        rng = random.Random(h)

        try:
            img = ImageOps.exif_transpose(Image.open(caminho)).convert("RGB")
        except Exception as erro:
            print(f"Erro ao abrir {caminho}: {erro}")
            continue

        base = h[:10]
        salvar(img, pasta, f"{base}_orig.jpg")
        for i in range(1, aumentos[divisao] + 1):
            salvar(aumentar(img, rng), pasta, f"{base}_aug{i:03d}.jpg")

        registro[h] = {"classe": classe, "divisao": divisao, "origem": caminho.name}
        salvar_registro(registro)  # salva a cada foto: se interromper, nada se perde
        novas += 1
        print(f"{caminho.name} -> {divisao}/{classe}")

    print(f"\nFotos originais novas: {novas} | já processadas (ignoradas): {repetidas}")

    print("\nSituação do dataset:")
    for d in DIVISOES:
        for pasta in sorted((PASTA_SAIDA / d).iterdir()):
            if pasta.is_dir():
                total = len(list(pasta.glob("*.jpg")))
                originais = sum(
                    1 for v in registro.values()
                    if v["divisao"] == d and v["classe"] == pasta.name
                )
                print(f"  {d:<11} {pasta.name:<12} {total:>5} imagens ({originais} originais)")


if __name__ == "__main__":
    main()