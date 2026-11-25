from pathlib import Path
from PIL import Image
from rembg import remove, new_session

SRC = Path(r"D:\Users\0081864\Downloads\SicraiIA\SicraiIA\dataset")
DST = Path(r"D:\Users\0081864\Downloads\SicraiIA\SicraiIA\dataset_sem_fundo")
EXTS = {".jpg", ".jpeg", ".png", ".webp"}
COR_FUNDO = (128, 128, 128)  # cinza neutro

if not SRC.exists():
    raise SystemExit(f"Pasta não encontrada: {SRC}")
    
session = new_session("u2net")  # alternativa: "isnet-general-use"

for img_path in SRC.rglob("*"):
    if img_path.suffix.lower() not in EXTS:
        continue

    out_path = DST / img_path.relative_to(SRC).with_suffix(".jpg")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img = Image.open(img_path).convert("RGB")
    recorte = remove(img, session=session)          # RGBA, fundo transparente
    fundo = Image.new("RGB", recorte.size, COR_FUNDO)
    fundo.paste(recorte, mask=recorte.split()[-1])  # cola usando o canal alpha
    fundo.save(out_path, quality=95)

print("Pronto!")