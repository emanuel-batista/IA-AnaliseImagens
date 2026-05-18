"""
Gerador de Dataset Sintético para Reconhecimento de Imagem
==========================================================
Gera imagens sintéticas organizadas na estrutura padrão do TensorFlow/Keras:

dataset/
  train/       (70%)
    peca/
    nao_peca/
  validation/  (20%)
    peca/
    nao_peca/
  test/        (10%)
    peca/
    nao_peca/

Dependências: pip install Pillow numpy
"""

import os
import random
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

# ─── CONFIGURAÇÃO ──────────────────────────────────────────────────────────────
IMG_SIZE        = (128, 128)   # Tamanho padrão das imagens (ajuste conforme sua CNN)
N_PECA          = 500          # Total de imagens da classe "peça"
N_NAO_PECA      = 500          # Total de imagens da classe "não peça"
SPLIT           = (0.70, 0.20, 0.10)  # train / validation / test
OUTPUT_DIR      = "dataset"
SEED            = 42
# ───────────────────────────────────────────────────────────────────────────────

random.seed(SEED)
np.random.seed(SEED)

# ── Helpers ────────────────────────────────────────────────────────────────────

def criar_pastas():
    for split in ("train", "validation", "test"):
        for classe in ("peca", "nao_peca"):
            os.makedirs(os.path.join(OUTPUT_DIR, split, classe), exist_ok=True)

def salvar_imagem(img: Image.Image, classe: str, split: str, idx: int):
    path = os.path.join(OUTPUT_DIR, split, classe, f"{classe}_{idx:04d}.png")
    img.save(path)

def ruido_gaussiano(img: Image.Image, intensidade: float = 15) -> Image.Image:
    arr   = np.array(img, dtype=np.float32)
    ruido = np.random.normal(0, intensidade, arr.shape)
    arr   = np.clip(arr + ruido, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def cor_fundo():
    """Retorna uma cor de fundo levemente variada (cinza industrial)."""
    v = random.randint(200, 240)
    return (v, v, v)

def cor_peca():
    """Retorna uma cor metálica variada para simular peças industriais."""
    base = random.randint(80, 160)
    return (base, base + random.randint(-10, 10), base + random.randint(-10, 10))

# ── Geradores de imagem: PEÇA ──────────────────────────────────────────────────

def gerar_peca_parafuso(idx: int) -> Image.Image:
    """Simula cabeça hexagonal de parafuso/porca vista de cima."""
    img  = Image.new("RGB", IMG_SIZE, cor_fundo())
    draw = ImageDraw.Draw(img)
    cx, cy = IMG_SIZE[0] // 2 + random.randint(-10, 10), IMG_SIZE[1] // 2 + random.randint(-10, 10)
    r = random.randint(28, 42)
    # Hexágono
    pontos = [
        (cx + r * math.cos(math.radians(60 * i - 30)),
         cy + r * math.sin(math.radians(60 * i - 30)))
        for i in range(6)
    ]
    draw.polygon(pontos, fill=cor_peca(), outline=(40, 40, 40))
    # Furo central
    fr = random.randint(8, 14)
    draw.ellipse((cx - fr, cy - fr, cx + fr, cy + fr), fill=(30, 30, 30))
    img = ruido_gaussiano(img)
    return img.filter(ImageFilter.SMOOTH_MORE)

def gerar_peca_engrenagem(idx: int) -> Image.Image:
    """Simula uma engrenagem simples."""
    img  = Image.new("RGB", IMG_SIZE, cor_fundo())
    draw = ImageDraw.Draw(img)
    cx, cy = IMG_SIZE[0] // 2 + random.randint(-8, 8), IMG_SIZE[1] // 2 + random.randint(-8, 8)
    r_body = random.randint(25, 38)
    dentes = random.randint(8, 14)
    cor    = cor_peca()
    pontos = []
    for i in range(dentes * 4):
        ang  = math.radians(360 / (dentes * 4) * i)
        raio = r_body + (8 if i % 4 in (1, 2) else 0)
        pontos.append((cx + raio * math.cos(ang), cy + raio * math.sin(ang)))
    draw.polygon(pontos, fill=cor, outline=(40, 40, 40))
    # Furo central
    fr = random.randint(7, 12)
    draw.ellipse((cx - fr, cy - fr, cx + fr, cy + fr), fill=(30, 30, 30))
    img = ruido_gaussiano(img)
    return img.filter(ImageFilter.SMOOTH)

def gerar_peca_retangular(idx: int) -> Image.Image:
    """Simula uma peça plana retangular com furos."""
    img  = Image.new("RGB", IMG_SIZE, cor_fundo())
    draw = ImageDraw.Draw(img)
    w, h = random.randint(50, 90), random.randint(25, 50)
    x0   = (IMG_SIZE[0] - w) // 2 + random.randint(-10, 10)
    y0   = (IMG_SIZE[1] - h) // 2 + random.randint(-10, 10)
    cor  = cor_peca()
    draw.rectangle((x0, y0, x0 + w, y0 + h), fill=cor, outline=(40, 40, 40), width=2)
    # Furos nas extremidades
    fr = random.randint(5, 9)
    for ox in (x0 + 14, x0 + w - 14):
        oy = y0 + h // 2
        draw.ellipse((ox - fr, oy - fr, ox + fr, oy + fr), fill=(30, 30, 30))
    img = ruido_gaussiano(img)
    return img.filter(ImageFilter.SMOOTH)

def gerar_peca_cilindro(idx: int) -> Image.Image:
    """Vista frontal de um cilindro/anel metálico."""
    img  = Image.new("RGB", IMG_SIZE, cor_fundo())
    draw = ImageDraw.Draw(img)
    cx, cy = IMG_SIZE[0] // 2 + random.randint(-10, 10), IMG_SIZE[1] // 2 + random.randint(-10, 10)
    r_ext  = random.randint(30, 48)
    r_int  = r_ext - random.randint(8, 16)
    cor    = cor_peca()
    draw.ellipse((cx - r_ext, cy - r_ext, cx + r_ext, cy + r_ext), fill=cor, outline=(40, 40, 40))
    draw.ellipse((cx - r_int, cy - r_int, cx + r_int, cy + r_int), fill=(30, 30, 30))
    img = ruido_gaussiano(img)
    return img.filter(ImageFilter.SMOOTH)

GERADORES_PECA = [
    gerar_peca_parafuso,
    gerar_peca_engrenagem,
    gerar_peca_retangular,
    gerar_peca_cilindro,
]

# ── Geradores de imagem: NÃO PEÇA ──────────────────────────────────────────────

def gerar_fundo_solido(idx: int) -> Image.Image:
    """Fundo liso (cor pura). Sem objetos."""
    r, g, b = random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)
    img = Image.new("RGB", IMG_SIZE, (r, g, b))
    return ruido_gaussiano(img, 8)

def gerar_gradiente(idx: int) -> Image.Image:
    """Gradiente linear aleatório."""
    arr  = np.zeros((*IMG_SIZE[::-1], 3), dtype=np.uint8)
    c1   = np.array([random.randint(0, 255) for _ in range(3)])
    c2   = np.array([random.randint(0, 255) for _ in range(3)])
    for x in range(IMG_SIZE[0]):
        t      = x / IMG_SIZE[0]
        arr[:, x] = (c1 * (1 - t) + c2 * t).astype(np.uint8)
    return Image.fromarray(arr)

def gerar_manchas(idx: int) -> Image.Image:
    """Manchas/blobs coloridos — superfície suja ou textura."""
    img  = Image.new("RGB", IMG_SIZE, cor_fundo())
    draw = ImageDraw.Draw(img)
    for _ in range(random.randint(5, 15)):
        x, y = random.randint(0, IMG_SIZE[0]), random.randint(0, IMG_SIZE[1])
        r    = random.randint(5, 30)
        cor  = (random.randint(0, 200), random.randint(0, 200), random.randint(0, 200))
        draw.ellipse((x - r, y - r, x + r, y + r), fill=cor)
    return ruido_gaussiano(img, 20).filter(ImageFilter.GaussianBlur(2))

def gerar_linhas_aleatorias(idx: int) -> Image.Image:
    """Linhas cruzadas — simula superfície riscada ou textura de tecido."""
    img  = Image.new("RGB", IMG_SIZE, cor_fundo())
    draw = ImageDraw.Draw(img)
    for _ in range(random.randint(10, 25)):
        x1, y1 = random.randint(0, IMG_SIZE[0]), random.randint(0, IMG_SIZE[1])
        x2, y2 = random.randint(0, IMG_SIZE[0]), random.randint(0, IMG_SIZE[1])
        cor  = (random.randint(0, 180), random.randint(0, 180), random.randint(0, 180))
        draw.line((x1, y1, x2, y2), fill=cor, width=random.randint(1, 4))
    return ruido_gaussiano(img)

GERADORES_NAO_PECA = [
    gerar_fundo_solido,
    gerar_gradiente,
    gerar_manchas,
    gerar_linhas_aleatorias,
]

# ── Divisão em splits ──────────────────────────────────────────────────────────

def dividir_indices(n: int):
    idxs = list(range(n))
    random.shuffle(idxs)
    t1 = int(n * SPLIT[0])
    t2 = int(n * (SPLIT[0] + SPLIT[1]))
    return idxs[:t1], idxs[t1:t2], idxs[t2:]

def split_name(fase: int) -> str:
    return ("train", "validation", "test")[fase]

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    criar_pastas()

    # --- Geração das imagens de PEÇA ---
    print(f"Gerando {N_PECA} imagens de PEÇA...")
    train_ids, val_ids, test_ids = dividir_indices(N_PECA)
    splits_map = {i: 0 for i in train_ids}
    splits_map.update({i: 1 for i in val_ids})
    splits_map.update({i: 2 for i in test_ids})

    for i in range(N_PECA):
        gerador = random.choice(GERADORES_PECA)
        img     = gerador(i)
        fase    = splits_map[i]
        salvar_imagem(img, "peca", split_name(fase), i)

    # --- Geração das imagens de NÃO PEÇA ---
    print(f"Gerando {N_NAO_PECA} imagens de NÃO PEÇA...")
    train_ids, val_ids, test_ids = dividir_indices(N_NAO_PECA)
    splits_map = {i: 0 for i in train_ids}
    splits_map.update({i: 1 for i in val_ids})
    splits_map.update({i: 2 for i in test_ids})

    for i in range(N_NAO_PECA):
        gerador = random.choice(GERADORES_NAO_PECA)
        img     = gerador(i)
        fase    = splits_map[i]
        salvar_imagem(img, "nao_peca", split_name(fase), i)

    # --- Resumo ---
    total = N_PECA + N_NAO_PECA
    print("\n✅ Dataset gerado com sucesso!")
    print(f"   Total de imagens : {total}")
    print(f"   Train            : ~{int(total * SPLIT[0])}")
    print(f"   Validation       : ~{int(total * SPLIT[1])}")
    print(f"   Test             : ~{int(total * SPLIT[2])}")
    print(f"   Pasta de saída   : ./{OUTPUT_DIR}/")
    print("\nEstrutura gerada:")
    print("  dataset/")
    for s in ("train", "validation", "test"):
        for c in ("peca", "nao_peca"):
            print(f"    {s}/{c}/")

if __name__ == "__main__":
    main()
