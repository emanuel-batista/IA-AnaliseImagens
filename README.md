# Reconhecimento de Peças Industriais com CNN

Projeto de classificação binária de imagens usando Redes Neurais Convolucionais (CNN) com TensorFlow/Keras.
O objetivo é distinguir **peças industriais** (`peca`) de **não peças** (`nao_peca`) a partir de imagens sintéticas geradas proceduralmente.

---

## Resultados

| Métrica | Valor |
|---|---|
| Acurácia (treino) | 100% |
| Acurácia (validação) | 100% |
| Acurácia (teste) | 100% |
| Loss (teste) | ~0.0002 |

> Resultados perfeitos são esperados neste contexto pois o dataset é sintético e as classes são visualmente muito distintas.

---

## Estrutura do projeto

```
andre1805/
├── gerar_dataset.py          # Gerador de imagens sintéticas
├── analisar.py               # Treinamento, avaliação e predições
├── analisar.ipynb            # Notebook Jupyter equivalente
├── api.py                    # Servidor da API com FastAPI
├── modelo_pecas.h5           # Modelo CNN treinado
├── dataset/
│   ├── train/                # 700 imagens (70%)
│   │   ├── peca/             # 350 imagens
│   │   └── nao_peca/         # 350 imagens
│   ├── validation/           # 198 imagens (20%)
│   │   ├── peca/
│   │   └── nao_peca/
│   └── test/                 # 102 imagens (10%)
│       ├── peca/
│       └── nao_peca/
├── historico_treinamento.png # Gráfico de acurácia e loss por época
├── predicoes.png             # Amostra visual das predições
└── resultados_teste.csv      # Predições completas do conjunto de teste
```

---

## Dataset

1.000 imagens sintéticas PNG de 128×128 pixels, geradas com Pillow e NumPy.

### Classe `peca` (500 imagens)
Simulações de peças industriais metálicas:
- **Parafuso** — cabeça hexagonal com furo central
- **Engrenagem** — disco dentado com furo central
- **Retangular** — chapa plana com furos nas extremidades
- **Cilindro** — anel/tubo visto de frente

### Classe `nao_peca` (500 imagens)
Fundos e texturas sem estrutura industrial:
- Fundo sólido colorido
- Gradiente linear
- Manchas e blobs coloridos
- Linhas cruzadas aleatórias

Todas as imagens recebem ruído gaussiano e blur para simular condições reais.

---

## Arquitetura da CNN

```
Input (128, 128, 3)
    │
Conv2D(32, 3×3, relu)   → detecta bordas e texturas simples
MaxPooling2D(2×2)
    │
Conv2D(64, 3×3, relu)   → detecta formas geométricas
MaxPooling2D(2×2)
    │
Conv2D(64, 3×3, relu)   → detecta padrões complexos
    │
Flatten
Dense(64, relu)
Dense(1, sigmoid)        → saída: 0.0 = nao_peca / 1.0 = peca
```

**Total de parâmetros:** 3.267.713

**Compilação:**
- Otimizador: Adam
- Loss: Binary Crossentropy
- Métrica: Accuracy

---

## Como executar

### 1. Instalar dependências

```bash
pip install tensorflow pillow numpy matplotlib fastapi uvicorn python-multipart
```

### 2. Gerar o dataset

```bash
python gerar_dataset.py
```

### 3. Treinar e avaliar o modelo

```bash
python analisar.py
```

Ou abrir `analisar.ipynb` no Jupyter.

### 4. Iniciar a API de Predição

O modelo salvo em `modelo_pecas.h5` pode ser servido via API. Inicie a API com Uvicorn:

```bash
uvicorn api:app --reload
```

Acesse **http://127.0.0.1:8000/docs** no navegador para testar o envio de imagens via Swagger UI (rota `/predict/`).

### 5. Saídas geradas

| Arquivo | Conteúdo |
|---|---|
| `modelo_pecas.h5` | Arquivo que armazena o modelo treinado |
| `historico_treinamento.png` | Gráfico de acurácia e loss por época |
| `predicoes.png` | Grade com 10 predições anotadas (verde = correto, vermelho = errado) |
| `resultados_teste.csv` | Predições completas: arquivo, classe real, classe predita, confiança |

---

## Configurações principais

Em `gerar_dataset.py`:
```python
IMG_SIZE   = (128, 128)
N_PECA     = 500
N_NAO_PECA = 500
SPLIT      = (0.70, 0.20, 0.10)
SEED       = 42
```

Em `analisar.py`:
```python
IMG_SIZE   = (128, 128)
BATCH_SIZE = 32
EPOCHS     = 10
```

---

## Referência

Algoritmo baseado em: [aannddrree/disciplinaIA — algoritmotreinamentoreconhecimentoimagem0_9.ipynb](https://github.com/aannddrree/disciplinaIA/blob/main/algoritmotreinamentoreconhecimentoimagem0_9.ipynb)
