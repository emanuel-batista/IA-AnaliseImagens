import io
import uvicorn
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile
from PIL import Image

app = FastAPI(title="API de Reconhecimento de Peças")

@app.get("/")
async def root():
    return {
        "message": "Bem-vindo à API de Reconhecimento de Peças.",
        "docs": "Acesse /docs para usar a interface interativa e fazer testes."
    }

IMG_SIZE = (128, 128)
# As classes, por ordem alfabética das pastas: [0: 'nao_peca', 1: 'peca']
CLASS_NAMES = ['nao_peca', 'peca']

# Carregar o modelo
try:
    model = tf.keras.models.load_model("modelo_pecas.h5")
    print("Modelo carregado com sucesso.")
except Exception as e:
    model = None
    print(f"Erro ao carregar o modelo: {e}. Certifique-se de treinar o modelo executando analisar.py novamente para gerar o .h5.")

@app.post("/predict/")
async def predict_image(file: UploadFile = File(...)):
    """
    Recebe um upload de imagem e retorna a predição usando o modelo carregado.
    """
    if model is None:
        return {"error": "O modelo modelo_pecas.h5 não foi carregado corretamente na inicialização."}
    
    try:
        # Ler conteúdo do arquivo enviado
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # Redimensionar para o tamanho usado no treinamento (128, 128)
        image = image.resize(IMG_SIZE)
        
        # Converter para array
        img_array = tf.keras.preprocessing.image.img_to_array(image)
        
        # Expandir dimensões (adicionar a dimensão do lote/batch)
        img_array = np.expand_dims(img_array, axis=0)
        
        # O modelo espera as imagens já normalizadas (entre 0 e 1), conforme o lambda map no analisar.py
        img_array = img_array / 255.0
        
        # Fazer predição
        predictions = model.predict(img_array)
        probabilidade_peca = float(predictions[0][0])
        
        # Usando 0.5 como threshold para a função sigmoid
        classe_idx = 1 if probabilidade_peca > 0.5 else 0
        classe_predita = CLASS_NAMES[classe_idx]
        
        confianca = probabilidade_peca if classe_idx == 1 else 1.0 - probabilidade_peca
        
        return {
            "arquivo": file.filename,
            "classe_predita": classe_predita,
            "probabilidade_bruta_peca": probabilidade_peca,
            "confianca": confianca
        }
        
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    # Rodar o servidor (uvicorn api:app --reload)
    uvicorn.run(app, host="0.0.0.0", port=8000)
