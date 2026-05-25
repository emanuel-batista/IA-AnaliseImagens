import csv
import pathlib
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# --- Configuração ---
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10
DATASET_DIR = "dataset"

# --- Carregamento dos dados ---
train_data = tf.keras.utils.image_dataset_from_directory(
    f"{DATASET_DIR}/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
)

val_data = tf.keras.utils.image_dataset_from_directory(
    f"{DATASET_DIR}/validation",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
)

test_data = tf.keras.utils.image_dataset_from_directory(
    f"{DATASET_DIR}/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False,
)

class_names = train_data.class_names

# Normalização integrada ao pipeline
rescale = layers.Rescaling(1.0 / 255)
train_data = train_data.map(lambda x, y: (rescale(x), y))
val_data   = val_data.map(lambda x, y: (rescale(x), y))
test_data  = test_data.map(lambda x, y: (rescale(x), y))

# --- Modelo CNN ---
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(128, 128, 3)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# --- Treinamento ---
history = model.fit(
    train_data,
    epochs=EPOCHS,
    validation_data=val_data,
)

# --- Avaliação no conjunto de teste ---
test_loss, test_accuracy = model.evaluate(test_data)
print(f"\nLoss no teste:     {test_loss:.4f}")
print(f"Acurácia no teste: {test_accuracy:.4f}")

# --- Histórico de treinamento ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history.history["accuracy"], label="Treino")
ax1.plot(history.history["val_accuracy"], label="Validação")
ax1.set_title("Acurácia por época")
ax1.set_xlabel("Época")
ax1.set_ylabel("Acurácia")
ax1.legend()

ax2.plot(history.history["loss"], label="Treino")
ax2.plot(history.history["val_loss"], label="Validação")
ax2.set_title("Loss por época")
ax2.set_xlabel("Época")
ax2.set_ylabel("Loss")
ax2.legend()

plt.tight_layout()
plt.savefig("historico_treinamento.png")
plt.show()

# --- Coleta de todas as predições do teste ---
all_images, all_true, all_pred, all_conf = [], [], [], []

for images_batch, labels_batch in test_data:
    confs = model.predict(images_batch, verbose=0).flatten()
    preds = (confs > 0.5).astype(int)
    all_images.append(images_batch.numpy())
    all_true.extend(labels_batch.numpy().astype(int).flatten())
    all_pred.extend(preds)
    all_conf.extend(confs)

all_images = np.concatenate(all_images)

# --- Exportação CSV ---
file_paths = sorted(
    pathlib.Path(DATASET_DIR, "test").rglob("*.png"),
    key=lambda p: (p.parent.name, p.name),
)

with open("resultados_teste.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["arquivo", "classe_real", "classe_predita", "confianca", "correto"])
    for path, true_idx, pred_idx, conf in zip(file_paths, all_true, all_pred, all_conf):
        true_label = class_names[true_idx]
        pred_label = class_names[pred_idx]
        writer.writerow([path.name, true_label, pred_label, f"{conf:.4f}", true_label == pred_label])

print(f"\nCSV salvo em: resultados_teste.csv ({len(all_true)} amostras)")

# --- Visualização com amostras de ambas as classes ---
indices_peca     = [i for i, t in enumerate(all_true) if t == class_names.index("peca")][:5]
indices_nao_peca = [i for i, t in enumerate(all_true) if t == class_names.index("nao_peca")][:5]
sample_indices   = indices_nao_peca + indices_peca

plt.figure(figsize=(12, 6))
for plot_pos, i in enumerate(sample_indices, start=1):
    plt.subplot(2, 5, plot_pos)
    plt.imshow(all_images[i])
    true_label = class_names[all_true[i]]
    pred_label = class_names[all_pred[i]]
    color = "green" if true_label == pred_label else "red"
    plt.title(f"Real: {true_label}\nPred: {pred_label}", color=color, fontsize=8)
    plt.axis("off")

plt.suptitle("Predições — 5 nao_peca + 5 peca")
plt.tight_layout()
plt.savefig("predicoes.png")
plt.show()

# --- Salvar o modelo ---
model.save("modelo_pecas.h5")
print("\nModelo salvo em: modelo_pecas.h5")
