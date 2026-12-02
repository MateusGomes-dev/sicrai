import json

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ----------------------------
# Configurações
# ----------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS_FASE1 = 15
EPOCHS_FASE2 = 25
DATASET_DIR = r"C:\Users\mateu\Downloads\Sicrai_sf\sicrai\IA\dataset_semfundo"
MODELO_SAIDA = "classificador_latinha_MobNet_3_sem_fundo2.keras"
LIMIAR_SAIDA = "limiar_v3.json"

# ----------------------------
# 1. Preparar os dados
#    IMPORTANTE: usar preprocess_input (escala -1..1) no treino, validação,
#    teste E na hora de prever (prever_latinha.py / servidor_ia.py).
# ----------------------------
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    fill_mode="constant",
    cval=128,  # mesmo cinza do fundo removido (rembg)
)

eval_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_generator = train_datagen.flow_from_directory(
    f"{DATASET_DIR}/train",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
)

val_generator = eval_datagen.flow_from_directory(
    f"{DATASET_DIR}/validation",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False,  # necessário para escolher o limiar com as previsões
)

test_generator = eval_datagen.flow_from_directory(
    f"{DATASET_DIR}/test",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False,
)

print("Classes encontradas:", train_generator.class_indices)
# Esperado: {'latinhas': 0, 'nao_latinhas': 1}

# Pesos de classe para compensar desbalanceamento
contagem = np.bincount(train_generator.classes)
total = contagem.sum()
class_weight = {i: total / (len(contagem) * c) for i, c in enumerate(contagem)}
print("class_weight:", class_weight)

# ----------------------------
# 2. Modelo com transfer learning
# ----------------------------
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(1, activation="sigmoid"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# ----------------------------
# 3. Fase 1 - base congelada
# ----------------------------
early_stop_fase1 = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=7, restore_best_weights=True
)

history = model.fit(
    train_generator,
    epochs=EPOCHS_FASE1,
    validation_data=val_generator,
    class_weight=class_weight,
    callbacks=[early_stop_fase1],
)

# ----------------------------
# 4. Fase 2 - fine-tuning (BatchNorm continua congelada)
# ----------------------------
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

callbacks_fase2 = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=7, restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7, verbose=1
    ),
]

history_fine = model.fit(
    train_generator,
    epochs=EPOCHS_FASE2,
    validation_data=val_generator,
    class_weight=class_weight,
    callbacks=callbacks_fase2,
)

# ----------------------------
# 5. Salvar o modelo (antes dos gráficos, para não perder o treino)
# ----------------------------
model.save(MODELO_SAIDA)
print(f"Modelo salvo como {MODELO_SAIDA}")

# ----------------------------
# 6. Escolher o limiar na VALIDAÇÃO (não no teste)
# ----------------------------
val_generator.reset()
val_probs = model.predict(val_generator).ravel()
val_true = val_generator.classes

melhor_limiar, melhor_score = 0.5, -1.0
for limiar in np.arange(0.20, 0.81, 0.05):
    pred = (val_probs >= limiar).astype(int)
    rec_lat = np.mean(pred[val_true == 0] == 0)  # latinhas acertadas
    rec_out = np.mean(pred[val_true == 1] == 1)  # não-latinhas acertadas
    score = (rec_lat + rec_out) / 2              # acurácia balanceada
    if score > melhor_score:
        melhor_limiar, melhor_score = float(limiar), float(score)

print(f"Melhor limiar na validação: {melhor_limiar:.2f} (acc. balanceada {melhor_score:.4f})")
with open(LIMIAR_SAIDA, "w") as f:
    json.dump({"limiar": melhor_limiar, "class_indices": train_generator.class_indices}, f)

# ----------------------------
# 7. Avaliar no TESTE (dados que o modelo nunca viu)
# ----------------------------
test_generator.reset()
test_probs = model.predict(test_generator).ravel()
test_true = test_generator.classes

for limiar in (0.5, melhor_limiar):
    pred = (test_probs >= limiar).astype(int)
    acc = np.mean(pred == test_true)
    ok_lat = int(np.sum((pred == 0) & (test_true == 0)))
    ok_out = int(np.sum((pred == 1) & (test_true == 1)))
    n_lat = int(np.sum(test_true == 0))
    n_out = int(np.sum(test_true == 1))
    print(
        f"Teste com limiar {limiar:.2f} -> acurácia: {acc:.4f} | "
        f"latinhas {ok_lat}/{n_lat} | nao_latinhas {ok_out}/{n_out}"
    )

# Lista os erros para você olhar as imagens e achar padrões
pred_final = (test_probs >= melhor_limiar).astype(int)
erros = np.where(pred_final != test_true)[0]
print(f"\n{len(erros)} imagens erradas no teste (limiar {melhor_limiar:.2f}):")
for i in erros:
    print(f"  {test_generator.filenames[i]}  prob_nao_latinha={test_probs[i]:.3f}")

# ----------------------------
# 8. Plotar Loss e Accuracy
# ----------------------------
fase1_epochs = len(history.history["loss"])

loss = history.history["loss"] + history_fine.history["loss"]
val_loss = history.history["val_loss"] + history_fine.history["val_loss"]
accuracy = history.history["accuracy"] + history_fine.history["accuracy"]
val_accuracy = history.history["val_accuracy"] + history_fine.history["val_accuracy"]
epochs_range = range(1, len(loss) + 1)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs_range, loss, "b-", label="Train Loss")
plt.plot(epochs_range, val_loss, "r-", label="Validation Loss")
plt.axvline(x=fase1_epochs + 0.5, color="gray", linestyle="--", label="Início Fine-tuning")
plt.title("Loss ao longo das épocas - Config 3 (v3)")
plt.xlabel("Épocas")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epochs_range, accuracy, "b-", label="Train Accuracy")
plt.plot(epochs_range, val_accuracy, "r-", label="Validation Accuracy")
plt.axvline(x=fase1_epochs + 0.5, color="gray", linestyle="--", label="Início Fine-tuning")
plt.title("Accuracy ao longo das épocas - Config 3 (v3)")
plt.xlabel("Épocas")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("grafico_config3_v3.png", dpi=150)
plt.show()