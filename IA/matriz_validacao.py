import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

MODELO = "classificador_latinha_MobNet_3_sem_fundo_25_epochs.keras"
PASTA = "dataset_semfundo/validacao"   # mude para outra pasta se quiser
IMG_SIZE = (224, 224)

model = tf.keras.models.load_model(MODELO)

gen = ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
    PASTA,
    target_size=IMG_SIZE,
    batch_size=16,
    class_mode="binary",
    shuffle=False,   # obrigatório, para a ordem bater com os rótulos
)

probs = model.predict(gen).ravel()
pred = (probs > 0.5).astype(int)
real = gen.classes
nomes = list(gen.class_indices.keys())

print(classification_report(real, pred, target_names=nomes))

cm = confusion_matrix(real, pred)
ConfusionMatrixDisplay(cm, display_labels=nomes).plot(cmap="Blues")
plt.title("Matriz de confusão - validação")
plt.savefig("matriz_confusao_validacao.png", dpi=150)
plt.show()

# Lista as imagens que o modelo errou
print("\nImagens erradas:")
for i in np.where(pred != real)[0]:
    print(f"{gen.filenames[i]}  ->  previsto: {nomes[pred[i]]} ({probs[i]:.2f})")