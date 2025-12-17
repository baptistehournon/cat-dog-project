import os
import shutil
import random
import math

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img
from tensorflow import keras
from tensorflow.keras import layers

# (Optionnel) réduire le spam de logs TensorFlow
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# ----- 1. Préparation des dossiers (Partie 1) -----

RAW_DIR = "Asirra_ cat vs dogs"   # nom EXACT de ton dossier brut
BASE_DIR = "data"
CATS_DIR = os.path.join(BASE_DIR, "cats")
DOGS_DIR = os.path.join(BASE_DIR, "dogs")

os.makedirs(CATS_DIR, exist_ok=True)
os.makedirs(DOGS_DIR, exist_ok=True)

for fname in os.listdir(RAW_DIR):
    if not fname.lower().endswith(".jpg"):
        continue

    src = os.path.join(RAW_DIR, fname)

    if fname.lower().startswith("cat"):
        dst = os.path.join(CATS_DIR, fname)
    elif fname.lower().startswith("dog"):
        dst = os.path.join(DOGS_DIR, fname)
    else:
        continue

    if not os.path.exists(dst):
        shutil.copy2(src, dst)

print("Répartition terminée :",
      len(os.listdir(CATS_DIR)), "chats,",
      len(os.listdir(DOGS_DIR)), "chiens")

# ----- 2. Constantes générales -----

IMG_SIZE = (150, 150)
BATCH_SIZE = 32

# ----- 3. Afficher 10 images aléatoires (Partie 1) -----

all_cat_files = [os.path.join(CATS_DIR, f) for f in os.listdir(CATS_DIR)]
all_dog_files = [os.path.join(DOGS_DIR, f) for f in os.listdir(DOGS_DIR)]
all_files = all_cat_files + all_dog_files
random.shuffle(all_files)
sample_paths = all_files[:10]

plt.figure(figsize=(12, 6))
for i, img_path in enumerate(sample_paths):
    img = load_img(img_path, target_size=IMG_SIZE)
    plt.subplot(2, 5, i + 1)
    plt.imshow(img)
    plt.axis("off")
    plt.title("cat" if "cats" in img_path else "dog")
plt.tight_layout()
plt.show()

# ----- 4. ImageDataGenerator + split 70 / 20 / 10 borné (Partie 2) -----

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.3      # 30 % pour val+test [web:179]
)

train_generator = datagen.flow_from_directory(
    BASE_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training",        # 70 %
    shuffle=True
)

valtest_generator = datagen.flow_from_directory(
    BASE_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation",      # 30 % (val+test)
    shuffle=True
)

print("Classes :", train_generator.class_indices)
print("Train images :", train_generator.samples)
print("Val+Test images :", valtest_generator.samples)

valtest_batches = math.ceil(valtest_generator.samples / BATCH_SIZE)
n_val_batches = max(1, int(valtest_batches * (2/3)))   # ~20 %
n_test_batches = max(1, valtest_batches - n_val_batches)  # ~10 %

print("Batches val+test :", valtest_batches)
print("Val batches (~20%) :", n_val_batches)
print("Test batches (~10%) :", n_test_batches)

# ----- 5. Modèle CNN simple + amélioration Dropout (Partie 3 + 5) -----

model = keras.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu",
                  input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),          # Amélioration Partie 5 : Dropout
    layers.Dense(1, activation="sigmoid")
])
# Conv2D(32)→MaxPool, Conv2D(64)→MaxPool, Flatten, Dense(128,ReLU), Dense(1,Sigmoid). [web:188][web:192]

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)  # adam + binary_crossentropy + accuracy. [web:188][web:194]

model.summary()

# ----- 6. Entraînement 5 époques (Partie 4 + 5) -----

EPOCHS = 5

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    validation_data=valtest_generator,
    validation_steps=n_val_batches
)

# ----- 7. Évaluation bornée sur le test -----

valtest_generator.reset()
for _ in range(n_val_batches):
    next(valtest_generator)

test_loss, test_acc = model.evaluate(
    valtest_generator,
    steps=n_test_batches
)
print("Test accuracy :", test_acc)

# ----- 8. Courbes d'entraînement (Partie 4) -----

acc = history.history["accuracy"]
val_acc = history.history["val_accuracy"]
loss = history.history["loss"]
val_loss = history.history["val_loss"]
epochs_range = range(1, len(acc) + 1)

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label="Train acc")
plt.plot(epochs_range, val_acc, label="Val acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy entraînement / validation")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label="Train loss")
plt.plot(epochs_range, val_loss, label="Val loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss entraînement / validation")
plt.legend()

plt.tight_layout()
plt.show()
# ----- 9. Test sur 5 images externes (Partie 6) -----

from tensorflow.keras.preprocessing.image import img_to_array

external_dir = "external1"
external_files = ["chat1.jpg", "chat2.jpg", "chien1.jpg", "chien2.jpg", "chien3.jpg"]

plt.figure(figsize=(12, 6))

for i, fname in enumerate(external_files):
    path = os.path.join(external_dir, fname)

    # 1. Charger l'image
    img = load_img(path, target_size=IMG_SIZE)

    # 2. Prétraiter (resize déjà fait, puis conversion en array + normalisation)
    x = img_to_array(img)
    x = x / 255.0
    x = np.expand_dims(x, axis=0)   # batch de taille 1

    # 3. Prédire
    prob = model.predict(x, verbose=0)[0][0]  # sortie sigmoïde
    # On suppose class_indices = {'cats':0, 'dogs':1}
    prob_cat = 1.0 - prob   # probabilité d'être un chat
    label = f"Prob. chat : {prob_cat*100:.1f}%"

    # 4. Afficher image + prédiction
    plt.subplot(2, 3, i + 1)
    plt.imshow(img)
    plt.axis("off")
    plt.title(label)

plt.tight_layout()
plt.show()
