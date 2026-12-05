# =============================================================================
# Lab: Image Classification using Convolutional Neural Networks (CIFAR-10)
# Maximilian Dunschede
#
# Contents
#   1. Load and prepare the data
#   2. Model 1: Baseline CNN
#   3. Model 2: Deeper CNN (VGG-style, one block)
#   4. Model 3: Complete VGG architecture
#   5. Model 4: Improved CNN (86.7% test accuracy)
#   6. Model 5: Wide CNN, final model (91.3% test accuracy)
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models, callbacks, optimizers, mixed_precision
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from keras.backend import clear_session
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

np.random.seed(42)

CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']


def plot_history(history, title):
    """Plot the cross-entropy loss and the accuracy curves of one training run."""
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training')
    plt.plot(history.history['val_loss'], label='Validation')
    plt.title(f'Cross-entropy loss - {title}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Training')
    plt.plot(history.history['val_accuracy'], label='Validation')
    plt.title(f'Accuracy - {title}')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.show()


def plot_confusion_matrix(model, x_test, y_test, title):
    """Predict the test set and plot the confusion matrix."""
    y_pred = np.argmax(model.predict(x_test), axis=1)
    y_true = np.argmax(y_test, axis=1)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
        ax=ax, cmap='Blues', xticks_rotation=45)
    plt.title(f'Confusion matrix - {title}')
    plt.show()


# =============================================================================
# 1. Load and prepare the data
# =============================================================================

(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# 1.1 Visualize: 10 x 10 grid with 10 random samples per class
fig, axes = plt.subplots(10, 10, figsize=(12, 12))
for class_id in range(10):
    idx = np.where(y_train.flatten() == class_id)[0]
    chosen = np.random.choice(idx, 10, replace=False)
    for col, img_idx in enumerate(chosen):
        axes[class_id, col].imshow(x_train[img_idx])
        axes[class_id, col].axis('off')
    axes[class_id, 0].set_title(CLASS_NAMES[class_id], loc='left', fontsize=8)
plt.tight_layout()
plt.show()

# 1.2 One-hot encoding of the labels
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# 1.3 Normalize the pixel values from 0-255 to 0-1
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

print(x_train.shape, y_train.shape)


# =============================================================================
# 2. Model 1: Baseline CNN
#    1 Conv(32) -> MaxPool -> Dense(100) -> Dense(10)
#    SGD, 50 epochs, batch size 512  ->  test accuracy 54.0%
# =============================================================================

clear_session()

model_baseline = models.Sequential([
    layers.Input(shape=(32, 32, 3)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(100, activation='relu'),
    layers.Dense(10, activation='softmax')
])
model_baseline.summary()

model_baseline.compile(loss='categorical_crossentropy', optimizer='SGD',
                       metrics=['accuracy'])
history_baseline = model_baseline.fit(x_train, y_train, epochs=50, batch_size=512,
                                      validation_data=(x_test, y_test))

plot_history(history_baseline, 'baseline')
plot_confusion_matrix(model_baseline, x_test, y_test, 'baseline')

test_loss, test_acc = model_baseline.evaluate(x_test, y_test, verbose=0)
print(f'Baseline test accuracy: {test_acc:.4f}')


# =============================================================================
# 3. Model 2: Deeper CNN
#    2 x Conv(32, same padding) -> MaxPool -> Dense(128) -> Dense(10)
#    SGD, 50 epochs, batch size 512  ->  test accuracy about 57%
# =============================================================================

clear_session()

model_deeper = models.Sequential([
    layers.Input(shape=(32, 32, 3)),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])
model_deeper.summary()

model_deeper.compile(loss='categorical_crossentropy', optimizer='SGD',
                     metrics=['accuracy'])
history_deeper = model_deeper.fit(x_train, y_train, epochs=50, batch_size=512,
                                  validation_data=(x_test, y_test))

# Compare baseline and deeper model on the test data
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history_baseline.history['val_loss'], label='Baseline')
plt.plot(history_deeper.history['val_loss'], label='Deeper CNN')
plt.title('Test loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history_baseline.history['val_accuracy'], label='Baseline')
plt.plot(history_deeper.history['val_accuracy'], label='Deeper CNN')
plt.title('Test accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

plot_confusion_matrix(model_deeper, x_test, y_test, 'deeper model')

test_loss, test_acc = model_deeper.evaluate(x_test, y_test, verbose=0)
print(f'Deeper model test accuracy: {test_acc:.4f}')


# =============================================================================
# 4. Model 3: Complete VGG architecture
#    Input resized to 64 x 64; 2 x Conv(64), 2 x Conv(128), 2 x Conv(256),
#    each pair followed by MaxPool -> Dense(128) -> Dense(10)
#    SGD, 10 epochs, batch size 512  ->  test accuracy 36.5%
# =============================================================================

clear_session()

model_vgg = models.Sequential([
    layers.Input(shape=(32, 32, 3)),
    layers.Resizing(64, 64),

    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
    layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])
model_vgg.summary()

model_vgg.compile(loss='categorical_crossentropy', optimizer='SGD',
                  metrics=['accuracy'])
history_vgg = model_vgg.fit(x_train, y_train, epochs=10, batch_size=512,
                            validation_data=(x_test, y_test))

plot_confusion_matrix(model_vgg, x_test, y_test, 'VGG model')


# =============================================================================
# 5. Model 4: Improved CNN  ->  test accuracy 86.7%
#    Changes: data augmentation, three VGG-style blocks with batch
#    normalization and dropout, Adam optimizer, batch size 64,
#    learning-rate schedule and early stopping, 10% validation split
# =============================================================================

clear_session()

# Data augmentation: random flips and shifts, only active during training
augment = models.Sequential([
    layers.RandomFlip('horizontal'),
    layers.RandomTranslation(0.1, 0.1),
])


def conv_block(filters, drop):
    """One VGG-style block: 2 x Conv + batch normalization, max pooling, dropout."""
    return [
        layers.Conv2D(filters, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(filters, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        layers.Dropout(drop),
    ]


model_best = models.Sequential(
    [layers.Input(shape=(32, 32, 3)), augment]
    + conv_block(32, 0.2) + conv_block(64, 0.3) + conv_block(128, 0.4)
    + [layers.Flatten(),
       layers.Dense(128, activation='relu'),
       layers.BatchNormalization(),
       layers.Dropout(0.5),
       layers.Dense(10, activation='softmax')]
)
model_best.summary()

model_best.compile(optimizer=optimizers.Adam(1e-3),
                   loss='categorical_crossentropy', metrics=['accuracy'])

cb = [
    callbacks.ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=4),
    callbacks.EarlyStopping(monitor='val_accuracy', patience=10,
                            restore_best_weights=True),
]

history_best = model_best.fit(x_train, y_train, epochs=30, batch_size=64,
                              validation_split=0.1, callbacks=cb)

test_loss, test_acc = model_best.evaluate(x_test, y_test, verbose=0)
print(f'Improved model test accuracy: {test_acc:.4f}')

plot_history(history_best, 'improved model')
plot_confusion_matrix(model_best, x_test, y_test, 'improved model')


# =============================================================================
# 6. Model 5: Wide CNN, final model  ->  test accuracy 91.3%
#    Changes to model 4: filters doubled (64/128/256), Dense(256),
#    up to 60 epochs, mixed precision for faster training on the GPU
# =============================================================================

clear_session()
mixed_precision.set_global_policy('mixed_float16')

augment = models.Sequential([
    layers.RandomFlip('horizontal'),
    layers.RandomTranslation(0.1, 0.1),
])

model_wide = models.Sequential(
    [layers.Input(shape=(32, 32, 3)), augment]
    + conv_block(64, 0.2) + conv_block(128, 0.3) + conv_block(256, 0.4)
    + [layers.Flatten(),
       layers.Dense(256, activation='relu'),
       layers.BatchNormalization(),
       layers.Dropout(0.5),
       layers.Dense(10, activation='softmax', dtype='float32')]
)
model_wide.summary()

model_wide.compile(optimizer=optimizers.Adam(1e-3),
                   loss='categorical_crossentropy', metrics=['accuracy'])

cb_wide = [
    callbacks.ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=4),
    callbacks.EarlyStopping(monitor='val_accuracy', patience=12,
                            restore_best_weights=True),
]

history_wide = model_wide.fit(x_train, y_train, epochs=60, batch_size=64,
                              validation_split=0.1, callbacks=cb_wide)

test_loss_w, test_acc_w = model_wide.evaluate(x_test, y_test, verbose=0)
print(f'Wide model test accuracy: {test_acc_w:.4f}')

plot_history(history_wide, 'wide model')
plot_confusion_matrix(model_wide, x_test, y_test, 'wide model')

# Save the final model
model_wide.save('cifar10_model.keras', include_optimizer=False)
