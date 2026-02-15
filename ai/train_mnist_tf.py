# Простой MNIST классификатор на TensorFlow/Keras
# Қолдану: python train_mnist_tf.py
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
import numpy as np

# Деректерді жүктеу
(x_train, y_train), (x_test, y_test) = mnist.load_data()
# Нормализация және форматтау
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
# Add channel dimension
x_train = np.expand_dims(x_train, -1)  # (num, 28,28,1)
x_test = np.expand_dims(x_test, -1)
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# Модельді құру (қарапайым CNN)
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# Оқыту
model.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.1)

# Бағалау
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"Test accuracy: {test_acc:.4f}")

# Модельді сақтау
model.save("mnist_cnn.h5")
print("Saved model to mnist_cnn.h5")