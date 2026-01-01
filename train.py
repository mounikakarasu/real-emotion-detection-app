import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_dir = r"C:\Users\karas\Documents\Real_emotion_detection\train"
test_dir = r"C:\Users\karas\Documents\Real_emotion_detection\test"

IMG_HEIGHT, IMG_WIDTH = 64, 64
BATCH_SIZE = 64

print("Loading images")

train_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

#trainingdata
try:
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode="grayscale",
        class_mode='categorical',
        shuffle=True
    )
except FileNotFoundError:
    print(f"ERROR: Could not find train folder at: {train_dir}")
    exit()

#validationdata
try:
    validation_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        color_mode="grayscale",
        class_mode='categorical'
    )
except FileNotFoundError:
    print(f"ERROR: Could not find test folder at: {test_dir}")
    exit()

print("building model")
model = Sequential([
    #Layer1
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 1)),
    MaxPooling2D((2, 2)),
    Dropout(0.2),
    
    #Layer2
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Dropout(0.2),
    
    #Layer3
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Dropout(0.2),
    
    Flatten(),
    Dense(256, activation='relu'),
    Dense(128, activation='relu'),
    Dense(7, activation='softmax')  
])

model.compile(optimizer='adam', 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])

print("Starting training")
history = model.fit(
    train_generator,
    epochs=15,
    validation_data=validation_generator
)

model.save('model.h5')
print("model saved")