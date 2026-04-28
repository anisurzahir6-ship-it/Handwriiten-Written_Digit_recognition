import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten

# 🔹 Load and train model
(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = x_train / 255.0
x_test = x_test / 255.0

model = Sequential([
    Flatten(input_shape=(28, 28)),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("Training model...")
model.fit(x_train, y_train, epochs=3)

# 🔹 GUI setup
root = tk.Tk()
root.title("Digit Recognition")

canvas = tk.Canvas(root, width=280, height=280, bg='black')
canvas.pack()

image = Image.new("L", (280, 280), color=0)
draw = ImageDraw.Draw(image)

def draw_lines(event):
    x, y = event.x, event.y
    canvas.create_oval(x, y, x+10, y+10, fill='white', outline='white')
    draw.ellipse([x, y, x+10, y+10], fill=255)

canvas.bind("<B1-Motion>", draw_lines)

def clear_canvas():
    canvas.delete("all")
    draw.rectangle([0, 0, 280, 280], fill=0)

def predict_digit():
    img = image.resize((28, 28))
    img = np.array(img) / 255.0
    img = img.reshape(1, 28, 28)

    prediction = model.predict(img)
    digit = np.argmax(prediction)

    label.config(text=f"Prediction: {digit}")

btn_frame = tk.Frame(root)
btn_frame.pack()

predict_btn = tk.Button(btn_frame, text="Predict", command=predict_digit)
predict_btn.grid(row=0, column=0)

clear_btn = tk.Button(btn_frame, text="Clear", command=clear_canvas)
clear_btn.grid(row=0, column=1)

label = tk.Label(root, text="Draw a digit", font=("Arial", 16))
label.pack()

root.mainloop()