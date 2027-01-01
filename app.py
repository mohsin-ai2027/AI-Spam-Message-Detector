import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv("spam.csv")

# Prepare data
X = data["message"]
y = data["label"]

# Split data
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Convert text into numbers
vectorizer = CountVectorizer()

X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Check accuracy
accuracy = model.score(X_test, y_test)
print("Test Accuracy:", accuracy * 100, "%")

# Test your own message

import tkinter as tk
from tkinter import messagebox

def check_message():
    message = entry.get()
    message_data = vectorizer.transform([message])
    prediction = model.predict(message_data)
    if prediction[0] == "spam":
        result_label.config(
            text="SPAM MESSAGE!",
            fg="red"
        )
    else:
        result_label.config(
            text="NOT SPAM",
            fg="green"
        )
def clear_message():
     entry.delete(0, tk.END)
     result_label.config(
        text="Result will appear here",
        fg="white"
    )
root = tk.Tk()
root.title("AI Spam Message Detector")
root.geometry("500x350")
root.config(bg="#101827")

# Heading
heading = tk.Label(
    root,
    text="AI SPAM MESSAGE DETECTOR",
    font=("Arial", 18, "bold"),
    bg="#101827",
    fg="white"
)
heading.pack(pady=25)

# Input box
entry = tk.Entry(root, font=("Arial", 13), width=35)
entry.pack(pady=15)

# Button
button = tk.Button(
    root,
    text="Check Message",
    bg="#2563eb",
    fg="white",
    activebackground="#1d4ed8",
    font=("Arial", 13, "bold"),
    command=check_message
)
button.pack(pady=15)

# Result
result_label = tk.Label(
    root,
    text="Result will appear here",
    font=("Arial", 14, "bold"),
    bg="#101827",
    fg="white",
)
result_label.pack(pady=20)
clear_button = tk.Button(
    root,
    text="Clear",
    font=("Arial", 12, "bold"),
    command=clear_message
)
clear_button.pack(pady=10)
about_label = tk.Label(
    root,
    text="Developed as an AI Project",
    font=("Arial", 9),
    bg="#101827",
    fg="lightgray"
)
about_label.pack(pady=5)
root.mainloop()