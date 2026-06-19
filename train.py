from utils.preprocess import Preprocessor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import numpy as np
import pickle
import os
import joblib

print("="*50)
print("Step 1: Loading and preprocessing data...")
print("="*50)

prep = Preprocessor()
prep.load_intents()
words, classes, docs = prep.preprocess()
prep.save_preprocessed_data()

print("\n" + "="*50)
print("Step 2: Creating training data...")
print("="*50)

train_x, train_y = prep.create_training_data()

# Convert to numpy arrays
train_x = np.array(train_x)
train_y = np.array(train_y)

print(f"Training samples: {len(train_x)}")
print(f"Input size: {len(train_x[0])}")
print(f"Output size: {len(train_y[0])}")

print("\n" + "="*50)
print("Step 3: Training Scikit-learn Model...")
print("="*50)

# Scale the features
scaler = StandardScaler()
train_x_scaled = scaler.fit_transform(train_x)

# Train Logistic Regression model (updated version)
model = LogisticRegression(
    max_iter=1000,
    solver='lbfgs',
    C=1.0
)

# Convert one-hot encoded y to single labels
train_y_labels = np.argmax(train_y, axis=1)
model.fit(train_x_scaled, train_y_labels)

print(f"Model trained successfully!")
print(f"Classes: {classes}")

print("\n" + "="*50)
print("Step 4: Saving Model and Data...")
print("="*50)

os.makedirs('model', exist_ok=True)

# Save the model
joblib.dump(model, 'model/chatbot_model.pkl')

# Save the scaler
joblib.dump(scaler, 'model/scaler.pkl')

# Save classes and words
with open('model/classes.pkl', 'wb') as f:
    pickle.dump(classes, f)
with open('model/words.pkl', 'wb') as f:
    pickle.dump(words, f)

print(f"\n✅ Model trained and saved successfully!")
print(f"✅ Model saved at: model/chatbot_model.pkl")
print(f"✅ Total classes: {len(classes)}")
