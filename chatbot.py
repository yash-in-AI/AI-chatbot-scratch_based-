import numpy as np
import pickle
import json
import nltk
import random
import joblib
from nltk.stem import WordNetLemmatizer

class FatherChatbot:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        
        # Load trained model and data
        self.model = joblib.load('model/chatbot_model.pkl')
        self.scaler = joblib.load('model/scaler.pkl')
        
        with open('model/classes.pkl', 'rb') as f:
            self.classes = pickle.load(f)
        with open('model/words.pkl', 'rb') as f:
            self.words = pickle.load(f)
        with open('training/intents.json', 'r', encoding='utf-8') as f:
            self.intents = json.load(f)
        
        print("✅ Chatbot loaded successfully!")
    
    def clean_sentence(self, sentence):
        words = nltk.word_tokenize(sentence)
        words = [self.lemmatizer.lemmatize(w.lower()) for w in words]
        return words
    
    def bag_of_words(self, sentence):
        words = self.clean_sentence(sentence)
        bag = [0] * len(self.words)
        for w in words:
            for i, word in enumerate(self.words):
                if word == w:
                    bag[i] = 1
        return np.array([bag])
    
    def predict(self, sentence):
        bow = self.bag_of_words(sentence)
        bow_scaled = self.scaler.transform(bow)
        
        # Get prediction probabilities
        prob = self.model.predict_proba(bow_scaled)[0]
        
        # Get top prediction with confidence
        max_prob = max(prob)
        if max_prob < 0.4:  # Confidence threshold
            return None
        
        pred_class_idx = self.model.predict(bow_scaled)[0]
        return self.classes[pred_class_idx]
    
    def response(self, tag):
        for intent in self.intents['intents']:
            if intent['tag'] == tag:
                return random.choice(intent['responses'])
        return "Please ask just about my father's profession."
    
    def chat(self):
        print("\n" + "="*50)
        print("🤖 Father's Profession Chatbot 🤖")
        print("="*50)
        print("Ask me anything about my father's job!")
        print("Type 'exit' to quit")
        print("="*50 + "\n")
        
        while True:
            user = input("You: ").strip().lower()
            if user == 'exit':
                print("\nChatbot: Goodbye! 👋")
                break
            
            if not user:
                print("Chatbot: Please ask a question.\n")
                continue
            
            tag = self.predict(user)
            if tag:
                print(f"Chatbot: {self.response(tag)}\n")
            else:
                print(f"Chatbot: Please ask just about my father's profession.\n")
