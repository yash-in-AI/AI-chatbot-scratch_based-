import json
import nltk
import numpy as np
import pickle
from nltk.stem import WordNetLemmatizer
import os

# Download all required NLTK data
nltk.download('punkt_tab')
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')

class Preprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.words = []
        self.classes = []
        self.documents = []
        self.ignore_words = ['?', '!', '.', ',']
    
    def load_intents(self):
        with open('training/intents.json', 'r', encoding='utf-8') as f:
            self.intents = json.load(f)
        return self.intents
    
    def preprocess(self):
        for intent in self.intents['intents']:
            for pattern in intent['patterns']:
                w = nltk.word_tokenize(pattern)
                self.words.extend(w)
                self.documents.append((w, intent['tag']))
                if intent['tag'] not in self.classes:
                    self.classes.append(intent['tag'])
        
        self.words = [self.lemmatizer.lemmatize(w.lower()) for w in self.words if w not in self.ignore_words]
        self.words = sorted(list(set(self.words)))
        self.classes = sorted(list(set(self.classes)))
        return self.words, self.classes, self.documents
    
    def create_training_data(self):
        training = []
        output_empty = [0] * len(self.classes)
        
        for doc in self.documents:
            bag = []
            pattern_words = [self.lemmatizer.lemmatize(word.lower()) for word in doc[0]]
            for w in self.words:
                bag.append(1) if w in pattern_words else bag.append(0)
            
            output_row = list(output_empty)
            output_row[self.classes.index(doc[1])] = 1
            training.append([bag, output_row])
        
        np.random.shuffle(training)
        training = np.array(training, dtype=object)
        return list(training[:, 0]), list(training[:, 1])
    
    def save_preprocessed_data(self):
        os.makedirs('model', exist_ok=True)
        with open('model/words.pkl', 'wb') as f:
            pickle.dump(self.words, f)
        with open('model/classes.pkl', 'wb') as f:
            pickle.dump(self.classes, f) 
