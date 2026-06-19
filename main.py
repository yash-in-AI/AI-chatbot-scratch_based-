from chatbot import FatherChatbot

def main():
    try:
        bot = FatherChatbot()
        bot.chat()
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have trained the model first. Run: python train.py")

if __name__ == "__main__":
    main() 
