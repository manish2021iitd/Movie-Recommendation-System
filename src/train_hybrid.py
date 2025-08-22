from .train_content import main as train_content
from .train_collab import main as train_collab

def main():
    train_content()
    train_collab()
    print("Hybrid training complete. Models saved in models/")

if __name__ == "__main__":
    main()
