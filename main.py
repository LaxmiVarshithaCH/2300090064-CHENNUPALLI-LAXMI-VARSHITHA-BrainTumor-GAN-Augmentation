import os

def run_gan():
    print("🚀 Running GAN Training...")
    os.system("python src/gan/train_gan.py")

def run_baseline_classifier():
    print("🚀 Training Baseline Classifier...")
    os.system("python src/classifier/train_baseline.py")

def run_augmentation():
    print("🚀 Running GAN Augmentation...")
    os.system("python src/classifier/train_augmented.py")

def run_evaluation():
    print("🚀 Running Evaluation...")
    os.system("python src/evaluation/run_evaluation.py")

def run_all():
    run_gan()
    run_baseline_classifier()
    run_augmentation()
    run_evaluation()

if __name__ == "__main__":
    print("""
Select option:
1 → GAN Training
2 → Baseline Classifier
3 → GAN Augmentation
4 → Evaluation
5 → Run Full Pipeline
""")

    choice = input("Enter choice: ")

    if choice == "1":
        run_gan()
    elif choice == "2":
        run_baseline_classifier()
    elif choice == "3":
        run_augmentation()
    elif choice == "4":
        run_evaluation()
    elif choice == "5":
        run_all()
    else:
        print("Invalid choice")