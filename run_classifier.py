"""
Quick Start Script for Apple Disease Classification
Optimized for 95%+ Accuracy
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    print("Installing requirements...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

def run_single_model():
    """Run the optimized single model classifier"""
    print("Running optimized single model classifier...")
    os.system("python apple_disease_classifier.py")

def run_ensemble():
    """Run the ensemble classifier for maximum accuracy"""
    print("Running ensemble classifier for maximum accuracy...")
    os.system("python ensemble_classifier.py")

def main():
    print("Apple Disease Classification - 95%+ Accuracy System")
    print("=" * 50)
    
    choice = input("""
Choose training method:
1. Single Model (EfficientNet-B4 with advanced techniques)
2. Ensemble Model (Multiple architectures for maximum accuracy)
3. Install requirements only

Enter choice (1-3): """)
    
    if choice == "3":
        install_requirements()
        return
    
    # Install requirements first
    try:
        install_requirements()
    except Exception as e:
        print(f"Error installing requirements: {e}")
        return
    
    if choice == "1":
        run_single_model()
    elif choice == "2":
        run_ensemble()
    else:
        print("Invalid choice. Please run again.")

if __name__ == "__main__":
    main()