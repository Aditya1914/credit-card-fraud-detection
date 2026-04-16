"""
Download the Credit Card Fraud Detection dataset.

Option 1: Automatic download using kagglehub
Option 2: Manual download instructions

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
"""

import os
import shutil

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TARGET_FILE = os.path.join(DATA_DIR, "creditcard.csv")


def download_with_kagglehub():
    try:
        import kagglehub
        path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
        print(f"Dataset downloaded to: {path}")

        for root, dirs, files in os.walk(path):
            for f in files:
                if f.endswith(".csv"):
                    src = os.path.join(root, f)
                    shutil.copy2(src, TARGET_FILE)
                    print(f"Copied to {TARGET_FILE}")
                    return True
    except Exception as e:
        print(f"kagglehub download failed: {e}")
    return False


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(TARGET_FILE):
        print(f"Dataset already exists at {TARGET_FILE}")
        return

    print("Attempting automatic download...")
    if download_with_kagglehub():
        return

    print("\n" + "=" * 60)
    print("MANUAL DOWNLOAD INSTRUCTIONS")
    print("=" * 60)
    print("1. Go to: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
    print("2. Click 'Download' (you'll need a Kaggle account)")
    print("3. Extract the ZIP file")
    print(f"4. Place 'creditcard.csv' in: {DATA_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
