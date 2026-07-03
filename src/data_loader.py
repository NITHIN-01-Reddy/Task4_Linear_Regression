from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import pandas as pd


def load_dataset(test_size=0.2, random_state=42):
    """
    Load the Breast Cancer dataset.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """

    # Load dataset
    dataset = load_breast_cancer()

    # Features
    X = pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )

    # Target
    y = pd.Series(
        dataset.target,
        name="Target"
    )

    print("\nDataset Loaded Successfully")
    print("-" * 40)

    print(f"Samples : {X.shape[0]}")
    print(f"Features: {X.shape[1]}")

    print("\nClass Distribution")
    print(y.value_counts())

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    print("\nTrain-Test Split Completed")

    print(f"Training Samples : {len(X_train)}")
    print(f"Testing Samples  : {len(X_test)}")

    return X_train, X_test, y_train, y_test