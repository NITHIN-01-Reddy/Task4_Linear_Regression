from sklearn.linear_model import LogisticRegression


def train_model(X_train, y_train):
    
    print("\nTraining Logistic Regression Model...")
    print("-" * 40)

    model = LogisticRegression(
        random_state=42,
        max_iter=1000
    )

    model.fit(X_train, y_train)

    print("Training Completed Successfully!")

    return model