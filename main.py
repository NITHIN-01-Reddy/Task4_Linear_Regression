from src.data_loader import load_dataset

from src.preprocess import preprocess_data

from src.train import train_model

from src.evaluate import evaluate_model

from src.visualize import plot_sigmoid

from src.save_model import save_model

def main():

    print("=" * 60)
    print("LOGISTIC REGRESSION CLASSIFICATION")
    print("=" * 60)

    X_train, X_test, y_train, y_test = load_dataset()

    X_train, X_test = preprocess_data(
        X_train,
        X_test
    )

    model = train_model(
        X_train,
        y_train
    )

    evaluate_model(
        model,
        X_test,
        y_test
    )

    save_model(model)

    plot_sigmoid()

    print("\nProject Completed Successfully!")

if __name__ == "__main__":
    main()