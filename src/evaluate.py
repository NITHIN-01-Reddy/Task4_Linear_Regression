import os

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score,
    roc_curve
)


def evaluate_model(model, X_test, y_test):

    print("\nEvaluating Model...")
    print("-" * 40)

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"ROC AUC  : {auc:.4f}")

    print("\nClassification Report\n")
    print(classification_report(y_test, y_pred))

    os.makedirs("outputs", exist_ok=True)

    with open("outputs/metrics.txt", "w") as file:

        file.write(f"Accuracy : {accuracy:.4f}\n")
        file.write(f"Precision: {precision:.4f}\n")
        file.write(f"Recall   : {recall:.4f}\n")
        file.write(f"ROC AUC  : {auc:.4f}\n\n")
        file.write(classification_report(y_test, y_pred))

    os.makedirs("images", exist_ok=True)

    # -------------------------
    # Confusion Matrix
    # -------------------------

    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm
    )

    disp.plot(cmap="Blues")

    plt.title("Confusion Matrix")

    plt.savefig(
        "images/confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -------------------------
    # ROC Curve
    # -------------------------

    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_prob
    )

    plt.figure(figsize=(7,5))

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"AUC = {auc:.3f}"
    )

    plt.plot([0,1],[0,1],'--')

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve")

    plt.legend()

    plt.grid()

    plt.savefig(
        "images/roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # -------------------------
    # Threshold Tuning
    # -------------------------

    print("\nThreshold Tuning (0.3)")

    threshold = 0.30

    custom_prediction = (y_prob >= threshold).astype(int)

    custom_precision = precision_score(
        y_test,
        custom_prediction
    )

    custom_recall = recall_score(
        y_test,
        custom_prediction
    )

    print(f"Precision : {custom_precision:.4f}")
    print(f"Recall    : {custom_recall:.4f}")