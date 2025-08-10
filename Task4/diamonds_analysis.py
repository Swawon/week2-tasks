# diamonds_analysis.py
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix
from sklearn.preprocessing import PolynomialFeatures
from sklearn.decomposition import PCA
import statsmodels.api as sm

from utils import (
    ensure_results_dir, load_data, introduce_missing_for_demo, basic_cleaning,
    feature_engineering, prepare_features, save_statsmodels_summary,
    plot_and_save_feature_importance, save_confusion_matrix, save_corr_matrix
)

def run():
    results_dir = ensure_results_dir("results")
    np.random.seed(42)

    # 1. Load and prepare data
    df = load_data()
    df = introduce_missing_for_demo(df, frac=0.01)   # demo only
    df = basic_cleaning(df)
    df = feature_engineering(df)

    # 2. Prepare features & targets
    num_features = ['carat', 'depth', 'table', 'x', 'y', 'z', 'volume']
    cat_features = ['cut_code', 'color_code', 'clarity_code']

    X_all, scaler = prepare_features(df, num_features=num_features, cat_features=cat_features)
    y_reg = df['price'].reset_index(drop=True)
    y_clf = df['is_premium'].reset_index(drop=True)

    # Save correlation matrix
    save_corr_matrix(X_all, os.path.join(results_dir, "correlation_matrix.png"))

    # ---------------------
    # Regression: OLS + polynomial features
    # ---------------------
    print("Running regression (OLS) with polynomial features...")
    # Add polynomial features degree=2 for numerical features only
    poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=False)
    X_num = X_all[num_features]
    X_num_poly = poly.fit_transform(X_num)
    # Combine poly numeric features with categorical codes
    X_reg = pd.DataFrame(X_num_poly, columns=[f"poly_{i}" for i in range(X_num_poly.shape[1])])
    X_reg = pd.concat([X_reg.reset_index(drop=True), X_all[cat_features].reset_index(drop=True)], axis=1)

    # Fit statsmodels OLS
    X_reg_sm = sm.add_constant(X_reg)
    model_sm = sm.OLS(y_reg, X_reg_sm)
    results_sm = model_sm.fit()
    save_statsmodels_summary(results_sm, os.path.join(results_dir, "regression_summary.txt"))
    print("Regression summary saved.")

    # Save regression feature importance (absolute coefficients excluding const)
    coefs = results_sm.params.drop('const')
    plot_and_save_feature_importance(coefs, os.path.join(results_dir, "regression_feature_importance.png"),
                                     title="Regression Coefficient Magnitudes")

    # Compute test RMSE using a train/test split for sanity
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
    model_sm2 = sm.OLS(y_train_reg, sm.add_constant(X_train_reg)).fit()
    y_pred_test = model_sm2.predict(sm.add_constant(X_test_reg))
    rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_test))
    with open(os.path.join(results_dir, "regression_rmse.txt"), 'w') as f:
        f.write(f"Test RMSE: {rmse:.4f}\n")
    print(f"Regression RMSE saved (Test RMSE = {rmse:.4f}).")

    # ---------------------
    # Classification: Premium prediction
    # ---------------------
    print("Running classification (Logistic Regression)...")
    X_clf = X_all.copy()
    y = y_clf.copy()

    X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
        X_clf, y, test_size=0.3, random_state=42, stratify=y
    )

    logit = LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', max_iter=2000, random_state=42)
    logit.fit(X_train_clf, y_train_clf)

    y_pred_clf = logit.predict(X_test_clf)
    acc = accuracy_score(y_test_clf, y_pred_clf)

    # Save accuracy
    with open(os.path.join(results_dir, "classification_accuracy.txt"), 'w') as f:
        f.write(f"Accuracy: {acc:.4f}\n")
    print(f"Classification accuracy saved (Accuracy = {acc:.4f}).")

    # Confusion matrix and plot
    cm = confusion_matrix(y_test_clf, y_pred_clf)
    save_confusion_matrix(cm, os.path.join(results_dir, "confusion_matrix.png"),
                         labels=['Not Premium', 'Premium'])

    # Save classification coefficients (importance)
    coefs_clf = pd.DataFrame({'Feature': X_clf.columns, 'Coefficient': logit.coef_[0]})
    coefs_clf.sort_values('Coefficient', key=lambda s: s.abs(), ascending=False).to_csv(
        os.path.join(results_dir, "classification_coefficients.csv"), index=False)

    # ---------------------
    # PCA + Logistic Regression
    # ---------------------
    print("Running PCA + Logistic Regression...")
    pca = PCA(n_components=0.95, random_state=42)
    X_pca = pca.fit_transform(X_clf)

    X_train_pca, X_test_pca, y_train_pca, y_test_pca = train_test_split(
        X_pca, y, test_size=0.3, random_state=42, stratify=y
    )

    logit_pca = LogisticRegression(max_iter=2000, random_state=42)
    logit_pca.fit(X_train_pca, y_train_pca)
    pca_acc = logit_pca.score(X_test_pca, y_test_pca)

    with open(os.path.join(results_dir, "pca_classification_accuracy.txt"), 'w') as f:
        f.write(f"PCA + Logistic Regression Accuracy: {pca_acc:.4f}\n")
    print(f"PCA + Logistic Regression accuracy saved (Accuracy = {pca_acc:.4f}).")

    # Diagnostics: class imbalance and condition number
    with open(os.path.join(results_dir, "diagnostics.txt"), 'w') as f:
        f.write("Class distribution (is_premium):\n")
        f.write(y.value_counts(normalize=True).to_string() + "\n\n")
        # Condition number for X_clf with constant
        cond = np.linalg.cond(sm.add_constant(X_clf))
        f.write(f"Condition number: {cond:.4f}\n")
    print("Diagnostics saved.")

    print("All results saved to the 'results/' directory.")

if __name__ == "__main__":
    run()
