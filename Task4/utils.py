# utils.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
import statsmodels.api as sm

# create results dir
def ensure_results_dir(path="results"):
    os.makedirs(path, exist_ok=True)
    return path

def load_data():
    """Load diamonds dataset via seaborn (pandas DataFrame)."""
    import seaborn as sns
    df = sns.load_dataset("diamonds")
    return df

def introduce_missing_for_demo(df, frac=0.01, cols=None, random_state=42):
    """Introduce some missing values (for demonstration only)."""
    if cols is None:
        cols = ['carat', 'depth', 'table', 'price']
    np.random.seed(random_state)
    rows = df.shape[0]
    for col in cols:
        idx = np.random.choice(df.index, size=int(rows * frac), replace=False)
        df.loc[idx, col] = np.nan
    return df

def basic_cleaning(df):
    """Basic cleaning: remove zero-dim rows, impute simple stats, cap outliers."""
    # Remove zero or nonsensical dimensions
    df = df[(df['x'] > 0) & (df['y'] > 0) & (df['z'] > 0)].copy()

    # Impute numeric columns
    df['carat'].fillna(df['carat'].median(), inplace=True)
    df['depth'].fillna(df['depth'].mean(), inplace=True)
    df['table'].fillna(df['table'].mean(), inplace=True)
    df['price'].fillna(df['price'].median(), inplace=True)

    # Cap price outliers using IQR
    Q1 = df['price'].quantile(0.25)
    Q3 = df['price'].quantile(0.75)
    IQR = Q3 - Q1
    upper_bound = Q3 + 1.5 * IQR
    df['price'] = np.where(df['price'] > upper_bound, upper_bound, df['price'])

    return df

def feature_engineering(df):
    """Create new features and ordered categorical codes."""
    cut_order = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']
    color_order = ['J', 'I', 'H', 'G', 'F', 'E', 'D']
    clarity_order = ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF']

    df['cut'] = pd.Categorical(df['cut'], categories=cut_order, ordered=True)
    df['color'] = pd.Categorical(df['color'], categories=color_order, ordered=True)
    df['clarity'] = pd.Categorical(df['clarity'], categories=clarity_order, ordered=True)

    df['volume'] = df['x'] * df['y'] * df['z']
    df['is_premium'] = df['cut'].isin(['Premium', 'Ideal']).astype(int)

    # numerical codes for ordered categories
    df['cut_code'] = df['cut'].cat.codes
    df['color_code'] = df['color'].cat.codes
    df['clarity_code'] = df['clarity'].cat.codes

    return df

def prepare_features(df, num_features=None, cat_features=None, scaler=None):
    """Return scaled numerical features and categorical codes combined."""
    if num_features is None:
        num_features = ['carat', 'depth', 'table', 'x', 'y', 'z', 'volume']
    if cat_features is None:
        cat_features = ['cut_code', 'color_code', 'clarity_code']

    df_num = df[num_features].copy()
    if scaler is None:
        scaler = StandardScaler()
        df_num[:] = scaler.fit_transform(df_num)
    else:
        df_num[:] = scaler.transform(df_num)

    X = pd.concat([df_num.reset_index(drop=True), df[cat_features].reset_index(drop=True)], axis=1)
    return X, scaler

def save_statsmodels_summary(results, path):
    """Write statsmodels summary text to file."""
    with open(path, 'w') as f:
        f.write(results.summary().as_text())

def plot_and_save_feature_importance(coefs, path, title="Feature Importance"):
    """Save horizontal bar chart of coefficient magnitudes."""
    plt.figure(figsize=(8, 6))
    coefs_abs = coefs.abs().sort_values()
    coefs_abs.plot(kind='barh')
    plt.title(title)
    plt.xlabel("Coefficient magnitude")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def save_confusion_matrix(cm, path, labels=None, title="Confusion Matrix"):
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def save_corr_matrix(X, path, title="Feature Correlation Matrix"):
    plt.figure(figsize=(10, 8))
    corr = X.corr().abs()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
