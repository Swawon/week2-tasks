import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from timeseries_utils import generate_synthetic_data, pandas_rolling, numpy_rolling

def benchmark_method(df, window):
    """Benchmark pandas vs NumPy rolling and return times."""
    column = df.columns[1]
    arr = df[column].values

    start = time.time()
    pandas_rolling(df[[column]], window)
    pandas_time = time.time() - start

    start = time.time()
    numpy_rolling(arr, window)
    numpy_time = time.time() - start

    return pandas_time, numpy_time

def plot_benchmark_results(results):
    labels = list(results.keys())
    pandas_times = [v['pandas'] for v in results.values()]
    numpy_times = [v['numpy'] for v in results.values()]
    x = np.arange(len(labels))
    width = 0.35
    plt.bar(x - width/2, pandas_times, width, label='pandas')
    plt.bar(x + width/2, numpy_times, width, label='NumPy')
    plt.ylabel('Execution Time (s)')
    plt.title('Rolling Statistics Performance')
    plt.xticks(x, labels)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    df = generate_synthetic_data(n_rows=1_000_000, n_sensors=3)
    windows = [50, 100, 200]
    results = {}
    for w in windows:
        pandas_time, numpy_time = benchmark_method(df, w)
        results[f'window_{w}'] = {'pandas': pandas_time, 'numpy': numpy_time}
    # Save to CSV
    pd.DataFrame(results).T.to_csv("results.csv")
    # Plot
    plot_benchmark_results(results)
    # Auto-select fastest
    for k, v in results.items():
        fastest = "NumPy" if v['numpy'] < v['pandas'] else "pandas"
        print(f"For {k}: {fastest} is faster.")
