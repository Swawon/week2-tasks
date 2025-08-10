import numpy as np
import pandas as pd
from scipy.fft import fft, fftfreq, ifft

def generate_synthetic_data(n_rows=1_000_000, n_sensors=5):
    """Generate large multivariate time series data."""
    np.random.seed(42)
    timestamps = pd.date_range("2023-01-01", periods=n_rows, freq="s")
    data = np.random.randn(n_rows, n_sensors).cumsum(axis=0) + 50
    df = pd.DataFrame(data, columns=[f"Sensor_{i}" for i in range(n_sensors)])
    df.insert(0, "Timestamp", timestamps)
    return df

def pandas_rolling(df, window):
    """Compute rolling mean and variance with pandas."""
    return df.rolling(window=window).agg(['mean', 'var'])

def numpy_rolling(a, window):
    """Compute rolling mean and variance using NumPy stride tricks."""
    shape = (a.shape[0] - window + 1, window)
    strides = (a.strides[0], a.strides[0])
    rolled = np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)
    return rolled.mean(axis=1), rolled.var(axis=1)

def pandas_ewma(df, span=20):
    """Exponentially weighted moving average (pandas)."""
    return df.ewm(span=span).mean()

def pandas_ew_cov(df, span=20):
    """Exponentially weighted covariance."""
    return df.ewm(span=span).cov()

def spectral_analysis(series, sampling_rate=1):
    """FFT-based spectral analysis."""
    N = len(series)
    freq = fftfreq(N, d=1/sampling_rate)
    fft_vals = fft(series)
    return freq, np.abs(fft_vals)

def band_pass_filter(series, low_freq, high_freq, sampling_rate=1):
    """Apply band-pass filter using FFT."""
    N = len(series)
    freq = fftfreq(N, d=1/sampling_rate)
    fft_vals = fft(series)
    mask = (freq > low_freq) & (freq < high_freq)
    fft_filtered = np.where(mask, fft_vals, 0)
    return np.real(ifft(fft_filtered))
