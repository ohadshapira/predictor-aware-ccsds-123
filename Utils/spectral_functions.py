import numpy as np
import pandas as pd



def get_hyperion_wavelengths():
    # Initialize an array of None for 242 bands
    wavelengths = [None] * 242

    # VNIR calibrated bands (8–57) - approximate radar_radius 426.82 nm to 925.41 nm
    vnir_wavelengths = np.linspace(426.82, 925.41, 50)
    wavelengths[7:57] = vnir_wavelengths.tolist()

    # SWIR calibrated bands (77–224) - approximate radar_radius 912.45 nm to 2395.50 nm
    swir_wavelengths = np.linspace(912.45, 2395.50, 148)
    wavelengths[76:224] = swir_wavelengths.tolist()

    return wavelengths


def get_casi_wavelengths(num_channels=72, min_wavelength=380, max_wavelength=1050):
    """
    Generate a list of wavelengths for CASI, distributed evenly from the minimum to maximum wavelength.

    Parameters:
    - num_channels (int): Number of spectral channels (default is 72 for CASI).
    - min_wavelength (float): Starting wavelength in nm (default is 380 nm).
    - max_wavelength (float): Ending wavelength in nm (default is 1050 nm).

    Returns:
    - list: A list of wavelength centers for each channel.
    """
    # Generate wavelengths from min to max across the specified number of channels
    wavelengths = np.linspace(min_wavelength, max_wavelength, num_channels)
    return wavelengths.tolist()

def find_band_order(reflectance_array):
    data_cube=reflectance_array.copy()
    rows, cols, bands = data_cube.shape
    data_reshaped = data_cube.reshape(-1, bands)

    band_variances = np.var(data_reshaped, axis=0)
    # Determine the variance threshold for the top 50%
    variance_threshold = np.percentile(band_variances, 50)

    # Get indices of bands with variance above or equal to the threshold
    top_variance_indices = np.where(band_variances >= variance_threshold)[0]

    # Indices of bands with variance below the threshold
    low_variance_indices = np.where(band_variances < variance_threshold)[0]

    # Compute the full correlation matrix if not already computed
    mean_centered_data = data_reshaped - np.mean(data_reshaped, axis=0)
    correlation_matrix = np.corrcoef(mean_centered_data, rowvar=False)

    # Extract the submatrix for high-variance bands
    top_corr_matrix = correlation_matrix[np.ix_(top_variance_indices, top_variance_indices)]

    # Get the band ordering for high-variance bands
    band_order_top = spectral_band_reordering(top_corr_matrix)

    # Map the local indices back to original band indices
    band_order_high_variance = [top_variance_indices[i] for i in band_order_top]

    # Final band order: high-variance bands (reordered) + low-variance bands (original order)
    final_band_order = band_order_high_variance + list(low_variance_indices)

    return band_order_high_variance,final_band_order

# Step 3: Determine the Optimal Band Ordering
def spectral_band_reordering(correlation_matrix):
    bands = correlation_matrix.shape[0]
    visited = [False] * bands
    band_order = []

    # Start with the band that has the highest average correlation
    avg_correlations = np.mean(correlation_matrix, axis=1)
    current_band = np.argmax(avg_correlations)
    band_order.append(current_band)
    visited[current_band] = True

    for _ in range(bands - 1):
        # Find the unvisited band with the highest correlation to the current band
        correlations = correlation_matrix[current_band]
        correlations[visited] = -np.inf  # Ignore already visited bands
        next_band = np.argmax(correlations)
        band_order.append(next_band)
        visited[next_band] = True
        current_band = next_band

    return band_order

def select_highest_correlation_bands(reflectance_array,n = 5):
    data_cube=reflectance_array.copy()
    rows, cols, bands = data_cube.shape
    hyperspectral_data = data_cube.reshape(-1, bands)

    # Convert to DataFrame for easier manipulation
    data = pd.DataFrame(hyperspectral_data, columns=[f'Band_{i}' for i in range(bands)])

    # Calculate the correlation matrix
    correlation_matrix = data.corr()


    # Greedy algorithm to select n bands with the highest correlation to previous bands
    selected_bands = {}

    # Iterate through each band and select the n bands before with the highest correlation
    for current_band in range(n, bands):
        previous_bands = list(range(current_band))
        best_bands = []
        best_correlation = -np.inf

        # Find the n bands with the highest correlation with the current band
        correlations = [(index, correlation_matrix.iloc[current_band, index]) for index in previous_bands]
        sorted_correlations = sorted(correlations, key=lambda x: x[1], reverse=True)
        best_bands = [index for index, _ in sorted_correlations[:n]]

        selected_bands[current_band] = best_bands

    return selected_bands
