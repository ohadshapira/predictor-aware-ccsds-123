import numpy as np
import matplotlib.pyplot as plt
from config import *
import spectral.io.envi as envi
import rasterio
import os
import pickle

import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import scipy.io as sio


def hsi_to_rgb(bands_centers, reflectance_array, coarse_factor_band=None):
    # if coarse_factor_band is not None:
    #     bands_centers = [bands_centers[i] for i in np.arange(0, len(bands_centers), coarse_factor_band)]
    red_band = np.argmin(np.abs(np.array(bands_centers) - 630))
    green_band = np.argmin(np.abs(np.array(bands_centers) - 532))
    blue_band = np.argmin(np.abs(np.array(bands_centers) - 465))

    try:
        rgb_image = reflectance_array[:, :, (red_band, green_band, blue_band)]
    except Exception as e:
        rgb_image = reflectance_array[:, :, (0, 1, 2)]
    rgb_image[rgb_image < 0] = 0
    rgb_image_norm = (rgb_image - np.min(rgb_image)) / (np.max(rgb_image) - np.min(rgb_image))
    # rgb_image_norm = np.swapaxes(rgb_image_norm, 0, 1)

    return rgb_image_norm

def norm_matrix(reflectance_array):
    reflectance_array[reflectance_array < 0] = 0
    reflectance_array_norm = (reflectance_array - np.min(reflectance_array)) / (np.max(reflectance_array) - np.min(reflectance_array))
    return reflectance_array_norm

def downsample_spatial_array(reflectance_array, coarse_factor, coarse_factor_band=1):
    y_dim, x_dim, z_dim = reflectance_array.shape
    if coarse_factor > 1:  # coarse image in the y,x dim
        print('Coarsen hsi by {coarsen}'.format(coarsen=coarse_factor))
        reflectance_array_coarsed_y = reflectance_array[np.arange(0, y_dim, coarse_factor), :, :]
        reflectance_array_coarsed_x = reflectance_array_coarsed_y[:, np.arange(0, x_dim, coarse_factor), :]
        reflectance_array = reflectance_array_coarsed_x
    if coarse_factor_band > 1:
        reflectance_array_coarsed_z = reflectance_array[:, :, np.arange(0, int(np.ceil(z_dim / coarse_factor_band)))]
        reflectance_array = reflectance_array_coarsed_z
        # reflectance_array_coarsed_x = reflectance_array_coarsed_x[:, :, np.arange(0, z_dim, coarse_factor_band)]

    return reflectance_array


def cut_margins(reflectance_array):
    border_flag = True
    while border_flag:
        reflectance_array = reflectance_array[10:-10, 10:-10, :]
        border_mask = reflectance_array < -49
        border_flag = border_mask.any()
    return reflectance_array


# Pre-process the image to extract a representative band or perform dimensionality reduction
def preprocess_hyperspectral_image(hyperspectral_image, band_selection='mean'):
    if band_selection == 'mean':
        # Using the mean across all spectral bands
        return np.mean(hyperspectral_image, axis=2)
    elif isinstance(band_selection, int):
        # Selecting a specific band by index
        return hyperspectral_image[:, :, band_selection]
    else:
        # Default to mean
        return np.mean(hyperspectral_image, axis=2)


def load_hsi_file(spectral_filename, downsample=True):
    spectral_file_dump = str(datapath / '{filename}_{coarse_factor}_{coarse_factor_band}.pkl'.format(
        filename=spectral_filename.split('.')[0], coarse_factor=coarse_factor, coarse_factor_band=coarse_factor_band))
    bands_centers_file_dump = str(datapath / '{filename}_bs_{coarse_factor}_{coarse_factor_band}.pkl'.format(
        filename=spectral_filename.split('.')[0], coarse_factor=coarse_factor, coarse_factor_band=coarse_factor_band))
    if os.path.isfile(spectral_file_dump) and False:
        with open(spectral_file_dump, 'rb') as f:
            reflectance_array = pickle.load(f)
        with open(bands_centers_file_dump, 'rb') as f:
            bands_centers = pickle.load(f)
    else:
        if ".mat" in spectral_filename:
            spectral_file = str(datapath / '{filename}'.format(filename=spectral_filename))
            mat_data = sio.loadmat(spectral_file)
            reflectance_array=mat_data[key_for_image]

            start_wavelength = 400  # nm
            end_wavelength = 2500  # nm
            num_bands = 224

            # Compute the center of each band
            bands_centers = np.linspace(start_wavelength, end_wavelength, num_bands)

        elif ".tif" in spectral_filename:
            spectral_file = str(datapath / '{filename}'.format(filename=spectral_filename))
            with rasterio.open(spectral_file) as dataset:
                # Read the entire image into a NumPy array
                reflectance_array = dataset.read()  # Shape: (bands, height, width)
            reflectance_array = np.swapaxes(reflectance_array, 0, 1)
            reflectance_array = np.swapaxes(reflectance_array, 1, 2)

            start_wavelength = 400  # nm
            end_wavelength = 2500  # nm
            num_bands = 220

            # Compute the center of each band
            bands_centers = np.linspace(start_wavelength, end_wavelength, num_bands)
        elif ".raw" in spectral_filename:
            spectral_file = str(datapath / '{filename}'.format(filename=spectral_filename))

            file_size = Path(spectral_file).stat().st_size

            bands = int(spectral_filename.split('x')[0][-3:])
            height = int(spectral_filename.split('x')[1])
            weight = int(spectral_filename.split('x')[2][:3])

            default_dtype = np.uint16
            if 'u16be' in spectral_filename:
                default_dtype = '>u2'
            if 's16be' in spectral_filename:
                default_dtype = '>i2'

            reflectance_array = np.fromfile(spectral_file, dtype=default_dtype)
            reflectance_array = reflectance_array.reshape((bands, height, weight))
            reflectance_array = np.swapaxes(reflectance_array, 0, 2)
            bands_centers = provided_center_bands
        else:
            header_file = str(datapath / '{filename}.hdr'.format(filename=spectral_filename))
            spectral_file = str(datapath / '{filename}'.format(filename=spectral_filename))

            print('Loading {label} hsi file'.format(label=data_label))
            logger.info('Loading {label} hsi file'.format(label=data_label))
            try:
                envi_file = envi.open(header_file, spectral_file)
                reflectance_array = envi_file.load()
            except Exception as e:
                print('Loading {label} hsi file with error: {error_message}'.format(label=data_label, error_message=e))
                logger.error(
                    'Loading {label} hsi file with error: {error_message}'.format(label=data_label, error_message=e))

            reflectance_array = reflectance_array[roi_y[0]:roi_y[1], roi_x[0]:roi_x[1], :]
            y_dim, x_dim, z_dim = reflectance_array.shape

            bands_centers = envi_file.bands.centers
            if bands_centers is None:
                bands_centers = provided_center_bands

        if downsample:
            reflectance_array = downsample_spatial_array(reflectance_array, coarse_factor,
                                                         coarse_factor_band=coarse_factor_band)
            bands_centers = np.array(
                [bands_centers[i] for i in np.arange(0, int(np.ceil(len(bands_centers) / coarse_factor_band)))])

        # reflectance_array[reflectance_array<0]=0
        # with open(spectral_file_dump, 'wb') as f:
        #     pickle.dump(reflectance_array, f)
        #
        # with open(bands_centers_file_dump, 'wb') as f:
        #     pickle.dump(bands_centers, f)

    hsi_file_size_KB = Path(spectral_file).stat().st_size / 1024

    plt.figure(figsize=(5, 5))
    # plt.subplot(2, 1, 1)
    plt.imshow(align_horizontal(
        hsi_to_rgb(bands_centers, reflectance_array)))  # Original image using first 3 bands
    plt.title('Original Image')
    if plot_specific_band is not None:
        bands_centers=plot_specific_band
        plt.imshow(align_horizontal(reflectance_array[:, :, plot_specific_band - 1]), cmap='gray')
        plt.title('Original Image, band {plot_specific_band}'.format(plot_specific_band=plot_specific_band))
    plt.tight_layout()
    plt.savefig('{outputs_path}/Original - {data_label}.png'.format(outputs_path=outputs_path,
                                                                    data_label=data_label))
    plt.close('all')
    # plt.axis('off')

    return reflectance_array, bands_centers, hsi_file_size_KB


def align_horizontal(image):
    original_shape = image.shape
    if original_shape[0] > original_shape[1]:
        return np.swapaxes(image, 0, 1)
    return image


def plot_delta(hyperspectral_image, delta, bands_centers,note=''):
    plt.figure(figsize=(8, 10))

    plt.subplot(2, 1, 1)
    plt.imshow(align_horizontal(
        hsi_to_rgb(bands_centers, hyperspectral_image)))  # Original image using first 3 bands
    plt.title('Original Image')

    if plot_specific_band is not None:
        try:
            plt.imshow(align_horizontal(hyperspectral_image[:, :, plot_specific_band - 1]), cmap='gray')
            plt.title('Original Image, band {plot_specific_band}'.format(plot_specific_band=plot_specific_band))
        except Exception as e:
            print(e)
    # plt.axis('off')

    plt.subplot(2, 1, 2)
    delta_b_sum = np.sum(delta, 2)
    outliers_p=5
    upper_percentile = np.percentile(delta_b_sum, 100-outliers_p)
    delta_b_sum_clipped = np.clip(delta_b_sum, 0, upper_percentile)

    # image=delta_b_sum
    if predictor_max_value is None:
        image = delta_b_sum_clipped / delta_b_sum_clipped.max()
    else:
        image = delta_b_sum / predictor_max_value

    plt.imshow(align_horizontal(1-image), cmap='gray')
    plt.title('Predictor output - max: {max_value}'.format(max_value=int(delta_b_sum_clipped.max())))
    # plt.title('Predictor output')
    # plt.colorbar(orientation='horizontal')
    # plt.colorbar()

    # plt.show()
    plt.tight_layout()
    plt.savefig('{outputs_path}/Delta {note}- {data_label}.png'.format(outputs_path=outputs_path,
                                                                 data_label=data_label,note=note))
    plt.close()

# Compute mean and max along the 3rd dimension (z-axis)
def plot_mean_max_histogram(pred, file_note=''):
    mean_values = np.mean(pred, axis=2)
    max_values = np.max(pred, axis=2)

    # Flatten the mean and max values to 1D for histograms
    flattened_means = mean_values.flatten()
    flattened_max = max_values.flatten()

    percentiles = [70, 80, 90]
    percentiles_mean = np.percentile(flattened_means, percentiles)
    percentiles_max = np.percentile(flattened_max, percentiles)

    # Compute the actual mean and median
    mean_mean = np.mean(flattened_means)
    median_mean = np.median(flattened_means)

    mean_max = np.mean(flattened_max)
    median_max = np.median(flattened_max)

    # Create subplots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Histogram for mean values
    axes[0].hist(flattened_means, bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Mean Values')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Histogram of Mean Values')

    axes[0].set_yscale('log')  # Log scale on y-axis
    axes[0].grid()  # True, which="both", linestyle="--", linewidth=0.5)

    # Add vertical lines for mean and median
    axes[0].axvline(mean_mean, color='red', linestyle='dashed', linewidth=2, label=f'Mean: {mean_mean:.2f}')
    axes[0].axvline(median_mean, color='blue', linestyle='dotted', linewidth=2, label=f'Median: {median_mean:.2f}')
    axes[0].axvline(percentiles_mean[0], color='purple', linestyle='dashdot', linewidth=2,
                    label=f'70th: {percentiles_mean[0]:.2f}')
    axes[0].axvline(percentiles_mean[1], color='green', linestyle='dashdot', linewidth=2,
                    label=f'80th: {percentiles_mean[1]:.2f}')
    axes[0].axvline(percentiles_mean[2], color='orange', linestyle='dashdot', linewidth=2,
                    label=f'90th: {percentiles_mean[2]:.2f}')
    axes[0].legend()

    # Histogram for max values
    axes[1].hist(flattened_max, bins=50, edgecolor='black', alpha=0.7, color='orange')
    axes[1].set_xlabel('Max Values')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Histogram of Max Values')
    axes[1].set_yscale('log')  # Log scale on y-axis
    axes[1].grid()  # True, which="both", linestyle="--", linewidth=0.5)

    # Add vertical lines for mean and median
    axes[1].axvline(mean_max, color='red', linestyle='dashed', linewidth=2, label=f'Mean: {mean_max:.2f}')
    axes[1].axvline(median_max, color='blue', linestyle='dotted', linewidth=2, label=f'Median: {median_max:.2f}')
    axes[1].axvline(percentiles_max[0], color='purple', linestyle='dashdot', linewidth=2,
                    label=f'70th: {percentiles_max[0]:.2f}')
    axes[1].axvline(percentiles_max[1], color='green', linestyle='dashdot', linewidth=2,
                    label=f'80th: {percentiles_max[1]:.2f}')
    axes[1].axvline(percentiles_max[2], color='orange', linestyle='dashdot', linewidth=2,
                    label=f'90th: {percentiles_max[2]:.2f}')

    axes[1].legend()

    # Adjust layout
    plt.tight_layout()
    plt.savefig('{outputs_path}/hist_{file_note}'.format(outputs_path=outputs_path, file_note=file_note))
    plt.close()

def cluster_and_swap_hyperspectral(block, num_clusters=5, max_iterations=100):
    """
    Clusters and swaps hyperspectral image pixels in the inner region using Euclidean distance.
    Tracks the original indices of pixels for reversal.

    Parameters:
        block (np.ndarray): 3D array of shape (H, W, C) representing a hyperspectral image block.
        num_clusters (int): Number of clusters for pixel vectors.
        max_iterations (int): Maximum number of iterations for pixel swaps.

    Returns:
        np.ndarray: The rearranged hyperspectral image block.
        np.ndarray: A 2D array of the same height and width as the block,
                    mapping the new positions to the original indices.
    """
    block_copy=block.copy()
    height, width, channels = block.shape

    # Step 1: Initialize index tracking matrix
    index_map = np.arange(height * width).reshape(height, width)

    # Step 2: Flatten block for clustering
    flat_block = block_copy.reshape(-1, channels)
    # kmeans = KMeans(n_clusters=num_clusters, random_state=42).fit(flat_block)
    # labels = kmeans.labels_.reshape(height, width)

    # Step 3: Define Euclidean distance function
    def euclidean_distance(vec1, vec2):
        return np.linalg.norm(vec1 - vec2)

    # Step 4: Define clustering metric
    def clustering_metric(block):
        metric = 0
        for i in range(1, block.shape[0] - 1):  # Exclude outer rows
            for j in range(1, block.shape[1] - 1):  # Exclude outer columns
                for dx, dy in [(-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1)]:  # Neighbors
                    ni, nj = i + dx, j + dy
                    if 0 <= ni < block.shape[0] and 0 <= nj < block.shape[1]:
                        metric += euclidean_distance(block[i, j], block[ni, nj]) ** 2
        return metric

    # Step 5: Greedy pixel swapping
    for _ in range(max_iterations):
        improved = False
        for i in range(1, height - 1):  # Exclude outer rows
            for j in range(1, width - 1):  # Exclude outer columns
                best_swap = None
                best_metric = clustering_metric(block_copy)

                for di, dj in [(-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1)]:  # Check neighbors
                    ni, nj = i + di, j + dj
                    if 1 <= ni < height - 1 and 1 <= nj < width - 1:  # Inner neighbors only
                        # Swap pixels using a temporary variable
                        temp_pixel = block_copy[i, j].copy()
                        temp_index = index_map[i, j]

                        block_copy[i, j] = block_copy[ni, nj]
                        index_map[i, j] = index_map[ni, nj]

                        block_copy[ni, nj] = temp_pixel
                        index_map[ni, nj] = temp_index

                        # Evaluate metric
                        new_metric = clustering_metric(block_copy)
                        if new_metric < best_metric:
                            best_swap = (ni, nj)
                            best_metric = new_metric

                        # Revert swap if not the best
                        block_copy[ni, nj] = block_copy[i, j]
                        index_map[ni, nj] = index_map[i, j]

                        block_copy[i, j] = temp_pixel
                        index_map[i, j] = temp_index

                # Perform the best swap found
                if best_swap:
                    ni, nj = best_swap
                    temp_pixel = block_copy[i, j].copy()
                    temp_index = index_map[i, j]

                    block_copy[i, j] = block_copy[ni, nj]
                    index_map[i, j] = index_map[ni, nj]

                    block_copy[ni, nj] = temp_pixel
                    index_map[ni, nj] = temp_index
                    improved = True

        # Stop early if no improvement
        if not improved:
            break

    return block_copy, index_map

from sklearn.manifold import TSNE

def tsne_to_matrix_with_mapping(block, reduction_method='t-SNE', num_components=2):
    """
    Arranges hyperspectral pixels in a matrix based on t-SNE-like embedding and returns mapping indices.

    Parameters:
        block (np.ndarray): Hyperspectral block of shape (H, W, C).
        reduction_method (str): Dimensionality reduction method ('t-SNE').
        num_components (int): Number of components for dimensionality reduction (must be 2 for matrix).

    Returns:
        rearranged_block (np.ndarray): Rearranged hyperspectral block.
        mapping_indices (np.ndarray): 2D array of the same shape as the block (H, W),
                                      where each value is the original pixel index.
    """
    height, width, channels = block.shape
    flat_block = block.reshape(-1, channels)  # Flatten the hyperspectral block
    num_pixels = flat_block.shape[0]

    # Step 1: Identify Inner Pixels and Boundary Pixels
    inner_indices = [
        (i, j) for i in range(1, height - 1) for j in range(1, width - 1)
    ]  # Inner pixels
    outer_indices = [
        (i, j) for i in range(height) for j in range(width)
        if i == 0 or j == 0 or i == height - 1 or j == width - 1
    ]  # Boundary pixels

    # Extract inner pixels for t-SNE processing
    inner_flat_block = np.array([block[i, j] for i, j in inner_indices])

    # Step 2: Dimensionality Reduction on Inner Pixels
    if reduction_method == 't-SNE':
        reducer = TSNE(n_components=num_components, random_state=42)
        reduced_features = reducer.fit_transform(inner_flat_block)
    else:
        raise ValueError("Only 't-SNE' is currently supported for dimensionality reduction.")

    # Step 3: Normalize t-SNE Coordinates to Fit Inner Matrix Dimensions
    reduced_features -= reduced_features.min(axis=0)  # Shift to positive radar_radius
    reduced_features /= reduced_features.max(axis=0)  # Normalize to [0, 1]
    inner_height, inner_width = height - 2, width - 2
    scaled_coords = (reduced_features * [inner_height - 1, inner_width - 1]).astype(int)

    # Step 4: Map Inner Pixels to Matrix without Overlaps
    occupied_positions = set()
    rearranged_block = block.copy()  # Start with the original block (preserve outer pixels)
    mapping_indices = -1 * np.ones((height, width), dtype=int)  # Initialize mapping indices

    for idx, coord in enumerate(scaled_coords):
        target_position = tuple(coord)
        while target_position in occupied_positions:
            # Resolve overlaps by finding the nearest available position
            target_position = tuple(
                (target_position[0] + np.random.choice([-1, 1]),
                 target_position[1] + np.random.choice([-1, 1]))
            )
            target_position = (np.clip(target_position[0], 0, inner_height - 1),
                               np.clip(target_position[1], 0, inner_width - 1))

        occupied_positions.add(target_position)
        x, y = target_position[0] + 1, target_position[1] + 1  # Shift for inner matrix
        rearranged_block[x, y] = inner_flat_block[idx]
        mapping_indices[x, y] = inner_indices[idx][0] * width + inner_indices[idx][1]  # Store original index

    # Keep outer pixels unchanged in mapping indices
    for i, j in outer_indices:
        mapping_indices[i, j] = i * width + j

    return rearranged_block, mapping_indices


def zero_border(matrix):
    """
    Sets all the values on the border of a 2D matrix to zero.

    Args:
        matrix (list of list of int/float): The input 2D matrix.

    Returns:
        list of list of int/float: The modified matrix with the border zeroed.
    """
    rows = len(matrix)
    if rows == 0:
        return matrix

    cols = len(matrix[0])
    if cols == 0:
        return matrix

    # Zero the top and bottom borders
    matrix[0] = [0] * cols
    matrix[rows - 1] = [0] * cols

    # Zero the left and right borders
    for i in range(1, rows - 1):
        matrix[i][0] = 0
        matrix[i][cols - 1] = 0

    return matrix

def zero_border_and_index(matrix):
    """
    Sets all the values on the border of a 2D matrix to zero
    and zeroes out elements where the value equals their index by order.

    Args:
        matrix (list of list of int/float): The input 2D matrix.

    Returns:
        list of list of int/float: The modified matrix with the border zeroed
                                   and specific elements zeroed by value.
    """
    rows = len(matrix)
    if rows == 0:
        return matrix

    cols = len(matrix[0])
    if cols == 0:
        return matrix

    total_elements = rows * cols

    # Helper function to calculate index by order
    def index_by_order(row, col):
        return row * cols + col

    # Zero the top and bottom borders
    matrix[0] = [0] * cols
    matrix[rows - 1] = [0] * cols

    # Zero the left and right borders and specific conditions
    for i in range(1, rows - 1):
        for j in range(cols):
            # Zero left and right borders
            if j == 0 or j == cols - 1:
                matrix[i][j] = 0
            # Check and zero elements where value equals index by order
            index = index_by_order(i, j)
            if matrix[i][j] == index:
                matrix[i][j] = 0

    # Handle interior of the top and bottom borders for index check
    for j in range(cols):
        if matrix[0][j] == j:
            matrix[0][j] = 0
        if matrix[rows - 1][j] == index_by_order(rows - 1, j):
            matrix[rows - 1][j] = 0

    return matrix

def fill_zeros_with_left_value(matrix):
    # Iterate through each row in the matrix
    for row in matrix:
        # Iterate through each element starting from the second column
        for col in range(1, len(row)):
            if row[col] == 0:  # Check if the current element is zero
                row[col] = row[col - 1]  # Set it to the previous non-zero element
    return matrix

def reorder_pixels(data, mapping_data):
    def reorder_block(sorted_block, mapping_indexes):
        width,height,  num_bands = sorted_block.shape
        route = np.argsort(mapping_indexes.flatten())
        spectral_vectors = sorted_block.reshape((height * width, num_bands))
        reordered_vectors = spectral_vectors[route]
        return reordered_vectors.reshape((width,height,  -1))
        # unsorted_block = reorder_spectral_vectors(sorted_block.reshape((height * width, num_bands)),
        #                                           np.argsort(mapping_indexes.flatten()), height, width)
        # return unsorted_block

    data=np.swapaxes(data, 1, 0)
    mapping_data=np.swapaxes(mapping_data, 1, 0)

    row_indices, col_indices = np.where(mapping_data == 1)
    for c,r in zip(col_indices,row_indices):
        data[r:r + block_size, c:c + block_size, :] = reorder_block(data[r:r + block_size, c:c + block_size, :],
                                                                        mapping_data[r:r + block_size, c:c + block_size])


    data=np.swapaxes(data, 1, 0)
    return data


def calculate_psnr(original, reconstructed, max_pixel_value=65535):
    """
    Compute PSNR (Peak Signal-to-Noise Ratio) between two images.

    Parameters:
        original (ndarray): Ground truth image (H x W) or (H x W x Bands)
        reconstructed (ndarray): Reconstructed image of same shape
        max_pixel_value (int): Max possible pixel value (e.g., 65535 for 16-bit)

    Returns:
        float: PSNR value in decibels (dB)
    """
    mse = np.mean((original - reconstructed) ** 2)
    if mse == 0:
        return float('inf')  # Perfect match
    psnr = 10 * np.log10((max_pixel_value ** 2) / mse)
    return psnr

def psnr_multiband(original, reconstructed, max_pixel_value=65535):
    psnrs = []
    for b in range(original.shape[2]):
        psnrs.append(calculate_psnr(original[:, :, b], reconstructed[:, :, b], max_pixel_value))
    return np.mean(psnrs), psnrs

# Example usage
if __name__ == "__main__":
    # Generate a random hyperspectral block (H, W, C)
    H, W, C = 10, 10, 30  # 10x10 block with 30 spectral bands
    hyperspectral_block = np.random.random((H, W, C))  # Random values in [0, 1]

    # Visualize one spectral band for demonstration
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(hyperspectral_block[:, :, 0], cmap='viridis')
    plt.title("Original Block (Band 1)")

    # Cluster and swap hyperspectral pixels
    clustered_block, index_map = cluster_and_swap_hyperspectral(hyperspectral_block, num_clusters=5, max_iterations=1)

    plt.subplot(1, 2, 2)
    plt.imshow(clustered_block[:, :, 0], cmap='viridis')
    plt.title("Clustered Block (Band 1)")
    plt.show()

    print("Index Map:\n", index_map)
