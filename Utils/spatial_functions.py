import numpy as np
from skimage import io, filters, feature
from sklearn.preprocessing import minmax_scale
from scipy.ndimage import gaussian_filter


def create_3d_neighbor_coordinate_matrix(height, width):
    # Initialize a 3D matrix to hold the neighbor coordinates for each direction
    neighbor_coordinates = np.empty((height, width, 4), dtype=object)

    # Create coordinate grid
    x, y = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")

    # Define shifts for each direction
    directions = {
        "north": (x - 1, y),  # Shift x by -1 for north
        "west": (x, y - 1),  # Shift y by -1 for west
        "northwest": (x - 1, y - 1),  # Shift x by -1 and y by -1 for northwest
        "northeast": (x - 1, y + 1)  # Shift x by -1 and y by +1 for northeast
    }

    # Fill each layer with the coordinates for each direction
    for idx, (direction, (neighbor_x, neighbor_y)) in enumerate(directions.items()):
        # Set boundaries for out-of-bound neighbors
        if direction in ["north", "northwest", "northeast"]:
            neighbor_x[0, :] = -1  # No north neighbor in the first row
        if direction in ["west", "northwest"]:
            neighbor_y[:, 0] = -1  # No west or northwest neighbor in the first column
        if direction == "northeast":
            neighbor_y[:, -1] = -1  # No northeast neighbor in the last column

        # Assign coordinates to the 3D matrix, replacing out-of-bound with None
        for i in range(height):
            for j in range(width):
                if neighbor_x[i, j] >= 0 and neighbor_y[i, j] >= 0 and neighbor_y[i, j] < width:
                    neighbor_coordinates[i, j, idx] = (neighbor_x[i, j], neighbor_y[i, j])
                else:
                    neighbor_coordinates[i, j, idx] = None

    return neighbor_coordinates


def get_last_four_cells(block_size, block_size_cols=0, y_offset=0, x_offset=0, up_is_regular=False,block_fresh_start=False):
    if block_size_cols == 0:
        block_size_cols = block_size
    rows, cols = block_size, block_size_cols
    result = np.empty((rows, cols, 4), dtype=object)

    # Iterate over every cell in the block
    for row in range(rows):
        for col in range(cols):
            # Get the last 4 cells in the row, backwards from the given column
            last_four_cells = []
            current_row, current_col = row, col
            for i in range(1, 5):
                if current_col - i >= 0:
                    last_four_cells.append((current_row + y_offset, current_col + x_offset - i))
                else:
                    # Move to the previous row if we reach the beginning of the current row
                    if current_row > 0:
                        current_row -= 1
                        current_col = cols - 1
                        last_four_cells.append((current_row + y_offset, current_col + x_offset - (i - (col + 1))))
                    else:
                        if current_row + y_offset > 0 and not up_is_regular and not block_fresh_start:
                            current_row -= 1
                            current_col = cols - 1
                            last_four_cells.append((current_row + y_offset, current_col + x_offset - (i - (col + 1))))
                        else:
                            break
            # # Fill the ndarray with the last four cells, padded with None if less than 4 elements
            if up_is_regular and current_row + y_offset > 0 and len(last_four_cells) < 4:
                current_col = -1
                current_row = -1
                while len(last_four_cells) < 4:
                    current_col = current_col + 1
                    last_four_cells.append((current_row + y_offset, current_col + x_offset))

            # else:
            if len(last_four_cells) < 4:
                if len(last_four_cells) == 3:
                    last_four_cells.append(last_four_cells[0])
                elif len(last_four_cells) == 2:
                    last_four_cells.append(last_four_cells[0])
                    last_four_cells.append(last_four_cells[1])
                else:
                    last_four_cells = [None] * 4
            result[row, col] = last_four_cells
    # if reverse_last_row:
    #     # result[-1, :, :] = result[-1, ::-1, :]
    return result


def get_last_four_cells_snake(block_size, block_size_cols=0, y_offset=0, x_offset=0):
    if block_size_cols == 0:
        block_size_cols = block_size
    rows, cols = block_size, block_size_cols
    result = np.empty((rows, cols, 4), dtype=object)

    # Define the sequence in which cells are visited in a snake pattern
    snake_sequence = []
    for row in np.arange(-1, rows):
        if row % 2 == 0:
            # Even row, left to right
            for col in range(cols):
                snake_sequence.append((row, col))
        else:
            # Odd row, right to left
            for col in range(cols - 1, -1, -1):
                snake_sequence.append((row, col))

    # Iterate over every cell and find the last four visited cells
    for idx, (row, col) in enumerate(snake_sequence):
        last_four_cells = []

        # Collect up to 4 previous cells in the snake sequence in reverse order
        for i in range(1, 5):
            if idx - i >= 0:
                prev_row, prev_col = snake_sequence[idx - i]
                last_four_cells.append((prev_row + y_offset, prev_col + x_offset))
            else:
                last_four_cells.append((None, None))  # If there are no more previous cells

        result[row, col] = last_four_cells  # No need to reverse, since we collect in the desired order

    return result


def reverse_odd_rows(hsi_image):
    """
    Reverses the odd rows of each band in a Hyperspectral Image (HSI).

    Parameters:
    - hsi_image: numpy.ndarray of shape (height, width, bands)

    Returns:
    - numpy.ndarray with odd rows reversed for each spectral band
    """
    # Iterate over each band (3rd dimension of the HSI image)
    for band in range(hsi_image.shape[2]):
        # Iterate over each row in the current band
        for row in range(hsi_image.shape[0]):
            # Reverse the row if it is an odd index
            if row % 2 == 1:
                hsi_image[row, :, band] = hsi_image[row, ::-1, band]

    return hsi_image


def cosine_similarity(vector1, vector2):
    """
    Calculate the cosine similarity between two vectors.

    Parameters:
    vector1 (list or numpy array): The first vector.
    vector2 (list or numpy array): The second vector.

    Returns:
    float: The cosine similarity between vector1 and vector2.
    """
    # Convert to numpy arrays if they aren't already
    vector1 = np.array(vector1)
    vector2 = np.array(vector2)

    # Calculate dot product and norms
    dot_product = np.dot(vector1, vector2)
    norm1 = np.linalg.norm(vector1)
    norm2 = np.linalg.norm(vector2)

    # Handle zero-vector case
    if norm1 == 0 or norm2 == 0:
        return 0.0

    # Calculate cosine similarity
    similarity = dot_product / (norm1 * norm2)
    return similarity


# Detect edges in the spatial domain
def detect_edges(image, method='canny'):
    # Normalize the image to radar_radius [0, 1] for better edge detection
    image_normalized = minmax_scale(image.ravel(), feature_range=(0, 1)).reshape(image.shape)

    if method == 'canny':
        # Use the Canny edge detection method
        edges = feature.canny(image_normalized, sigma=2.0)
    elif method == 'sobel':
        # Use Sobel filter for edge detection
        edges = filters.sobel(image_normalized)
    else:
        raise ValueError("Unsupported edge detection method. Use 'canny' or 'sobel'.")

    return edges


if __name__ == "__main__":
    # Example usage
    block_size = (5, 5)  # Block size (rows, columns)
    result = get_last_four_cells(block_size)
    print(result)
