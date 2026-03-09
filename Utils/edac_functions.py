import numpy as np
import Ccsds_123_b.test.decompression_diag as decomp
from config import error_correction_crc_modulo, error_correction_x_stride


def detect_error(unpred_reg, unpred_diag, error_reg, error_diag, success_prev_diag, crc_check=None):
    single_error_assumption = True
    compare_m = (unpred_reg == unpred_diag) * (unpred_reg != 0) * (unpred_diag != 0)
    if error_reg is None and crc_check is None:
        return compare_m * False
    if crc_check is not None and error_reg is not None:
        compare_m[:, :, min([error_reg[2], crc_check[1]]) + 1:] = False
        compare_m[:, :, :min([error_reg[2], crc_check[1]])] = False
        # compare_m[:, error_reg[1]+1:, :] = False # new for error in decode
    elif crc_check is not None and error_reg is None:
        compare_m[:, :, min([crc_check[1]]) + 1:] = False
        compare_m[:, :, :min([crc_check[1]])] = False
    else:
        compare_m[:, :, error_reg[2] + 1:] = False
        compare_m[:, :, :error_reg[2]] = False

    compare_ua = compare_m.copy()

    if crc_check is not None and error_reg is not None:
        error_row = min([error_reg[1], crc_check[0]])
        compare_ua[:, error_row + 1:, :] = False
        compare_ua[:, :error_row, :] = False
    elif crc_check is not None and error_reg is None:
        error_row = min([crc_check[0]])
        compare_ua[:, error_row + 1:, :] = False
        compare_ua[:, :error_row, :] = False
    else:
        error_row = error_reg[1]
        compare_ua[:, error_row + 1:, :] = False

    # diag
    mark_ua = True
    for (x, y) in decomp.get_up_right_diagonals(compare_ua):
        if mark_ua:
            compare_ua[x, y, :] = False
        if (x, y) == (success_prev_diag[0], success_prev_diag[1]):
            mark_ua = False

    if single_error_assumption:
        column_end_diag_detect=error_diag[0] + error_diag[1] - error_row+1
        compare_ua[column_end_diag_detect:, error_row, :] = False
        compare_ua[column_end_diag_detect-error_correction_x_stride:column_end_diag_detect, error_row, min([error_reg[2], crc_check[1]])] = True # Ohad 2.2

    if np.any(compare_ua) == False:
        compare_ua[:, error_row, :] = True
    return compare_ua


def get_crc_check(decode_output, error_correction_crc_pred,return_2nd_place=False):
    error_correction_crc_decoded = np.array(np.sum(decode_output, axis=0) % error_correction_crc_modulo, dtype=int)
    try:
        # crc_check = np.argwhere(error_correction_crc_pred != error_correction_crc_decoded)[0]
        crc_check = np.argwhere(error_correction_crc_pred != error_correction_crc_decoded)
        sorted_crc_check = crc_check[crc_check[:, 0].argsort()]  # Sort by first column
        sorted_crc_check = sorted_crc_check[sorted_crc_check[:, 1].argsort(kind='mergesort')]
        crc_check = sorted_crc_check[0]
        crc_correction = error_correction_crc_pred[crc_check[0], crc_check[1]] - error_correction_crc_decoded[
            crc_check[0], crc_check[1]]
    except Exception as e:
        if return_2nd_place:
            return None, None,None
        return None, None
    if return_2nd_place:
        if len(sorted_crc_check)>1:
            return crc_check, crc_correction,sorted_crc_check[1]
        else:
            return crc_check, crc_correction, crc_check
    return crc_check, crc_correction


def reverse_correction(unpred_original_reg, unpred_reg, decode_output, z, y, reference_pixel_x_location,
                       reference_pixel_value,
                       target_pixel_x_location, error_correction_crc_pred, crc_check, crc_correction):
    # import Ccsds_123_b.test.compression as comp
    # import Ccsds_123_b.test.decompression as decomp
    potential_solutions = {}
    # unpred_reg_copy=unpred_reg.copy()
    Nx = unpred_reg.shape[0]
    x = reference_pixel_x_location

    # import Ccsds_123_b.test.compression as comp
    # t=y*target_pixel_x_location
    # P=reference_pixel_value-decode_output[reference_pixel_x_location,y,z]
    # dr_sample_value=range(P*2,P*2+2)
    # if t==0:
    #     dr_sample_value = 2 * s_mid
    #
    # hr_pred_sample_value=range(dr_sample_value*(2 ** (weight_resolution + 1)),dr_sample_value*(2 ** (weight_resolution + 1)))
    # section_three=hr_pred_sample_value
    # section_two=section_three-[ (2 ** (weight_resolution + 2) * s_mid) + 2 ** (weight_resolution + 1)]
    # section_one=(section_two+(2 ** (register_size - 1))) % (2 ** register_size))- (2 ** (register_size - 1))
    if y == 0 and x > 0:
        local_sum = 4 * (unpred_reg[x - 1, y, z])
        local_sum_w = 4 * reference_pixel_value - decode_output[x, y, z]

    elif y > 0:
        if x == 0:  # First column of a band
            local_sum = 2 * (unpred_reg[x, y - 1, z] + unpred_reg[x + 1, y - 1, z])

        elif x == (Nx - 1):  # Last column of a band
            local_sum = unpred_reg[x - 1, y - 1, z] + 2 * unpred_reg[x, y - 1, z]
            local_sum_w = 4 * reference_pixel_value - local_sum - decode_output[x, y, z]

        else:  # All other columns in the band
            local_sum = unpred_reg[x - 1, y - 1, z] + unpred_reg[x, y - 1, z] + unpred_reg[x + 1, y - 1, z]
            local_sum_w = 4 * reference_pixel_value - local_sum - decode_output[x, y, z]

    elif y == 0 and x == 0:
        local_sum = 0

    potential_local_sum_w = np.arange(local_sum_w, local_sum_w + 129)
    # local_n=unpred_reg[reference_pixel_x_location,y-1,z]
    # local_nw=unpred_reg[reference_pixel_x_location-1,y-1,z]
    # local_ne=unpred_reg[reference_pixel_x_location+1,y-1,z]
    # #??? local_w=unpred_reg[reference_pixel_x_location-1,y,z]

    potential_crc_modulo_correction = unpred_reg[reference_pixel_x_location - 1, y, z] + crc_correction
    potential_crc_modulo_solutions = np.arange(potential_crc_modulo_correction - 100,
                                               potential_crc_modulo_correction + 101, 10)
    solutions_intersection = np.intersect1d(potential_crc_modulo_solutions, potential_local_sum_w)
    potential_solutions[(x, y, z)] = int(solutions_intersection[0])


def get_pixel_fit_probability(unpred, x, y, z, window_size=3):
    from scipy.stats import norm

    """
    Calculate the probability that the middle pixel is a good fit based on its neighbors.

    Parameters:
    - unpred: 2D array of shape representing pixel values.
    - x, y, z: target pixel location

    Returns:
    - Probability (float) that the middle pixel fits its neighbors.
    """
    # Get the middle pixel
    middle_pixel = unpred[x, y, z]

    # Get the surrounding neighbors
    neighbors = unpred[x - window_size:x + window_size + 1, y - window_size:y + 1,
                z]  # unpred[x - window_size:x + window_size + 1, y - window_size:y + window_size + 1, z]

    # Calculate mean and standard deviation of neighbors
    mean = neighbors.mean()
    std_dev = neighbors.std()

    if std_dev == 0:
        # All neighbors are identical
        return 1.0 if middle_pixel == mean else 0.0

    # Compute the probability of the middle pixel under the neighbors' distribution
    probability = norm.pdf(middle_pixel, loc=mean, scale=std_dev)

    # Normalize the probability to [0, 1] for interpretability
    max_probability = norm.pdf(mean, loc=mean, scale=std_dev)
    normalized_probability = probability / max_probability

    return normalized_probability


def normalize(vector):
    """Normalize a vector to unit length."""
    norm = np.linalg.norm(vector)
    return vector / norm if norm != 0 else vector


def slope_similarity(v1, v2):
    """
    Calculate slope similarity for n-dimensional vectors.
    This is based on the cosine similarity of the unit vectors.
    """
    # Normalize the vectors to compare their directions
    v1_normalized = normalize(v1)
    v2_normalized = normalize(v2)

    # Compute cosine similarity
    similarity = np.dot(v1_normalized, v2_normalized)
    return similarity


def get_slope_fit_probability(unpred, x, y, z, window_size=2):
    # Get the middle pixel
    current_row_delta = unpred[x - window_size:x + window_size + 1, y, z]
    previous_row_delta = unpred[x - window_size:x + window_size + 1, y - 1, z]

    return slope_similarity(current_row_delta, previous_row_delta)


def find_max_sum_index_in_dataframe(df, col1, col2):
    max_sum = float('-inf')  # Initialize the maximum sum
    max_index = -1  # To store the index giving the maximum sum

    # Iterate over all rows to simulate replacement
    for i in range(len(df)):
        # Copy the first column to simulate replacement
        modified_col = df[col1].copy()
        # Replace the value at the current index with the value from the second column
        modified_col[i] = df[col2][i]
        # Calculate the sum of the modified column
        current_sum = modified_col.sum()

        # Update the maximum sum and index if a larger sum is found
        if current_sum > max_sum:
            max_sum = current_sum
            max_index = i

    return max_index, max_sum
