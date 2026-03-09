# imports
import matplotlib.image
import numpy as np

# local modules
from config import *
from Utils.image_functions import *

# builtin modules
import logging
import pickle

# detection modules
import pandas as pd

import matplotlib.pyplot as plt

import logging
import scipy.stats as stats

# matplotlib.use('TkAgg')

logfile_path = outputs_path.joinpath('log_myapp_{time_str}.log'.format(time_str=start_time))

# Create a logger instance
logger = logging.getLogger('my_logger')
logger.setLevel(logging.DEBUG)  # Set the minimum level of messages to log

# Create a file handler
file_handler = logging.FileHandler(logfile_path, mode='w')  # Specify the log file and mode ('w' to overwrite)

# Set the logging level for the file handler
file_handler.setLevel(logging.DEBUG)

# Create a formatter and set it for the file handler
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
file_handler.setFormatter(formatter)

# Add the file handler to the logger
logger.addHandler(file_handler)

logger.info('Started at {time_str}'.format(time_str=start_time))

number_of_iterations = 10000
number_of_transmissions = 1

found_count = 0
found_mismatch_count = 0

correct_count = 0
correct_mismatch_count = 0

number_of_bands = 3

results_df = pd.DataFrame()

random_location = True
load_dump = False
plot_solution = False
debug_mode = True

burst_error=False
burst_length=10
bernoulli_p = 0.5

print('Starting simulation for: {data_source}'.format(data_source=data_source))

if not load_dump:
    reflectance_array_base, bands_centers, hsi_file_size_KB = load_hsi_file(spectral_filename)

for i in range(number_of_iterations):
    d = {}
    d["data_source"] = data_source

    if load_dump:
        with open('reflectance_array_101_3', 'rb') as f:
            reflectance_array_base = pickle.load(f)
        with open('bands_centers_101_3', 'rb') as f:
            bands_centers = pickle.load(f)
        hsi_file_size_KB = 1115492.4375
        number_of_transmissions = 1000
        d["range_y"] = 0
        d["range_x"] = 0
        d["range_z"] = 0
    if debug_mode:
        number_of_transmissions = 1
        number_of_bands = 2
    reflectance_array = reflectance_array_base.copy()
    print('>>>> Slice matrix')
    y_dim, x_dim, z_dim = reflectance_array.shape

    if random_location:
        y_size=y_dim-y_dim%100+1
        x_size=x_dim-x_dim%100+1
        if debug_mode:
            x_size=101
            y_size=101
        range_y = np.random.randint(y_dim - y_size)
        range_x = np.random.randint(x_dim - x_size)
        range_z = np.random.randint(z_dim - 50)

        d["y_size"] = y_size
        d["x_size"] = x_size

        d["range_y"] = range_y
        d["range_x"] = range_x
        d["range_z"] = range_z

        reflectance_array = reflectance_array[range_y:range_y + y_size, range_x:range_x + x_size,
                            range_z:range_z + number_of_bands]

    reflectance_array_original = reflectance_array.copy()

    y_dim, x_dim, z_dim = reflectance_array.shape
    logger.debug('reflectance_array dim: {shape}'.format(shape=reflectance_array.shape))

    d["mean"] = np.mean(reflectance_array)
    d["var"] = np.var(reflectance_array)
    d["median"] = np.median(reflectance_array)

    y_dim, x_dim, z_dim = reflectance_array.shape

    logger.info("Starting decompression step")
    import Ccsds_123_b.test.compression as comp
    import Ccsds_123_b.test.decompression_diag as decomp
    from Utils.edac_functions import *

    results_summary = {}
    results_summary['data_source'] = data_source
    results_summary['comments'] = comments
    results_summary['hsi_file_size_KB'] = hsi_file_size_KB

    reflectance_array = np.swapaxes(reflectance_array, 1, 0)
    reflectance_array_original = np.swapaxes(reflectance_array_original, 1, 0)

    test_matrix = reflectance_array.astype(int)

    if not disable_error_correction_flag:
        error_correction_indices = []
        error_correction_matrix = np.zeros((y_dim, z_dim))

        for y in range(y_dim):
            for x in range(x_dim):
                y_offset = y % np.ceil(x_dim / error_correction_x_stride)
                if ((error_correction_x_stride * y_offset + x + 1)) % x_dim == 0 and not (x == 0 and y == 0):
                    error_correction_indices.append((x, y))
                    try:
                        error_correction_matrix[y, :] = reflectance_array[x, y, :]
                    except Exception as e:
                        print(e)

        error_correction_matrix_extended = np.expand_dims(error_correction_matrix,
                                                          2)  # -int(np.max(error_correction_matrix)/2)
        error_correction_matrix_pred = comp.predictor(error_correction_matrix_extended)
        error_correction_matrix_pred_reorder = np.swapaxes(error_correction_matrix_pred, 0, 2)

        error_correction_matrix_encoded, _ = comp.encoder(error_correction_matrix_pred_reorder)
        error_correction_matrix_binary_array = np.array(error_correction_matrix_encoded, dtype=np.uint8)
        error_correction_matrix_binary_array = np.packbits(error_correction_matrix_binary_array)
        compressed_error_correction_matrix_file_size_KB = len(error_correction_matrix_binary_array) / 1024

    x_dim, y_dim, z_dim = test_matrix.shape
    print('Shape: {shape}'.format(shape=test_matrix.shape))

    ################################
    # Satellite
    ################################
    pred = comp.predictor(test_matrix)

    # prepare crc for later
    if error_correction_crc_flag:
        error_correction_crc_pred = np.array(np.sum(pred, axis=0) % error_correction_crc_modulo, dtype=int)

        error_correction_crc_pred_extended = np.expand_dims(error_correction_crc_pred,
                                                            2)  # -int(np.max(error_correction_crc_pred)/2)

        error_correction_crc_pred_extended = comp.predictor(error_correction_crc_pred_extended)
        error_correction_crc_pred_extended = np.swapaxes(error_correction_crc_pred_extended, 0, 2)

        error_correction_crc_encoded, _ = comp.encoder(error_correction_crc_pred_extended)
        error_correction_binary_array = np.array(error_correction_crc_encoded, dtype=np.uint8)
        error_correction_bytes_array = np.packbits(error_correction_binary_array)
        compressed_error_correction_crc_file_size_KB = len(error_correction_bytes_array) / 1024

    pred_dump_path = project_path.joinpath(
        'Dump/pred_{data_label}_{comments}_{time_str}.pkl'.format(data_label=data_label, comments=comments,
                                                                  time_str=start_time))
    logger.info(
        "Dumping pred to Dump/pred_{comments}_{time_str}.pkl".format(comments=comments, time_str=start_time))
    with open(
            'Dump/pred_{data_label}_{comments}_{time_str}.pkl'.format(data_label=data_label, comments=comments,
                                                                      time_str=start_time), 'wb') as f:
        pickle.dump(pred, f)

    pred_reorder = np.swapaxes(pred, 0, 2)

    encoded, parity_array_encode = comp.encoder(pred_reorder, return_parity_array=return_parity_array)

    ## Save and debug:
    binary_array = np.array(encoded, dtype=np.uint8)
    bytes_array = np.packbits(binary_array)
    compressed_file_size_KB = len(bytes_array) / 1024

    dec_file_size_KB = Path(pred_dump_path).stat().st_size / 1024

    results_summary['dec_file_size_KB'] = dec_file_size_KB
    results_summary['compressed_file_size_KB'] = compressed_file_size_KB
    compression_ratio = dec_file_size_KB / compressed_file_size_KB
    compression_ratio_new = dec_file_size_KB / (
            compressed_file_size_KB + compressed_error_correction_crc_file_size_KB + compressed_error_correction_matrix_file_size_KB)
    results_summary['compression_ratio'] = compression_ratio

    d["compressed_file_size_KB"] = compressed_file_size_KB
    d["dec_file_size_KB"] = dec_file_size_KB
    d["compressed_file_size_KB"] = compressed_file_size_KB
    d["compressed_error_correction_crc_file_size_KB"] = compressed_error_correction_crc_file_size_KB
    d["compressed_error_correction_matrix_file_size_KB"] = compressed_error_correction_matrix_file_size_KB

    d["compression_ratio_original"] = compression_ratio
    d["compression_ratio_new"] = compression_ratio_new
    d["compression_ratio_change"] = (compression_ratio - compression_ratio_new) / compression_ratio

    ################################
    # Backup - no error
    ################################
    if simulate_error_in_encoded:
        encoded_original = encoded.copy()
        decode_original, _ = decomp.decode(encoded, x_dim, y_dim, z_dim)
        decode_original_output = np.swapaxes(decode_original, 0, 2)
        unpred_original_reg, error_reg, success_prev_reg = decomp.unpredict_reg(decode_original_output, x_dim,
                                                                                y_dim,
                                                                                z_dim,
                                                                                error_correction_indices=error_correction_indices,
                                                                                error_correction_matrix=error_correction_matrix)
    for tr in range(number_of_transmissions):
        try:
            correct_error_detected = False
            encoded = encoded_original.copy()
            ################################
            # Transmission
            ################################
            # generate an error in encoded and save original
            decode_succeeded = False  # flag
            if simulate_error_in_encoded:
                bitflip_location = np.random.randint(0, int(len(encoded)))
                # bitflip_location = 66321  # 49356  # complete error in decode: 121774 #26750  # perfect example of retrace: 10387 #prop error diag: 25666# more than 1 affected: 28009  # 42638 # double possible solutions: 49386
                print("bitflip_location: {bitflip_location}".format(bitflip_location=bitflip_location))
                encoded[bitflip_location] = 1 - encoded[bitflip_location]

                if burst_error:
                    burst_error_vector = stats.bernoulli.rvs(bernoulli_p, size=burst_length - 1)
                    print(f'Burst error with: {burst_error_vector}')
                    encoded[bitflip_location+1:bitflip_location+burst_length] = np.abs(burst_error_vector - encoded[bitflip_location+1:bitflip_location+burst_length])

                # encoded[bitflip_location+1:]
                d["bitflip_location"] = bitflip_location

            ################################
            # On ground
            ################################
            print('On ground: DECODE')
            decode, parity_array_decode = decomp.decode(encoded, x_dim, y_dim, z_dim,
                                                        return_parity_array=return_parity_array)
            decode_output = np.swapaxes(decode, 0, 2)

            mismatch_indices = np.argwhere(decode_output != decode_original_output)
            if len(mismatch_indices) > 1:
                print('len(mismatch_indices) > 1')

            mismatch_indices = sorted(
                mismatch_indices,
                key=lambda x: (x[2], x[1], x[0])
            )
            error_pixel = mismatch_indices[0]
            print("{mismatch_indices_count} mismatch_indices: {mismatch_indices}".format(
                mismatch_indices_count=len(mismatch_indices), mismatch_indices=error_pixel))
            print("Correct value: {decode_original_output_value}, Received value: {decode_output_value}".format(
                decode_original_output_value=decode_original_output[tuple(error_pixel)],
                decode_output_value=decode_output[tuple(error_pixel)]))

            d["broken_locations"] = len(mismatch_indices)
            d["correct_value"] = decode_original_output[tuple(error_pixel)]
            d["received_value"] = decode_output[tuple(error_pixel)]

            print('On ground: UNPREDICT')
            if error_correction_crc_flag:
                crc_check, crc_correction, crc_check_2nd = get_crc_check(decode_output, error_correction_crc_pred,
                                                                         return_2nd_place=True)
                print("crc_check: {crc_check}".format(crc_check=crc_check))
            else:
                crc_check, crc_correction = None, None

            if return_parity_array:
                parity_check = np.argwhere(parity_array_encode != parity_array_decode)[0]
            unpred_reg, error_reg, success_prev_reg = decomp.unpredict_reg(decode_output, x_dim, y_dim, z_dim,
                                                                           error_correction_indices=error_correction_indices,
                                                                           error_correction_matrix=error_correction_matrix,
                                                                           crc_check=crc_check)

            reg_original_equality = unpred_reg == test_matrix

            unpred_diag, error_diag, success_prev_diag = decomp.unpredict_diag(decode_output, x_dim, y_dim, z_dim,
                                                                               error_correction_indices=error_correction_indices,
                                                                               error_correction_matrix=error_correction_matrix,
                                                                               crc_check=crc_check)

            # plot comparison
            if plot_solution:
                fig, axes = plt.subplots(2, 2, figsize=(12, 12))

                original_image = test_matrix[:, :, error_pixel[2]].T

                reconstructed_image = unpred_reg[:, :, error_pixel[2]].T
                reconstructed_image[reconstructed_image > np.max(original_image)] = np.max(original_image)
                reconstructed_image[reconstructed_image < np.min(original_image)] = np.min(original_image)

                # Plot the reconstructed image
                axes[0, 0].imshow(reconstructed_image, cmap='gray')
                axes[0, 0].set_title(
                    'Reconstructed image, Error in {error_location}'.format(error_location=error_pixel))
                # axes[0].axis('off')  # Turn off the axis if desired

                # Plot the reconstructed image with markings
                axes[0, 1].imshow(reconstructed_image, cmap='gray')
                axes[0, 1].set_title('Reconstructed image with markings')
                # axes[1].axis('off')  # Turn off the axis if desired

                axes[1, 0].imshow(original_image, cmap='gray')
                axes[1, 0].set_title('Original image - no errors, band {band}'.format(band=range_z + error_pixel[2]))
                # axes[1, 0].axis('off')

                error_propogation = np.abs(unpred_reg - test_matrix)
                axes[1, 1].imshow(error_propogation[:, :, error_pixel[2]].T, cmap='gray')
                axes[1, 1].set_title('Error propagation to next pixels')
                axes[1, 1].scatter(error_pixel[0], error_pixel[1], c='red', s=30, marker='x',
                                   label='Error', zorder=5)

                error_correction_indices_array = np.array(error_correction_indices)

                axes[0, 1].scatter(error_correction_indices_array[:, 0], error_correction_indices_array[:, 1],
                                   c='orange', s=20, marker='o', label='Reference pixels')
                # axes[1].scatter(error_pixel[0], error_pixel[1],c='red', s=30, marker='x', label='Error')

            if error_reg is None and crc_check is not None:
                print('Error with minimal effect on location {crc_check}'.format(crc_check=crc_check))
                d["detection_type"] = "singular_error"
                error_type = 'Singular error - Does not affect any other pixels'
                correct_error_detected = True

                compare_ua = np.empty_like(unpred_reg) * False
                compare_ua[:, crc_check[0], crc_check[1]] = True
                if plot_solution:
                    axes[0, 1].axhline(y=crc_check[0], color='cyan', linestyle='--', linewidth=1,
                                       label='Row Mod error detection, line: {line}'.format(line=crc_check[0]))
            else:
                error_row = min(error_reg[1], crc_check[0])

                if plot_solution:
                    axes[0, 1].plot([0, success_prev_reg[0]], [success_prev_reg[1], success_prev_reg[1]],
                                    color='green', linewidth=2,
                                    label='Horizontal validated, line: {line}'.format(line=success_prev_reg[1]))
                    axes[0, 1].plot([0, error_reg[0]], [error_reg[1], error_reg[1]],
                                    color='blue', linewidth=2,
                                    label='Horizontal Error, line: {line}'.format(line=error_reg[1]))
                    axes[0, 1].axhline(y=crc_check[0], color='cyan', linestyle='--', linewidth=1,
                                       label='Row Mod error, line: {line}'.format(line=crc_check[0]))

                # in case of decoding propogation error to ref in same line:
                if error_reg[1] <= crc_check[0] and success_prev_diag[1] < crc_check[0]:
                    print("*decode_error_same_row*")
                    d["detection_type"] = "decode_error_same_row"
                    error_type = 'Decoding error - Detected in same row'

                    # print(unpred_reg[:error_correction_indices[error_row][0], error_row, crc_check[1]].T)
                    if crc_check[1] > 0:
                        diff_vector = np.abs(np.diff(
                            2 * unpred_reg[:error_correction_indices[error_row][0], error_row,
                                crc_check[1]].T - unpred_reg[:error_correction_indices[error_row][0], error_row,
                                                  crc_check[1] - 1].T - unpred_reg[
                                                                        :error_correction_indices[error_row][0],
                                                                        error_row - 1,
                                                                        crc_check[1]].T))
                    else:
                        diff_vector = np.abs(np.diff(
                            1 * unpred_reg[:error_correction_indices[error_row][0], error_row,
                                crc_check[1]].T - unpred_reg[:error_correction_indices[error_row][0], error_row - 1,
                                                  crc_check[1]].T))
                    top_count = 70
                    top_indices = np.argsort(diff_vector)[-top_count:][::-1]
                    if error_pixel[0] in range(error_correction_indices[error_row][0]):
                        correct_error_detected = True
                    compare_ua = np.empty_like(unpred_reg) * False
                    compare_ua[top_indices, error_row, crc_check[1]] = True
                    d["count_residuals_correction_locations"] = len(
                        unpred_reg[:error_correction_indices[error_row][0], error_row, crc_check[1]])
                # in case of decoding propogation error to next line:
                elif (error_reg[1] - 1 == crc_check[0] and error_correction_indices[crc_check[0]][0] > \
                      error_correction_indices[error_reg[1]][0] and crc_check[0] != crc_check_2nd[0]) or \
                        success_prev_diag[
                            1] < error_row or crc_check[0] + 1 == crc_check_2nd[0]:
                    print("*decode_error_next_row*")
                    d["detection_type"] = "decode_error_next_row"
                    error_type = 'Decoding error - Detected in next row'

                    if error_reg[1] == crc_check[0]:
                        # print(unpred_reg[:error_correction_indices[error_row][0], error_row, crc_check[1]].T)
                        if crc_check[1] > 0:
                            diff_vector = np.abs(np.diff(
                                2 * unpred_reg[:error_correction_indices[error_row][0], error_row,
                                    crc_check[1]].T - unpred_reg[:error_correction_indices[error_row][0], error_row,
                                                      crc_check[1] - 1].T - unpred_reg[:error_correction_indices[
                                    crc_check[0]][0], error_row - 1, crc_check[1]].T))
                        else:
                            diff_vector = np.abs(
                                np.diff(1 * unpred_reg[:error_correction_indices[error_row][0], error_row,
                                            crc_check[1]].T - unpred_reg[:error_correction_indices[error_row][0],
                                                              error_row - 1, crc_check[1]].T))
                        if error_pixel[0] in range(error_correction_indices[error_row][0]):
                            correct_error_detected = True
                        column_offset = 0
                    else:
                        # print(unpred_reg[error_correction_indices[error_row][0]:, error_row, crc_check[1]].T)
                        if crc_check[1] > 0:
                            diff_vector = np.abs(np.diff(
                                2 * unpred_reg[error_correction_indices[error_row][0]:, error_row,
                                    crc_check[1]].T - unpred_reg[
                                                      error_correction_indices[
                                                          error_row][
                                                          0]:, error_row,
                                                      crc_check[1] - 1].T - unpred_reg[
                                                                            error_correction_indices[
                                                                                crc_check[
                                                                                    0]][
                                                                                0]:, error_row - 1, crc_check[1]].T))
                        else:
                            diff_vector = np.abs(
                                np.diff(1 * unpred_reg[error_correction_indices[error_row][0]:, error_row,
                                            crc_check[1]].T - unpred_reg[error_correction_indices[error_row][0]:,
                                                              error_row - 1, crc_check[1]].T))
                        column_offset = error_correction_indices[error_row][0]
                        if error_pixel[0] in range(error_correction_indices[error_row][0], x_dim + 1):
                            correct_error_detected = True
                    top_count = 70
                    top_indices = np.argsort(diff_vector)[-top_count:][::-1]
                    compare_ua = np.empty_like(unpred_reg) * False
                    compare_ua[column_offset + top_indices, error_row, crc_check[1]] = True
                    d["count_residuals_correction_locations"] = len(
                        unpred_reg[error_correction_indices[error_row][0]:, error_row,
                        crc_check[1]])

                else:
                    print("*Horizontal_diagonal*")
                    d["detection_type"] = "Horizontal_diagonal"
                    error_type = 'Prediction error - Horizontal_Diagonal analysis'

                    d["count_residuals_correction_locations"] = error_correction_x_stride
                    compare_ua = detect_error(unpred_reg, unpred_diag, error_reg, error_diag, success_prev_diag,
                                              crc_check=crc_check)

                    if plot_solution:
                        validated_diag_length = min([x_dim - success_prev_diag[0], success_prev_diag[1]])
                        error_diag_length = min([x_dim - error_diag[0], error_diag[1]])
                        axes[0, 1].plot([success_prev_diag[0] + validated_diag_length, success_prev_diag[0]],
                                        [success_prev_diag[1] - validated_diag_length, success_prev_diag[1]],
                                        color='green', linewidth=2,
                                        label='Diagonal validated, ({y},{x})'.format(y=success_prev_diag[1],
                                                                                     x=success_prev_diag[0]))
                        axes[0, 1].plot([error_diag[0] + error_diag_length, error_diag[0]],
                                        [error_diag[1] - error_diag_length, error_diag[1]],
                                        color='blue', linewidth=2,
                                        label='Diagonal Error, ({y},{x})'.format(y=success_prev_diag[1],
                                                                                 x=success_prev_diag[0]))

            if np.any(compare_ua):
                print('Error detected')

                mismatch_indexes = [
                    (i, j, k)
                    for i, matrix_2d in enumerate(compare_ua)
                    for j, row in enumerate(matrix_2d)
                    for k, value in enumerate(row)
                    if value
                ]

                if plot_solution:
                    mismatch_indexes_array = np.array(mismatch_indexes)
                    axes[0, 1].scatter(mismatch_indexes_array[:, 0], mismatch_indexes_array[:, 1],
                                       c='purple', s=5, marker='o',
                                       label='Potential solutions: {count}'.format(count=len(mismatch_indexes)),
                                       zorder=2)

                    axes[0, 1].scatter(error_pixel[0], error_pixel[1], c='red', s=30, marker='x', label='Error',
                                       zorder=5)

                    axes[1, 1].text(error_propogation.shape[0] / 2, error_propogation.shape[1] / 5,
                                    "Decoding: {mismatch_indices_count} pixels affected\nError located in pixel: {mismatch_indices}\nCorrect value: {decode_original_output_value}, Received value: {decode_output_value}".format(
                                        decode_original_output_value=decode_original_output[tuple(error_pixel)],
                                        decode_output_value=decode_output[tuple(error_pixel)],
                                        mismatch_indices_count=len(mismatch_indices), mismatch_indices=error_pixel),
                                    fontsize=12, color='black', ha='center', va='center',
                                    bbox=dict(facecolor='lightblue', alpha=0.5))

                    axes[0, 1].legend(fontsize=8)
                    # plt.tight_layout()
                    # plt.savefig('{outputs_path}/error_{error_location}'.format(outputs_path=outputs_path,
                    #                                                            error_location=error_pixel))
                    # plt.close()

                d["mean"] = np.mean(reflectance_array[:, :, mismatch_indexes[0][2]])
                d["var"] = np.var(reflectance_array[:, :, mismatch_indexes[0][2]])
                d["var"] = np.median(reflectance_array[:, :, mismatch_indexes[0][2]])

                print('Number of potential correction locations: {number_of_mismatch_indexes}'.format(
                    number_of_mismatch_indexes=len(mismatch_indexes)))
                # if len(mismatch_indexes) > 25:
                #     print('Many solutions')
                #     continue
                print('Potential correction locations: {mismatch_indexes}'.format(mismatch_indexes=mismatch_indexes))
                d["potential_residuals_correction_locations"] = len(mismatch_indexes)

                skip_bitflip_scan = True
                potential_bitflip_solutions = {}
                if not skip_bitflip_scan:
                    decode, element_splits_list = decomp.decode(encoded, x_dim, y_dim, z_dim,
                                                                return_elements_split=True)
                    decode_output = np.swapaxes(decode, 0, 2)

                    d["potential_bit_correction_locations"] = 0
                    for mismatch_index in mismatch_indexes:
                        (x, y, z) = mismatch_index
                        serial_location_start = z * x_dim * y_dim + y * x_dim + x
                        serial_location_end = z * x_dim * y_dim + y * x_dim + x + 1

                        bitflip_locations = range(element_splits_list[serial_location_start],
                                                  element_splits_list[serial_location_end])
                        print(
                            'Potential bitflips locations for location {mismatch_index} for value {value}: {bitflip_locations_len}'.format(
                                mismatch_index=mismatch_index, value=decode_output[x, y, z],
                                bitflip_locations_len=len(bitflip_locations)))
                        d["potential_bit_correction_locations"] = d.get("potential_bit_correction_locations", 0) + len(
                            bitflip_locations)
                        if debug_mode:
                            continue
                        for i in bitflip_locations:
                            encoded_modified = encoded.copy()
                            encoded_modified[i] = int(1 - encoded_modified[i])
                            try:
                                decode_modified, _ = decomp.decode(encoded_modified, x_dim, y_dim, z_dim, verbose=False)
                                decode_modified_output = np.swapaxes(decode_modified, 0, 2)

                                crc_modified_check, crc_modified_correction = get_crc_check(decode_modified_output,
                                                                                            error_correction_crc_pred)
                            except Exception as e:
                                print(e)
                                raise e
                                continue
                            if np.all(crc_modified_check == crc_check):
                                continue
                            else:
                                potential_bitflip_solutions[i] = 1  # decode_modified_output.copy()

                    print('CRC validated bitflips locations: {bitflip_locations_len}'.format(
                        bitflip_locations_len=len(potential_bitflip_solutions.keys())))
                    d["crc_validated_correction_locations"] = len(potential_bitflip_solutions.keys())

                if tuple(error_pixel) in mismatch_indexes: # bitflip_location in potential_bitflip_solutions.keys() or
                    correct_error_detected = True
                    print(">>>> Success")
                    d["found"] = correct_error_detected
                    d["corrected"] = "True"
                    correct_count = correct_count + 1

                else:
                    print(">>>> Fail")
                    d["found"] = correct_error_detected
                    d["corrected"] = "False"
                    correct_mismatch_count = correct_mismatch_count + 1
                if plot_solution:
                    plt.suptitle(
                        'Error type: {error_type}\nError detection success: {error_detection_status}\nError correction success: {error_correction_status}'.format(
                            error_type=error_type, error_detection_status=correct_error_detected,
                            error_correction_status=d["found"]))
                    plt.tight_layout()
                    plt.savefig('{outputs_path}/error_{error_location}_{error_type}'.format(outputs_path=outputs_path,
                                                                                            error_location=error_pixel,
                                                                                            error_type=error_type))
                    plt.close()

                if correct_error_detected:
                    found_count = found_count + 1
                else:
                    found_mismatch_count = found_mismatch_count + 1
                d["statistics_found"] = found_count / (found_mismatch_count + found_count)
                print("Detect stats over {sample} samples: {stats}".format(sample=found_mismatch_count + found_count,
                                                                           stats=d["statistics_found"]))
                d["statistics_corrected"] = correct_count / (correct_mismatch_count + correct_count)
                print(
                    "Correct stats over {sample} samples: {stats}".format(sample=correct_mismatch_count + correct_count,
                                                                          stats=d["statistics_corrected"]))

        except Exception as e:
            print("****************************")
            print(e)
            # if debug_mode:
            #     raise e
            print("****************************")
            continue

        results_df = pd.concat([results_df, pd.DataFrame([d])],
                               ignore_index=True)

        try:
            results_df.to_csv(
                "{outputs_path}/decoder_feedback_simulation-{data_source}.csv".format(
                    outputs_path=outputs_path,
                    data_source=data_source),
                index=False)
        except Exception as e:
            print(e)

    print('done')
