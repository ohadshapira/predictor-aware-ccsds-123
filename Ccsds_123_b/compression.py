# Purpose: losslessly (or near losslessly) compress an image using the CCSDS123 standard

# install pip
# then 'pip install scipy' get it

import numpy as np
import scipy.io  # loading .mat files
import matplotlib.pyplot as plt  # visualization
import matplotlib.animation as animation
import Ccsds_123_b.helperlib as helperlib
from Utils.gmail import send_mail

import time
import pickle

import logging

logger = logging.getLogger('my_logger')

# User-defined constants for predictor
dynamic_range = 32  # user-specified parameter between 2 and 32
s_min = -1 * (2 ** (dynamic_range - 1))
s_max = 2 ** (dynamic_range - 1)
s_mid = 0
weight_resolution = 4  # user-specified parameter between 4 and 19
resolution = 4  # Can be any integer value from  0 to 4
damping = 0  # Any integer value from 0 to 2^resolution - 1
offset = 0  # any integer value from 0 to 2^resolution -1
max_error = 0  # Max error is an array for each pixel in the image, but for now is used as a single variable
number_of_bands = 0  # ohad change 9  # user-defined parameter between 0 and 15 that indicates that number of previous bands used for prediction
register_size = 50  # user-defined parameter from max{32, 2^(D+weight_resolution+1)} to 64
v_min = -6  # vmin and vmax are user-defined parameters that control the rate at which the algorithm adapts to data statistics
v_max = 9  # -6 <= v_min < v_max <= 9
t_inc = (2 ** 4)  # parameter from 2^4 to 2^11
interband = 1  # interband and intraband offsets are used in updating of weight values (can be between -6 and 5)
intraband = 1
w_min = -(2 ** (weight_resolution + 1))  # w_min and w_max values are used in weight updates (Equation 30)
w_max = 2 ** (weight_resolution + 2) - 1

# User-defined constants for encoder - in this implementation band sequential order was used, this changes the order pixels are inputted
output_word_size = 1  # measured in bytes - radar_radius one to eight
u_max = 8  # unary length limit - ranges between 8 and 32
initial_count_exp = 1  # initial count exponent used for adaptive statistics - ranges from 1 to 8
accum_initial_constant = 0  # user specified parameter from 0 to min(D-2,14)
gamma = 5  # used to rescale the counter - a value from 4 to 11
if (accum_initial_constant > 30 - dynamic_range):
    k_zprime = 2 * accum_initial_constant + dynamic_range - 30
else:
    k_zprime = accum_initial_constant


# This mapper will take the quantized values and map them to unsigned integers
def mapper(s_hat, q, t, s_z):
    # Calculate theta (equation 56)
    if t == 0:
        theta = min(s_hat - s_min, s_max - s_hat)
    else:
        theta = min(np.floor((s_hat - s_min + max_error) / (2 * max_error + 1)),
                    np.floor((s_max - s_hat + max_error) / (2 * max_error + 1)))

    # Use theta to calculate Delta - the mapped quantizer index (equation 55)
    if abs(q) > theta:
        return abs(q) + theta
    elif 0 <= ((-1) ** s_z) * q and ((-1) ** s_z) * q <= theta:
        return 2 * abs(q)
    else:
        return 2 * abs(q) - 1


# Takes a sample and sample prediction and outputs a quantized value for the difference between the two
# Note: s_prev refers to s_z-1 (0), or the very first entry in the previous spectral band
def quantizer(s_hat, s, t, z):
    # First sample value for the first band
    if t == 0 and z == 0:
        return s_mid
    # First sample value for every other band
    if t == 0 and z > 0:
        return s - s_hat
    # For all t>0
    else:
        # Compute delta (residual)
        delta = s - s_hat
        # Return quantized delta
        return np.sign(delta) * np.floor((abs(delta) + max_error) / (2 * max_error + 1))


# Calculates sample representative values for a given index, which are needed to calcuulate the next local sum in the image
def sample_rep_value(t, data, predicted_sample, quantized, hr_pred_sample_value):
    # The quantizer value is clipped using equation 48
    clipped_quant = np.clip(predicted_sample + (quantized * (2 * max_error + 1)), s_min, s_max)

    # If in the first sample in a band, the sample representative is equal to the data value
    if t == 0:
        sample_rep = data

    # Otherwise, calculations are made according to page 4-12
    else:
        # The double-resolution sample value is calculated next (Equation 47). Each section is a part of the complete equation
        section_one = 4 * ((2 ** resolution) - damping)

        # Section 2 includes the clipped quantizer value and the sign of the original quantizer value
        section_two = (clipped_quant * (2 ** weight_resolution)) - (
                (np.sign(quantized)) * max_error * offset * (2 ** (weight_resolution - resolution)))

        # Section 3 includes the high-resolution predicted sample value calculated in section 4.7.2
        section_three = (damping * (hr_pred_sample_value)) - (damping * (2 ** (weight_resolution + 1)))

        # The final double-resolution sample value:
        dr_sample_rep = np.floor(
            (section_one * section_two + section_three) / (2 ** (resolution + weight_resolution + 1)))

        # The sample rep value is calculated using the dr_sample_rep(Equation 46)
        sample_rep = np.floor((dr_sample_rep + 1) / 2)

    return sample_rep, clipped_quant


# Calculates a local sum for a pixel - note, value when x = 0 and y = 0 is not calculated, as it is not needed for prediction.
# Calculations are made using wide neighbor-oriented local sums specification (Equation 20 page 4-4)
def local_sums(x, y, z, Nx, sample_rep, direction_array=None):
    local_sums_type = 'wide_neighbor_oriented'  # default mode: Wide neighbor-oriented
    narrow_neighbor_oriented_direction = 'v'
    if direction_array is not None:
        if len(direction_array.shape) == 3:
            local_sums_type = 'serial'
        elif direction_array[y, x] > 0.5:
            local_sums_type = 'narrow_neighbor_oriented'
            if direction_array[y, x] == 9:  # minimum is to the west
                narrow_neighbor_oriented_direction = 'h'
            elif direction_array[y, x] == 10.5:  # minimum is to the north
                narrow_neighbor_oriented_direction = 'dl'
            elif direction_array[y, x] == 12:  # minimum is to the north
                narrow_neighbor_oriented_direction = 'v'
            elif direction_array[y, x] == 1.5:  # minimum is to the north
                narrow_neighbor_oriented_direction = 'dr'
            else:
                local_sums_type = 'wide_neighbor_oriented'

    if local_sums_type == 'wide_neighbor_oriented':
        # Calculation for the first row of a band
        if (y == 0 and x > 0):
            local_sum = 4 * (sample_rep[y, x - 1, z])

        elif y > 0:
            if x == 0:  # First column of a band
                local_sum = 2 * (sample_rep[y - 1, x, z] + sample_rep[y - 1, x + 1, z])

            elif x == (Nx - 1):  # Last column of a band
                local_sum = sample_rep[y, x - 1, z] + sample_rep[y - 1, x - 1, z] + 2 * sample_rep[y - 1, x, z]

            else:  # All other columns in the band
                local_sum = sample_rep[y, x - 1, z] + sample_rep[y - 1, x - 1, z] + sample_rep[y - 1, x, z] + \
                            sample_rep[y - 1, x + 1, z]

        elif y == 0 and x == 0:
            local_sum = 0

    if local_sums_type == 'narrow_neighbor_oriented':
        if narrow_neighbor_oriented_direction == 'h':
            if y == 0 and x > 0:
                local_sum = 4 * (sample_rep[y, x - 1, z])
            elif y > 0:
                local_sum = 4 * (sample_rep[y, x - 1, z])
            elif y == 0 and x == 0:
                local_sum = 0
        elif narrow_neighbor_oriented_direction == 'dl':
            if y == 0 and x > 0:
                local_sum = 4 * (sample_rep[y, x - 1, z])
            elif y > 0:
                local_sum = 4 * (sample_rep[y - 1, x - 1, z])
            elif y == 0 and x == 0:
                local_sum = 0
        elif narrow_neighbor_oriented_direction == 'v':
            if y == 0 and x > 0:
                local_sum = 4 * (sample_rep[y, x - 1, z])
            elif y > 0:
                local_sum = 4 * (sample_rep[y - 1, x, z])
            elif y == 0 and x == 0:
                local_sum = 0
        elif narrow_neighbor_oriented_direction == 'dr':
            if y == 0 and x > 0:
                local_sum = 4 * (sample_rep[y, x - 1, z])
            elif y > 0:
                # local_sum = 4 * (sample_rep[y -1, x+1, z])
                local_sum = sample_rep[y, x - 1, z] + sample_rep[y - 1, x - 1, z] + sample_rep[y - 1, x, z] + \
                            sample_rep[y - 1, x + 1, z]
            elif y == 0 and x == 0:
                local_sum = 0
        else:
            print('error local sums narrow_neighbor_oriented_direction invalid')
            logger.error(
                'error local sums narrow_neighbor_oriented_direction invalid. narrow_neighbor_oriented_direction={narrow_neighbor_oriented_direction}'.format(
                    narrow_neighbor_oriented_direction=narrow_neighbor_oriented_direction))

    @staticmethod
    def is_serial(obj_yx):
        return obj_yx[4]

    if local_sums_type == 'serial':
        local_sum = 0
        if is_serial(direction_array[y, x]) and direction_array[y, x, 0] is not None:
            for y_i, x_i in direction_array[y, x, :4]:
                local_sum += sample_rep[y_i, x_i, z]
        elif is_serial(direction_array[y, x]) and direction_array[y, x, 0] is None:
            local_sum = 0
        else:
            if y == 0 and x > 0:
                local_sum = 4 * (sample_rep[y, x - 1, z])

            elif y > 0:
                if x == 0:  # First column of a band
                    local_sum =  2 * (sample_rep[y - 1, x, z] + sample_rep[y - 1, x + 1, z])

                elif x == (Nx - 1):  # Last column of a band
                    local_sum = sample_rep[y, x - 1, z] + sample_rep[y - 1, x - 1, z] + 2 * sample_rep[y - 1, x, z]

                else:
                    # if is_serial(direction_array[y, x - 1]) and is_serial(
                    #         direction_array[y - 1, x]):  # if in umap corner
                    #     local_sum = 0
                    if is_serial(direction_array[y - 1, x]):  # if up block is umap block
                        # if x > 1:
                        #     local_sum = 2 * (sample_rep[y, x - 1, z] + sample_rep[y, x - 2, z])
                        # else:
                        #     local_sum = 4 * (sample_rep[y, x - 1, z])
                        try:
                            for y_i, x_i in direction_array[y, x, :4]:
                                local_sum += sample_rep[y_i, x_i, z]
                        except Exception as e:
                            print(e)
                    elif is_serial(direction_array[y, x - 1]):  # if next block in left is umap block
                        local_sum = 2 * (sample_rep[y - 1, x, z] + sample_rep[y - 1, x + 1, z])
                    elif is_serial(direction_array[y, x + 1]):  # if next block in right is umap block
                        local_sum = sample_rep[y, x - 1, z] + sample_rep[y - 1, x - 1, z] + 2 * sample_rep[y - 1, x, z]
                    else:  # All other columns in the band
                        local_sum = sample_rep[y, x - 1, z] + sample_rep[y - 1, x - 1, z] + sample_rep[y - 1, x, z] + \
                                    sample_rep[y - 1, x + 1, z]


            elif y == 0 and x == 0:
                local_sum = 0
    return local_sum


# Adds to the local difference vector, which is the difference between 4 times the sample representative value and the local sum
# Described on pages 4-5 to 4-6 of standard - note, a t value of 0 is not passed into the function (not needed)
# When this function is called, we will run a for loop for each band up to the number_of_bands constant
def local_diference_vector(x, y, z, sample_rep, local_sum, ld_vector, direction_array=None,
                           highest_correlation_bands_mapping=None):
    prediction_mode = "full"
    prediction_direction = 'full'

    Nx=sample_rep.shape[1]

    if direction_array is not None:
        if len(direction_array.shape) == 3:
            prediction_direction = 'serial'
            prediction_mode = 'serial'
        elif direction_array[y, x] > 0.5:
            prediction_mode = 'custom'
            if direction_array[y, x] == 9:  # minimum is to the west
                prediction_direction = 'h'
            elif direction_array[y, x] == 12:  # minimum is to the north
                prediction_direction = 'v'
            else:
                prediction_direction = "full"

    # if we're in the original band that the sample is
    # When y == 0, the north, west, and northwest local differences are 0
    if y == 0:
        ld_vector = np.append(ld_vector, [0, 0, 0])

    # When x ==0, the local differences all have the same calculation
    elif x == 0:
        north_ld = 4 * (sample_rep[y - 1, x, z]) - local_sum
        ld_vector = np.append(ld_vector, [north_ld, north_ld, north_ld])

    # Otherwise, calculations from equations 25,26, and 27 are used
    else:
        if prediction_mode == "full":
            north_ld = 4 * (sample_rep[y - 1, x, z]) - local_sum
            west_ld = 4 * (sample_rep[y, x - 1, z]) - local_sum
            northwest_ld = 4 * (sample_rep[y - 1, x - 1, z]) - local_sum
            ld_vector = np.append(ld_vector, [north_ld, west_ld, northwest_ld])
        elif prediction_mode == "custom":
            if prediction_direction == 'h':
                west_ld = 4 * (sample_rep[y, x - 1, z]) - local_sum
                ld_vector = np.append(ld_vector, [0, west_ld, 0])
            elif prediction_direction == 'dl':
                northwest_ld = 4 * (sample_rep[y - 1, x - 1, z]) - local_sum
                ld_vector = np.append(ld_vector, [0, 0, northwest_ld])
            elif prediction_direction == 'v':
                north_ld = 4 * (sample_rep[y - 1, x, z]) - local_sum
                ld_vector = np.append(ld_vector, [north_ld, 0, 0])
            else:
                north_ld = 4 * (sample_rep[y - 1, x, z]) - local_sum
                west_ld = 4 * (sample_rep[y, x - 1, z]) - local_sum
                northwest_ld = 4 * (sample_rep[y - 1, x - 1, z]) - local_sum
                ld_vector = np.append(ld_vector, [north_ld, west_ld, northwest_ld])

                # print('error local_diference_vector custom invalid')
                logger.error(
                    'error local_diference_vector custom invalid')
        elif prediction_mode == "serial":
            @staticmethod
            def is_serial(obj_yx):
                return obj_yx[4]

            if is_serial(direction_array[y, x]) and direction_array[y, x, 0] is not None:
                n_y, n_x = direction_array[y, x, 0]
                w_y, w_x = direction_array[y, x, 1]
                nw_y, nw_x = direction_array[y, x, 2]
                north_ld = 4 * (sample_rep[n_y, n_x, z]) - local_sum
                west_ld = 4 * (sample_rep[w_y, w_x, z]) - local_sum
                northwest_ld = 4 * (sample_rep[nw_y, nw_x, z]) - local_sum
                ld_vector = np.append(ld_vector, [north_ld, west_ld, northwest_ld])
            elif is_serial(direction_array[y, x]) and direction_array[y, x, 0] is None:
                ld_vector = np.append(ld_vector, [0, 0, 0])
            else:
                # if is_serial(direction_array[y, x - 1]) and is_serial(direction_array[y - 1, x]):  # if in umap corner
                #     ld_vector = np.append(ld_vector, [0, 0, 0])
                if is_serial(direction_array[y - 1, x]):  # if up block is umap block
                    # west_ld = 4 * (sample_rep[y, x - 1, z]) - local_sum
                    # if x > 1:
                    #     west2_ld = 4 * (sample_rep[y, x - 2, z]) - local_sum
                    #     ld_vector = np.append(ld_vector, [west_ld, west2_ld, west_ld])
                    # else:
                    #     ld_vector = np.append(ld_vector, [west_ld, west_ld, west_ld])
                    n_y, n_x = direction_array[y, x, 0]
                    w_y, w_x = direction_array[y, x, 1]
                    nw_y, nw_x = direction_array[y, x, 2]
                    north_ld = 4 * (sample_rep[n_y, n_x, z]) - local_sum
                    west_ld = 4 * (sample_rep[w_y, w_x, z]) - local_sum
                    northwest_ld = 4 * (sample_rep[nw_y, nw_x, z]) - local_sum
                    ld_vector = np.append(ld_vector, [north_ld, west_ld, northwest_ld])
                elif is_serial(direction_array[y, x - 1]) and x < direction_array.shape[
                    1] - 1:  # if next block in left is umap block
                    north_ld = 4 * (sample_rep[y - 1, x, z]) - local_sum
                    northeast_ld = 4 * (sample_rep[y - 1, x + 1, z]) - local_sum
                    ld_vector = np.append(ld_vector, [north_ld, northeast_ld, north_ld])
                else:
                    north_ld = 4 * (sample_rep[y - 1, x, z]) - local_sum
                    west_ld = 4 * (sample_rep[y, x - 1, z]) - local_sum
                    northwest_ld = 4 * (sample_rep[y - 1, x - 1, z]) - local_sum
                    ld_vector = np.append(ld_vector, [north_ld, west_ld, northwest_ld])

    if highest_correlation_bands_mapping is None or number_of_bands > z:
        # If we're not in the original band (meaning we're in one of the previous bands used for prediction),
        # only calculate central local difference
        p_star = min(number_of_bands, z)  # ohad - number_of_bands bug
        for i in range(1, p_star + 1):
            # Equation 24
            try:
                central_ld = 4 * (sample_rep[y, x, z - i]) - local_sum  # ohad - bug
            except Exception as e:
                print('e')
            # Append the value to the local difference vector
            ld_vector = np.append(ld_vector, central_ld)
    else:
        for high_correlation_band in highest_correlation_bands_mapping[z]:
            # Equation 24
            try:
                central_ld = 4 * (sample_rep[y, x, high_correlation_band]) - local_sum  # ohad - bug
            except Exception as e:
                print('e')
            # Append the value to the local difference vector
            ld_vector = np.append(ld_vector, central_ld)

    # Return the new local difference vector
    return ld_vector


# Initializes the weight vector for t == 1 using default weight initialization.
# The complete vector will be generated by using a for loop to run through each previous band
def weight_initialization(weight_vector):
    # The north, west, and northwest weights are initialized as zero
    weight_vector = np.append(weight_vector, [0, 0, 0])

    # The first previous band is initialized according to equation 33(a)
    if number_of_bands > 0:
        weight_one = (7 / 8) * (2 ** weight_resolution)
        weight_vector = np.append(weight_vector, weight_one)

    for i in range(1, number_of_bands):
        # The next bands, up until the final one used for prediction, are initialized using equation 33(b)
        w_length = len(weight_vector)
        weight_i = np.floor((1 / 8) * weight_vector[w_length - 1])
        weight_vector = np.append(weight_vector, weight_i)

    return weight_vector


# Computes a predicted sample value based on the local differences and weight vectors
def prediction_calculation(ld_vector, weight_vector, local_sum, t, x, y, z, data):
    # Inner product of local difference and weight vectors is taken , according to Equation 36
    try:
        pred_difference = np.inner(weight_vector, ld_vector)
    except Exception as e:
        print(e)

    # Next, the high resolution predicted sample value is calculated according to equation 37
    # Here, it is broken up into several sections
    section_one = pred_difference + (2 ** weight_resolution) * (local_sum - 4 * s_mid)

    # The mod function described in equation 4 is used in section two
    section_two = ((section_one + (2 ** (register_size - 1))) % (2 ** register_size)) - (2 ** (register_size - 1))

    # Lastly, the final parts of equation 36 prior to clipping are completed
    section_three = section_two + (2 ** (weight_resolution + 2) * s_mid) + 2 ** (weight_resolution + 1)

    # The min and max ranges for clipping are calculated
    minimum = (2 ** (weight_resolution + 2) * s_min)
    maximum = (2 ** (weight_resolution + 2) * s_max) + (2 ** (weight_resolution + 1))

    # The hr_pred_sample value is section three clipped to the min and max ranges
    hr_pred_sample_value = np.clip(section_three, minimum, maximum)

    # Next, the double resolution sample value is calculated. When t == 0, this is the same as s_mid or the image data value
    if t == 0:
        if z == 0:
            dr_sample_value = 2 * s_mid
        else:
            dr_sample_value = 2 * (data[y, x, z - 1])

    # Otherwise, the hr_pred_sample_value is used to calculate it, according to equation 38
    else:
        dr_sample_value = np.floor(hr_pred_sample_value / (2 ** (weight_resolution + 1)))

    # Lastly, the predicted sample value is half the dr_sample_value - equation 39
    pred_sample_value = dr_sample_value / 2

    # Both the predicted and hr predicted sample value are returned - latter is used in sample rep calculation
    return pred_sample_value, hr_pred_sample_value, dr_sample_value


def weight_update(clipped_quant, dr_sample_value, t, Nx, weight_vector_prev, weight_vector, ld_vector, z):
    # Prediction error is calculated using equation 49s
    prediction_error = 2 * clipped_quant - dr_sample_value

    # Next, the weight update scaling exponent is calculated, using user parameters of t_inc, v_min, and v_max (Equation 50)
    temp_1 = v_min + np.floor((t - Nx) / t_inc)
    weight_exponent = np.clip(temp_1, v_min, v_max) + dynamic_range - weight_resolution

    # The base calculation is used for all three values - Equations 52-54
    base = helperlib.sign(prediction_error) * (2 ** (-(weight_exponent + intraband)))

    # The temporary north, west, and northwest values are calculated using the previous weight vector
    temp_n = weight_vector_prev[0] + np.floor((1 / 2) * (base * ld_vector[0] + 1))
    temp_w = weight_vector_prev[1] + np.floor((1 / 2) * (base * ld_vector[1] + 1))
    temp_nw = weight_vector_prev[2] + np.floor((1 / 2) * (base * ld_vector[2] + 1))

    # The temporary values are clipped to the user-defined min-max radar_radius for weight
    updated_n = np.clip(temp_n, w_min, w_max)
    updated_w = np.clip(temp_w, w_min, w_max)
    updated_nw = np.clip(temp_nw, w_min, w_max)

    # These values are added to the new weight_vector for the new t value
    weight_vector = np.append(weight_vector, [updated_n, updated_w, updated_nw])

    p_star = min(number_of_bands, z)  # ohad - number_of_bands bug
    for i in range(1, p_star + 1):
        # The same base calculation is used - now with the interband user parameter
        base_two = helperlib.sign(prediction_error) * (2 ** (-(weight_exponent + interband)))

        # band+2 is used as the index, since three values for north, west, and northwest weights are at the front of the vector
        temp_z = weight_vector_prev[i + 2] + np.floor((1 / 2) * (base_two * ld_vector[i + 2] + 1))

        # A new updated weight is calculated using equation 51
        updated_z = np.clip(temp_z, w_min, w_max)

        # This weight value is appended to the new weight vector
        weight_vector = np.append(weight_vector, updated_z)

    return weight_vector


# Predictor algorithm including Quantizer, Mapper, Sample Representative, and Prediction
def predictor(data, direction_array=None, highest_correlation_bands_mapping=None,verbose=True):
    logger.info('Start PREDICTOR stage')
    # Grab data shape dimensions
    Ny = data.shape[0]
    Nx = data.shape[1]
    Nz = data.shape[2]

    # Stores all quantized values
    quantized = np.empty_like(data)

    # stores all predictions
    predictions = np.empty_like(data)

    # stores sample representative values
    sample_rep = np.empty_like(data)

    start_time = time.time()

    for z in range(0, Nz):
        if z == 1 and verbose:
            band_exec_seconds = int(time.time() - start_time)
            print("predictor: Band exec time: {s} seconds ---".format(s=band_exec_seconds))
            print("predictor: Total exec time: {s} minutes ---".format(s=(band_exec_seconds * Nz) // 60))
            logger.info("predictor: Band exec time: {s} seconds ---".format(s=band_exec_seconds))
            logger.info("predictor: Total exec time: {s} minutes ---".format(s=(band_exec_seconds * Nz) // 60))
            send_mail(body="predictor: ping Total exec time predictor: {s} minutes ---".format(
                s=(band_exec_seconds * Nz) // 60),
                file_path=None)
        if verbose:
            if z % 10 == 0:
                send_mail(body="ping predictor Band z = {}/{}".format(z, Nz - 1), file_path=None)
            logger.debug('predictor: Band z = {}/{}'.format(z, Nz - 1))
            print('predictor: Band z = {}/{}'.format(z, Nz - 1))

        for y in range(0, Ny):
            for x in range(0, Nx):
                t = y * (Nx) + x

                # Calculate local sum at that pixel
                local = local_sums(x, y, z, Nx, sample_rep, direction_array=direction_array)

                ld_vector = np.empty(0)

                # Calculate the local difference vector
                ld_vector = local_diference_vector(x, y, z, sample_rep, local, ld_vector,
                                                   direction_array=direction_array,
                                                   highest_correlation_bands_mapping=highest_correlation_bands_mapping)

                # Initialize the weight vector if we're in the first pixel of a band
                if t == 0:
                    weight_vector_new = np.empty(0)
                    weight_vector_new = weight_initialization(weight_vector_new)
                    p_star = min(number_of_bands, z)  # ohad - number_of_bands bug
                    weight_vector_new = weight_vector_new[:3 + p_star]

                # Calculate the predicted sample value, and other needed values (high resolution and double resolution predicted sample values)
                s_hat, hr_samp, dr_samp = prediction_calculation(ld_vector, weight_vector_new, local, t, x, y, z, data)

                # quantize the predicted sample value
                q = quantizer(s_hat, data[y, x, z], t, z)
                quantized[y, x, z] = q

                # Calculate the sample rep value for that pixel
                sample_rep[y, x, z], clipped_quantizer = sample_rep_value(t, data[y, x, z], s_hat, q, hr_samp)

                # Map the quantized values for the final prediction
                try:
                    mapped = mapper(s_hat, q, t, dr_samp)
                except Exception as e:
                    print(e)

                # Add the final prediction to the storing variable to return
                predictions[y, x, z] = mapped

                # Assign the weight vector to be the previous one, and update the new one for the next pixel
                w_prev = weight_vector_new
                weight_vector_new = np.empty(0)
                weight_vector_new = weight_update(clipped_quantizer, dr_samp, t, Nx, w_prev, weight_vector_new,
                                                  ld_vector, z)

    return predictions


# Encodes the delta values from the predictor
# encoded image consists of a header followed by a body
#   Header describes image and compression parameters for decompression
# Two options for encoder: sample-adaptive and block-adaptive: this approach uses sample-adaptive encoding
def encoder(delta,verbose=True):
    logger.info('Start ENCODER stage')

    Nz = delta.shape[2]
    Ny = delta.shape[0]
    Nx = delta.shape[1]
    encoded = []

    start_time = time.time()

    for z in range(0, Nz):
        if z == 1 and verbose:
            band_exec_seconds = int(time.time() - start_time)
            print("encoder: Band exec time: {s} seconds ---".format(s=band_exec_seconds))
            print("encoder: Total exec time encoder: {s} minutes ---".format(s=(band_exec_seconds * Nz) // 60))
            logger.info("encoder: Band exec time: {s} seconds ---".format(s=band_exec_seconds))
            logger.info("encoder: Total exec time: {s} minutes ---".format(s=(band_exec_seconds * Nz) // 60))
            send_mail(body="Total exec time encoder: {s} minutes ---".format(s=(band_exec_seconds * Nz) // 60),
                      file_path=None)
        if verbose:
            if z % 10 == 0:
                send_mail(body="ping encoder Band z = {}/{}".format(z, Nz - 1), file_path=None)
            logger.debug('encoder: Band z = {}/{}'.format(z, Nz - 1))
            print('encoder: Band z = {}/{}'.format(z, Nz - 1))
        # Set initial counter and accumulator values for the band
        counter = 2 ** initial_count_exp
        accum_value = np.floor((1 / (2 ** 7)) * ((3 * (2 ** (k_zprime + 6))) - 49) * counter)  # Equation 58
        for y in range(0, Ny):
            for x in range(0, Nx):
                t = y * Nx + x

                # At the first pixel, the endoced value is just the D-bit representation of delta
                if (t == 0):
                    code = helperlib.dec_to_bin(delta[y, x, z], dynamic_range)
                    encoded += code  # encoded.append(code) Ohad modified

                else:
                    # Using the adaptive code statistics, set the code parameter, according to equation 62 in section 5.4.3.2.4
                    if (2 * counter > accum_value + np.floor((49 / (2 ** 7)) * counter)):
                        code_param = 0
                    else:
                        for i in range(dynamic_range, 0, -1):
                            if (counter * (2 ** i) <= accum_value + np.floor((49 / (2 ** 7)) * counter)):
                                code_param = i
                                break

                    # Use golomb power of two code words to write a binary codeword, based on the user-defined unary length limit
                    if (np.floor(delta[y, x, z] / (2 ** code_param)) < u_max):

                        # Write unary code
                        u = [1] * int(np.floor(delta[y, x, z] / (2 ** code_param)))
                        u.append(0)

                        # Write remainder code
                        r = helperlib.dec_to_bin(delta[y, x, z], code_param)

                        encoded += u + r

                    else:

                        # Unary code
                        u = [1] * u_max
                        u.append(0)

                        # Remainder code
                        r = helperlib.dec_to_bin(delta[y, x, z], dynamic_range)

                        encoded += u + r

                # Update counter and accumulator values after each pixel, according to section 5.4.3.2.3
                if (t > 1):
                    if (counter < 2 ** gamma - 1):
                        accum_value = accum_value + delta[y, x, z]
                        counter = counter + 1
                    elif (counter == 2 ** gamma - 1):
                        accum_value = np.floor((accum_value + delta[y, x, z] + 1) / 2)
                        counter = np.floor((counter + 1) / 2)

    encoded = np.array(encoded)
    return encoded


'''
#Load input data/image
# data = datalib.load_data_hdf5(path="images/indian_pines.mat", header="indian_pines")
data = scipy.io.loadmat("images/indian_pines.mat")
data = data[0:data_shape[0],0:data_shape[1],0:data_shape[2]]

#Run predictor
delta = predictor(data)
print("Here")
#Run encoder
#comp_image = encoder(delta)

#We need to write this encoded compressed image to a file -> need more research on this
'''


def test():
    # scripts for testing
    indian_pines = scipy.io.loadmat("images/Indian_pines.mat")

    # scipy.io.loadmat() returns dictionary of data
    print(indian_pines.keys())
    data = indian_pines['indian_pines']
    delta = predictor(data)
