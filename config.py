from pathlib import Path

import numpy as np

from Utils.logging_functions import get_time_str
from Utils.spectral_functions import *
import logging
import shutil

logger = logging.getLogger('my_logger')

setup = 'windows'  # 'linux'
start_time = get_time_str()

debug = True
use_target_signature = False

disable_detection = True
disable_pca = True
disable_tsp = True  # <<
disable_index_mapping_compression = True  # <<
disable_matrix_clustering = True
disable_plot_all_blocks = False
disable_spatial_reordering = True
disable_select_highest_correlation_bands = True
block_fresh_start = True  # <<          # mode for detach first elements in block from previous pixels

disable_compression = True
disable_decompression = True

disable_error_correction_flag = False
error_correction_x_stride = 10
simulate_error_in_encoded = True
return_parity_array = False  # binary parity: modulo 2 on each row in encoded
error_correction_crc_flag = True  # modulo 10 over each line in residuals
error_correction_crc_modulo=10

data_source = 'Indian_pines'
comments = 'error_loc_and_correct'
# comments = 'global_no_crop'
# comments = 'dictionary'

if data_source == 'Indian_pines':  #
    data_label = 'Indian_pines'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))

    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Owner\\PycharmProjects\\hsi\\Data\\AVIRIS\\Indian_pines\\")

    spectral_filename = "Indian_pines.mat"
    key_for_image='indian_pines'

    coarse_factor = 1
    coarse_factor_band = 1

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = None

    start_nm = 400  # 0.4 µm in nm
    end_nm = 2500  # 2.5 µm in nm

    # Total number of bands (224 bands)
    num_bands = 220

    # Generate the wavelengths
    provided_center_bands = np.linspace(start_nm, end_nm, num=num_bands)

if data_source == 'Salinas':  #
    data_label = 'Salinas'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))

    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Owner\\PycharmProjects\\hsi\\Data\\AVIRIS\\Salinas\\")

    spectral_filename = "Salinas.mat"
    key_for_image='salinas'

    coarse_factor = 1
    coarse_factor_band = 1

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = None

    start_nm = 400  # 0.4 µm in nm
    end_nm = 2500  # 2.5 µm in nm

    # Total number of bands (224 bands)
    num_bands = 224

    # Generate the wavelengths
    provided_center_bands = np.linspace(start_nm, end_nm, num=num_bands)

if data_source == 'KSC':  #
    data_label = 'KSC'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))

    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Owner\\PycharmProjects\\hsi\\Data\\AVIRIS\\KSC\\")

    spectral_filename = "KSC.mat"
    key_for_image='KSC'

    coarse_factor = 1
    coarse_factor_band = 1

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = None

    start_nm = 400  # 0.4 µm in nm
    end_nm = 2500  # 2.5 µm in nm

    # Total number of bands (224 bands)
    num_bands = 224

    # Generate the wavelengths
    provided_center_bands = np.linspace(start_nm, end_nm, num=num_bands)

if data_source == 'Pavia':  #
    data_label = 'Pavia'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))

    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Owner\\PycharmProjects\\hsi\\Data\\AVIRIS\\Pavia\\")

    spectral_filename = "Pavia.mat"
    key_for_image='pavia'

    coarse_factor = 1
    coarse_factor_band = 1

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = None

    start_nm = 400  # 0.4 µm in nm
    end_nm = 2500  # 2.5 µm in nm

    # Total number of bands (224 bands)
    num_bands = 224

    # Generate the wavelengths
    provided_center_bands = np.linspace(start_nm, end_nm, num=num_bands)

if data_source == 'Cuprite':  #
    data_label = 'Cuprite'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))

    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Owner\\PycharmProjects\\hsi\\Data\\AVIRIS\\Cuprite\\")

    spectral_filename = "Cuprite_f970619t01p02_r02_sc03.a.rfl.mat"
    key_for_image='X'

    coarse_factor = 1
    coarse_factor_band = 1

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = None

    start_nm = 400  # 0.4 µm in nm
    end_nm = 2500  # 2.5 µm in nm

    # Total number of bands (224 bands)
    num_bands = 224

    # Generate the wavelengths
    provided_center_bands = np.linspace(start_nm, end_nm, num=num_bands)

if data_source == 'Botswana':  #
    data_label = 'Botswana'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))

    datapath = Path(r"/home/ohadshapira1/hsi/Data/AVIRIS/Botswana/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Owner\\PycharmProjects\\hsi\\Data\\AVIRIS\\Botswana\\")

    spectral_filename = "Botswana.mat"
    key_for_image='Botswana'

    coarse_factor = 1
    coarse_factor_band = 1

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = None

    start_nm = 400  # 0.4 µm in nm
    end_nm = 2500  # 2.5 µm in nm

    # Total number of bands (224 bands)
    num_bands = 220

    # Generate the wavelengths
    provided_center_bands = np.linspace(start_nm, end_nm, num=num_bands)


# working:
# 3.5% V;   For var_threshold_max=0: 12.8%
if data_source == 'hawaii':  #
    data_label = 'Hawaii'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))

    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Owner\\PycharmProjects\\hsi\\Data\\AVIRIS\\Hawaii\\f180212t01p00r12rdn_e\\")

    spectral_filename = "f180212t01p00r12rdn_e_sc01_ort_img"

    coarse_factor = 1  # 4
    coarse_factor_band = 1  # 3

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = None

    # disable_pca
    block_size = 31  # was 32
    block_density = 0.6
    var_threshold_max = 0  # 0.1
    # pca changed to 5 from 3

# 11% V
if data_source == 'aviris_test_data_yellowstone_sc10':  #
    data_label = 'aviris_test_data_yellowstone_sc10'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))
    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Owner\\PycharmProjects\\hsi\\Data\\Ccsds123_testdata\\aviris_yellowstone_f060925t01p00r12_sc10.cal-s16be-224x512x677.raw\\")

    spectral_filename = "aviris_yellowstone_f060925t01p00r12_sc10.cal-s16be-224x512x677.raw"
    signature_location_yx = (400, 50)
    coarse_factor = 1
    # coarse_factor_band = 4
    coarse_factor_band = 1

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = int(128 / coarse_factor_band)

    provided_center_bands = [365.9298, 375.594, 385.2625, 394.9355, 404.6129, 414.2946, 423.9808, 433.6713, 443.3662,
                             453.0655, 462.7692, 472.4773, 482.1898, 491.9066, 501.6279, 511.3535, 521.0836, 530.818,
                             540.5568, 550.3, 560.0477, 569.7996, 579.556, 589.3168, 599.0819, 608.8515, 618.6254,
                             628.4037, 638.1865, 647.9736, 657.7651, 667.561, 654.7923, 664.5994, 674.4012, 684.1979,
                             693.9894, 703.7756, 713.5566, 723.3325, 733.1031, 742.8685, 752.6287, 762.3837, 772.1335,
                             781.8781, 791.6174, 801.3516, 811.0805, 820.8043, 830.5228, 840.2361, 849.9442, 859.6471,
                             869.3448, 879.0372, 888.7245, 898.4066, 908.0834, 917.7551, 927.4214, 937.0827, 946.7387,
                             956.3895, 966.0351, 975.6755, 985.3106, 994.9406, 1004.565, 1014.185, 1023.799, 1033.408,
                             1043.012, 1052.611, 1062.204, 1071.793, 1081.376, 1090.954, 1100.526, 1110.094, 1119.656,
                             1129.213, 1138.765, 1148.311, 1157.853, 1167.389, 1176.92, 1186.446, 1195.966, 1205.482,
                             1214.992, 1224.497, 1233.996, 1243.491, 1252.98, 1262.464, 1252.773, 1262.746, 1272.718,
                             1282.691, 1292.662, 1302.634, 1312.606, 1322.577, 1332.548, 1342.519, 1352.49, 1362.46,
                             1372.43, 1382.4, 1392.369, 1402.339, 1412.308, 1422.277, 1432.245, 1442.214, 1452.182,
                             1462.15, 1472.118, 1482.085, 1492.052, 1502.019, 1511.986, 1521.952, 1531.918, 1541.885,
                             1551.85, 1561.816, 1571.781, 1581.746, 1591.711, 1601.675, 1611.64, 1621.604, 1631.568,
                             1641.531, 1651.494, 1661.458, 1671.42, 1681.383, 1691.345, 1701.307, 1711.269, 1721.231,
                             1731.192, 1741.153, 1751.114, 1761.075, 1771.036, 1780.996, 1790.956, 1800.915, 1810.875,
                             1820.834, 1830.793, 1840.752, 1850.71, 1860.669, 1870.627, 1871.784, 1865.964, 1876.025,
                             1886.085, 1896.141, 1906.196, 1916.248, 1926.298, 1936.346, 1946.391, 1956.435, 1966.475,
                             1976.514, 1986.55, 1996.584, 2006.615, 2016.645, 2026.672, 2036.696, 2046.719, 2056.739,
                             2066.756, 2076.772, 2086.785, 2096.796, 2106.804, 2116.81, 2126.814, 2136.816, 2146.815,
                             2156.812, 2166.807, 2176.799, 2186.789, 2196.777, 2206.762, 2216.745, 2226.726, 2236.705,
                             2246.681, 2256.655, 2266.626, 2276.595, 2286.562, 2296.527, 2306.49, 2316.449, 2326.407,
                             2336.363, 2346.316, 2356.267, 2366.215, 2376.161, 2386.105, 2396.047, 2405.986, 2415.923,
                             2425.858, 2435.79, 2445.72, 2455.648, 2465.573, 2475.496, 2485.417, 2495.336]

    # disable_pca
    block_size = 16
    block_density = 0.8
    var_threshold_max = 0

if data_source == 'aviris_test_data_yellowstone_sc00':  #
    data_label = 'aviris_test_data_yellowstone_sc00'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))
    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Owner\\PycharmProjects\\hsi\\Data\\Ccsds123_testdata\\AVIRIS\\")

    spectral_filename = "aviris_yellowstone_f060925t01p00r12_sc00.cal-s16be-224x512x677.raw"
    signature_location_yx = (400, 50)
    coarse_factor = 1
    # coarse_factor_band = 4
    coarse_factor_band = 1

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = int(128 / coarse_factor_band)

    provided_center_bands = [365.9298, 375.594, 385.2625, 394.9355, 404.6129, 414.2946, 423.9808, 433.6713, 443.3662,
                             453.0655, 462.7692, 472.4773, 482.1898, 491.9066, 501.6279, 511.3535, 521.0836, 530.818,
                             540.5568, 550.3, 560.0477, 569.7996, 579.556, 589.3168, 599.0819, 608.8515, 618.6254,
                             628.4037, 638.1865, 647.9736, 657.7651, 667.561, 654.7923, 664.5994, 674.4012, 684.1979,
                             693.9894, 703.7756, 713.5566, 723.3325, 733.1031, 742.8685, 752.6287, 762.3837, 772.1335,
                             781.8781, 791.6174, 801.3516, 811.0805, 820.8043, 830.5228, 840.2361, 849.9442, 859.6471,
                             869.3448, 879.0372, 888.7245, 898.4066, 908.0834, 917.7551, 927.4214, 937.0827, 946.7387,
                             956.3895, 966.0351, 975.6755, 985.3106, 994.9406, 1004.565, 1014.185, 1023.799, 1033.408,
                             1043.012, 1052.611, 1062.204, 1071.793, 1081.376, 1090.954, 1100.526, 1110.094, 1119.656,
                             1129.213, 1138.765, 1148.311, 1157.853, 1167.389, 1176.92, 1186.446, 1195.966, 1205.482,
                             1214.992, 1224.497, 1233.996, 1243.491, 1252.98, 1262.464, 1252.773, 1262.746, 1272.718,
                             1282.691, 1292.662, 1302.634, 1312.606, 1322.577, 1332.548, 1342.519, 1352.49, 1362.46,
                             1372.43, 1382.4, 1392.369, 1402.339, 1412.308, 1422.277, 1432.245, 1442.214, 1452.182,
                             1462.15, 1472.118, 1482.085, 1492.052, 1502.019, 1511.986, 1521.952, 1531.918, 1541.885,
                             1551.85, 1561.816, 1571.781, 1581.746, 1591.711, 1601.675, 1611.64, 1621.604, 1631.568,
                             1641.531, 1651.494, 1661.458, 1671.42, 1681.383, 1691.345, 1701.307, 1711.269, 1721.231,
                             1731.192, 1741.153, 1751.114, 1761.075, 1771.036, 1780.996, 1790.956, 1800.915, 1810.875,
                             1820.834, 1830.793, 1840.752, 1850.71, 1860.669, 1870.627, 1871.784, 1865.964, 1876.025,
                             1886.085, 1896.141, 1906.196, 1916.248, 1926.298, 1936.346, 1946.391, 1956.435, 1966.475,
                             1976.514, 1986.55, 1996.584, 2006.615, 2016.645, 2026.672, 2036.696, 2046.719, 2056.739,
                             2066.756, 2076.772, 2086.785, 2096.796, 2106.804, 2116.81, 2126.814, 2136.816, 2146.815,
                             2156.812, 2166.807, 2176.799, 2186.789, 2196.777, 2206.762, 2216.745, 2226.726, 2236.705,
                             2246.681, 2256.655, 2266.626, 2276.595, 2286.562, 2296.527, 2306.49, 2316.449, 2326.407,
                             2336.363, 2346.316, 2356.267, 2366.215, 2376.161, 2386.105, 2396.047, 2405.986, 2415.923,
                             2425.858, 2435.79, 2445.72, 2455.648, 2465.573, 2475.496, 2485.417, 2495.336]

    # disable_pca
    block_size = 16
    block_density = 0.8
    var_threshold_max = 0

if data_source == 'aviris_test_data_yellowstone_sc11':  #
    data_label = 'aviris_test_data_yellowstone_sc11'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))
    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Owner\\PycharmProjects\\hsi\\Data\\Ccsds123_testdata\\AVIRIS\\")

    spectral_filename = "aviris_yellowstone_f060925t01p00r12_sc11.cal-s16be-224x512x677.raw"
    signature_location_yx = (400, 50)
    coarse_factor = 1
    # coarse_factor_band = 4
    coarse_factor_band = 1

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = int(128 / coarse_factor_band)

    provided_center_bands = [365.9298, 375.594, 385.2625, 394.9355, 404.6129, 414.2946, 423.9808, 433.6713, 443.3662,
                             453.0655, 462.7692, 472.4773, 482.1898, 491.9066, 501.6279, 511.3535, 521.0836, 530.818,
                             540.5568, 550.3, 560.0477, 569.7996, 579.556, 589.3168, 599.0819, 608.8515, 618.6254,
                             628.4037, 638.1865, 647.9736, 657.7651, 667.561, 654.7923, 664.5994, 674.4012, 684.1979,
                             693.9894, 703.7756, 713.5566, 723.3325, 733.1031, 742.8685, 752.6287, 762.3837, 772.1335,
                             781.8781, 791.6174, 801.3516, 811.0805, 820.8043, 830.5228, 840.2361, 849.9442, 859.6471,
                             869.3448, 879.0372, 888.7245, 898.4066, 908.0834, 917.7551, 927.4214, 937.0827, 946.7387,
                             956.3895, 966.0351, 975.6755, 985.3106, 994.9406, 1004.565, 1014.185, 1023.799, 1033.408,
                             1043.012, 1052.611, 1062.204, 1071.793, 1081.376, 1090.954, 1100.526, 1110.094, 1119.656,
                             1129.213, 1138.765, 1148.311, 1157.853, 1167.389, 1176.92, 1186.446, 1195.966, 1205.482,
                             1214.992, 1224.497, 1233.996, 1243.491, 1252.98, 1262.464, 1252.773, 1262.746, 1272.718,
                             1282.691, 1292.662, 1302.634, 1312.606, 1322.577, 1332.548, 1342.519, 1352.49, 1362.46,
                             1372.43, 1382.4, 1392.369, 1402.339, 1412.308, 1422.277, 1432.245, 1442.214, 1452.182,
                             1462.15, 1472.118, 1482.085, 1492.052, 1502.019, 1511.986, 1521.952, 1531.918, 1541.885,
                             1551.85, 1561.816, 1571.781, 1581.746, 1591.711, 1601.675, 1611.64, 1621.604, 1631.568,
                             1641.531, 1651.494, 1661.458, 1671.42, 1681.383, 1691.345, 1701.307, 1711.269, 1721.231,
                             1731.192, 1741.153, 1751.114, 1761.075, 1771.036, 1780.996, 1790.956, 1800.915, 1810.875,
                             1820.834, 1830.793, 1840.752, 1850.71, 1860.669, 1870.627, 1871.784, 1865.964, 1876.025,
                             1886.085, 1896.141, 1906.196, 1916.248, 1926.298, 1936.346, 1946.391, 1956.435, 1966.475,
                             1976.514, 1986.55, 1996.584, 2006.615, 2016.645, 2026.672, 2036.696, 2046.719, 2056.739,
                             2066.756, 2076.772, 2086.785, 2096.796, 2106.804, 2116.81, 2126.814, 2136.816, 2146.815,
                             2156.812, 2166.807, 2176.799, 2186.789, 2196.777, 2206.762, 2216.745, 2226.726, 2236.705,
                             2246.681, 2256.655, 2266.626, 2276.595, 2286.562, 2296.527, 2306.49, 2316.449, 2326.407,
                             2336.363, 2346.316, 2356.267, 2366.215, 2376.161, 2386.105, 2396.047, 2405.986, 2415.923,
                             2425.858, 2435.79, 2445.72, 2455.648, 2465.573, 2475.496, 2485.417, 2495.336]

    # disable_pca
    block_size = 16
    block_density = 0.8
    var_threshold_max = 0

if data_source == 'aviris_test_data_yellowstone_sc18':  #
    data_label = 'aviris_test_data_yellowstone_sc18'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))
    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Owner\\PycharmProjects\\hsi\\Data\\Ccsds123_testdata\\AVIRIS\\")

    spectral_filename = "aviris_yellowstone_f060925t01p00r12_sc18.cal-s16be-224x512x677.raw"
    signature_location_yx = (400, 50)
    coarse_factor = 1
    # coarse_factor_band = 4
    coarse_factor_band = 1

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = int(128 / coarse_factor_band)

    provided_center_bands = [365.9298, 375.594, 385.2625, 394.9355, 404.6129, 414.2946, 423.9808, 433.6713, 443.3662,
                             453.0655, 462.7692, 472.4773, 482.1898, 491.9066, 501.6279, 511.3535, 521.0836, 530.818,
                             540.5568, 550.3, 560.0477, 569.7996, 579.556, 589.3168, 599.0819, 608.8515, 618.6254,
                             628.4037, 638.1865, 647.9736, 657.7651, 667.561, 654.7923, 664.5994, 674.4012, 684.1979,
                             693.9894, 703.7756, 713.5566, 723.3325, 733.1031, 742.8685, 752.6287, 762.3837, 772.1335,
                             781.8781, 791.6174, 801.3516, 811.0805, 820.8043, 830.5228, 840.2361, 849.9442, 859.6471,
                             869.3448, 879.0372, 888.7245, 898.4066, 908.0834, 917.7551, 927.4214, 937.0827, 946.7387,
                             956.3895, 966.0351, 975.6755, 985.3106, 994.9406, 1004.565, 1014.185, 1023.799, 1033.408,
                             1043.012, 1052.611, 1062.204, 1071.793, 1081.376, 1090.954, 1100.526, 1110.094, 1119.656,
                             1129.213, 1138.765, 1148.311, 1157.853, 1167.389, 1176.92, 1186.446, 1195.966, 1205.482,
                             1214.992, 1224.497, 1233.996, 1243.491, 1252.98, 1262.464, 1252.773, 1262.746, 1272.718,
                             1282.691, 1292.662, 1302.634, 1312.606, 1322.577, 1332.548, 1342.519, 1352.49, 1362.46,
                             1372.43, 1382.4, 1392.369, 1402.339, 1412.308, 1422.277, 1432.245, 1442.214, 1452.182,
                             1462.15, 1472.118, 1482.085, 1492.052, 1502.019, 1511.986, 1521.952, 1531.918, 1541.885,
                             1551.85, 1561.816, 1571.781, 1581.746, 1591.711, 1601.675, 1611.64, 1621.604, 1631.568,
                             1641.531, 1651.494, 1661.458, 1671.42, 1681.383, 1691.345, 1701.307, 1711.269, 1721.231,
                             1731.192, 1741.153, 1751.114, 1761.075, 1771.036, 1780.996, 1790.956, 1800.915, 1810.875,
                             1820.834, 1830.793, 1840.752, 1850.71, 1860.669, 1870.627, 1871.784, 1865.964, 1876.025,
                             1886.085, 1896.141, 1906.196, 1916.248, 1926.298, 1936.346, 1946.391, 1956.435, 1966.475,
                             1976.514, 1986.55, 1996.584, 2006.615, 2016.645, 2026.672, 2036.696, 2046.719, 2056.739,
                             2066.756, 2076.772, 2086.785, 2096.796, 2106.804, 2116.81, 2126.814, 2136.816, 2146.815,
                             2156.812, 2166.807, 2176.799, 2186.789, 2196.777, 2206.762, 2216.745, 2226.726, 2236.705,
                             2246.681, 2256.655, 2266.626, 2276.595, 2286.562, 2296.527, 2306.49, 2316.449, 2326.407,
                             2336.363, 2346.316, 2356.267, 2366.215, 2376.161, 2386.105, 2396.047, 2405.986, 2415.923,
                             2425.858, 2435.79, 2445.72, 2455.648, 2465.573, 2475.496, 2485.417, 2495.336]

    # disable_pca
    block_size = 16
    block_density = 0.8
    var_threshold_max = 0
# 30: 4% V
if data_source == 'aviris_test_data_yellowstone_sc03':  #
    # compression_ratio_change: -0.07870241475379045
    # threshold_value: 300
    # max_euclidian_threshold: 30
    # max_angle: 30
    # Labels: 468.0
    # Pixels: 279432
    #
    # compression_ratio_change: -0.08914871390114551
    # End
    # simulation
    # for: aviris_test_data_yellowstone_sc03
    # threshold_value: 800
    # max_euclidian_threshold: 30
    # max_angle: 20
    # Labels: 872.0
    # Pixels: 187812
    data_label = 'aviris_test_data_yellowstone_sc03'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))
    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Owner\\PycharmProjects\\hsi\\Data\\Ccsds123_testdata\\AVIRIS\\")

    spectral_filename = "aviris_yellowstone_f060925t01p00r12_sc03.uncal-u16be-224x512x680.raw"
    signature_location_yx = (400, 50)
    coarse_factor = 1
    coarse_factor_band = 1

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = int(128 / coarse_factor_band)

    provided_center_bands = [365.9298, 375.594, 385.2625, 394.9355, 404.6129, 414.2946, 423.9808, 433.6713, 443.3662,
                             453.0655, 462.7692, 472.4773, 482.1898, 491.9066, 501.6279, 511.3535, 521.0836, 530.818,
                             540.5568, 550.3, 560.0477, 569.7996, 579.556, 589.3168, 599.0819, 608.8515, 618.6254,
                             628.4037, 638.1865, 647.9736, 657.7651, 667.561, 654.7923, 664.5994, 674.4012, 684.1979,
                             693.9894, 703.7756, 713.5566, 723.3325, 733.1031, 742.8685, 752.6287, 762.3837, 772.1335,
                             781.8781, 791.6174, 801.3516, 811.0805, 820.8043, 830.5228, 840.2361, 849.9442, 859.6471,
                             869.3448, 879.0372, 888.7245, 898.4066, 908.0834, 917.7551, 927.4214, 937.0827, 946.7387,
                             956.3895, 966.0351, 975.6755, 985.3106, 994.9406, 1004.565, 1014.185, 1023.799, 1033.408,
                             1043.012, 1052.611, 1062.204, 1071.793, 1081.376, 1090.954, 1100.526, 1110.094, 1119.656,
                             1129.213, 1138.765, 1148.311, 1157.853, 1167.389, 1176.92, 1186.446, 1195.966, 1205.482,
                             1214.992, 1224.497, 1233.996, 1243.491, 1252.98, 1262.464, 1252.773, 1262.746, 1272.718,
                             1282.691, 1292.662, 1302.634, 1312.606, 1322.577, 1332.548, 1342.519, 1352.49, 1362.46,
                             1372.43, 1382.4, 1392.369, 1402.339, 1412.308, 1422.277, 1432.245, 1442.214, 1452.182,
                             1462.15, 1472.118, 1482.085, 1492.052, 1502.019, 1511.986, 1521.952, 1531.918, 1541.885,
                             1551.85, 1561.816, 1571.781, 1581.746, 1591.711, 1601.675, 1611.64, 1621.604, 1631.568,
                             1641.531, 1651.494, 1661.458, 1671.42, 1681.383, 1691.345, 1701.307, 1711.269, 1721.231,
                             1731.192, 1741.153, 1751.114, 1761.075, 1771.036, 1780.996, 1790.956, 1800.915, 1810.875,
                             1820.834, 1830.793, 1840.752, 1850.71, 1860.669, 1870.627, 1871.784, 1865.964, 1876.025,
                             1886.085, 1896.141, 1906.196, 1916.248, 1926.298, 1936.346, 1946.391, 1956.435, 1966.475,
                             1976.514, 1986.55, 1996.584, 2006.615, 2016.645, 2026.672, 2036.696, 2046.719, 2056.739,
                             2066.756, 2076.772, 2086.785, 2096.796, 2106.804, 2116.81, 2126.814, 2136.816, 2146.815,
                             2156.812, 2166.807, 2176.799, 2186.789, 2196.777, 2206.762, 2216.745, 2226.726, 2236.705,
                             2246.681, 2256.655, 2266.626, 2276.595, 2286.562, 2296.527, 2306.49, 2316.449, 2326.407,
                             2336.363, 2346.316, 2356.267, 2366.215, 2376.161, 2386.105, 2396.047, 2405.986, 2415.923,
                             2425.858, 2435.79, 2445.72, 2455.648, 2465.573, 2475.496, 2485.417, 2495.336]

    # disable_pca
    block_size = 32
    block_density = 0.8
    var_threshold_max = 0.1

# 32: 17% V
if data_source == 'aviris_test_data_hawaii':  #
    data_label = 'aviris_test_data_hawaii'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))
    datapath = Path(r"/Owner/ohadshapira1/hsi/Data/Ccsds123_testdata\\AVIRIS\\")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Owner\\PycharmProjects\\hsi\\Data\\Ccsds123_testdata\\AVIRIS\\")

    spectral_filename = "aviris_hawaii_f011020t01p03r05_sc01.uncal-u16be-224x512x614.raw"
    signature_location_yx = (400, 50)
    coarse_factor = 1
    # coarse_factor_band = 4
    coarse_factor_band = 2

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = int(128 / coarse_factor_band)

    provided_center_bands = [365.9298, 375.594, 385.2625, 394.9355, 404.6129, 414.2946, 423.9808, 433.6713, 443.3662,
                             453.0655, 462.7692, 472.4773, 482.1898, 491.9066, 501.6279, 511.3535, 521.0836, 530.818,
                             540.5568, 550.3, 560.0477, 569.7996, 579.556, 589.3168, 599.0819, 608.8515, 618.6254,
                             628.4037, 638.1865, 647.9736, 657.7651, 667.561, 654.7923, 664.5994, 674.4012, 684.1979,
                             693.9894, 703.7756, 713.5566, 723.3325, 733.1031, 742.8685, 752.6287, 762.3837, 772.1335,
                             781.8781, 791.6174, 801.3516, 811.0805, 820.8043, 830.5228, 840.2361, 849.9442, 859.6471,
                             869.3448, 879.0372, 888.7245, 898.4066, 908.0834, 917.7551, 927.4214, 937.0827, 946.7387,
                             956.3895, 966.0351, 975.6755, 985.3106, 994.9406, 1004.565, 1014.185, 1023.799, 1033.408,
                             1043.012, 1052.611, 1062.204, 1071.793, 1081.376, 1090.954, 1100.526, 1110.094, 1119.656,
                             1129.213, 1138.765, 1148.311, 1157.853, 1167.389, 1176.92, 1186.446, 1195.966, 1205.482,
                             1214.992, 1224.497, 1233.996, 1243.491, 1252.98, 1262.464, 1252.773, 1262.746, 1272.718,
                             1282.691, 1292.662, 1302.634, 1312.606, 1322.577, 1332.548, 1342.519, 1352.49, 1362.46,
                             1372.43, 1382.4, 1392.369, 1402.339, 1412.308, 1422.277, 1432.245, 1442.214, 1452.182,
                             1462.15, 1472.118, 1482.085, 1492.052, 1502.019, 1511.986, 1521.952, 1531.918, 1541.885,
                             1551.85, 1561.816, 1571.781, 1581.746, 1591.711, 1601.675, 1611.64, 1621.604, 1631.568,
                             1641.531, 1651.494, 1661.458, 1671.42, 1681.383, 1691.345, 1701.307, 1711.269, 1721.231,
                             1731.192, 1741.153, 1751.114, 1761.075, 1771.036, 1780.996, 1790.956, 1800.915, 1810.875,
                             1820.834, 1830.793, 1840.752, 1850.71, 1860.669, 1870.627, 1871.784, 1865.964, 1876.025,
                             1886.085, 1896.141, 1906.196, 1916.248, 1926.298, 1936.346, 1946.391, 1956.435, 1966.475,
                             1976.514, 1986.55, 1996.584, 2006.615, 2016.645, 2026.672, 2036.696, 2046.719, 2056.739,
                             2066.756, 2076.772, 2086.785, 2096.796, 2106.804, 2116.81, 2126.814, 2136.816, 2146.815,
                             2156.812, 2166.807, 2176.799, 2186.789, 2196.777, 2206.762, 2216.745, 2226.726, 2236.705,
                             2246.681, 2256.655, 2266.626, 2276.595, 2286.562, 2296.527, 2306.49, 2316.449, 2326.407,
                             2336.363, 2346.316, 2356.267, 2366.215, 2376.161, 2386.105, 2396.047, 2405.986, 2415.923,
                             2425.858, 2435.79, 2445.72, 2455.648, 2465.573, 2475.496, 2485.417, 2495.336]

    # disable_pca
    block_size = 30
    block_density = 0.8
    var_threshold_max = 0

# ----
# burst:
# Detect stats over 9286 samples: 0.8972646995477063
# Correct stats over 9286 samples: 0.6450570751669179
if data_source == 'aviris_test_data_maine_sc10':  #
    data_label = 'aviris_test_data_maine_sc10'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))
    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Owner\\PycharmProjects\\hsi\\Data\\Ccsds123_testdata\\AVIRIS\\")

    spectral_filename = "aviris_maine_f030828t01p00r05_sc10.uncal-u16be-224x512x680.raw"
    signature_location_yx = (400, 50)
    coarse_factor = 1
    coarse_factor_band = 1

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = 128

    provided_center_bands = [365.9298, 375.594, 385.2625, 394.9355, 404.6129, 414.2946, 423.9808, 433.6713, 443.3662,
                             453.0655, 462.7692, 472.4773, 482.1898, 491.9066, 501.6279, 511.3535, 521.0836, 530.818,
                             540.5568, 550.3, 560.0477, 569.7996, 579.556, 589.3168, 599.0819, 608.8515, 618.6254,
                             628.4037, 638.1865, 647.9736, 657.7651, 667.561, 654.7923, 664.5994, 674.4012, 684.1979,
                             693.9894, 703.7756, 713.5566, 723.3325, 733.1031, 742.8685, 752.6287, 762.3837, 772.1335,
                             781.8781, 791.6174, 801.3516, 811.0805, 820.8043, 830.5228, 840.2361, 849.9442, 859.6471,
                             869.3448, 879.0372, 888.7245, 898.4066, 908.0834, 917.7551, 927.4214, 937.0827, 946.7387,
                             956.3895, 966.0351, 975.6755, 985.3106, 994.9406, 1004.565, 1014.185, 1023.799, 1033.408,
                             1043.012, 1052.611, 1062.204, 1071.793, 1081.376, 1090.954, 1100.526, 1110.094, 1119.656,
                             1129.213, 1138.765, 1148.311, 1157.853, 1167.389, 1176.92, 1186.446, 1195.966, 1205.482,
                             1214.992, 1224.497, 1233.996, 1243.491, 1252.98, 1262.464, 1252.773, 1262.746, 1272.718,
                             1282.691, 1292.662, 1302.634, 1312.606, 1322.577, 1332.548, 1342.519, 1352.49, 1362.46,
                             1372.43, 1382.4, 1392.369, 1402.339, 1412.308, 1422.277, 1432.245, 1442.214, 1452.182,
                             1462.15, 1472.118, 1482.085, 1492.052, 1502.019, 1511.986, 1521.952, 1531.918, 1541.885,
                             1551.85, 1561.816, 1571.781, 1581.746, 1591.711, 1601.675, 1611.64, 1621.604, 1631.568,
                             1641.531, 1651.494, 1661.458, 1671.42, 1681.383, 1691.345, 1701.307, 1711.269, 1721.231,
                             1731.192, 1741.153, 1751.114, 1761.075, 1771.036, 1780.996, 1790.956, 1800.915, 1810.875,
                             1820.834, 1830.793, 1840.752, 1850.71, 1860.669, 1870.627, 1871.784, 1865.964, 1876.025,
                             1886.085, 1896.141, 1906.196, 1916.248, 1926.298, 1936.346, 1946.391, 1956.435, 1966.475,
                             1976.514, 1986.55, 1996.584, 2006.615, 2016.645, 2026.672, 2036.696, 2046.719, 2056.739,
                             2066.756, 2076.772, 2086.785, 2096.796, 2106.804, 2116.81, 2126.814, 2136.816, 2146.815,
                             2156.812, 2166.807, 2176.799, 2186.789, 2196.777, 2206.762, 2216.745, 2226.726, 2236.705,
                             2246.681, 2256.655, 2266.626, 2276.595, 2286.562, 2296.527, 2306.49, 2316.449, 2326.407,
                             2336.363, 2346.316, 2356.267, 2366.215, 2376.161, 2386.105, 2396.047, 2405.986, 2415.923,
                             2425.858, 2435.79, 2445.72, 2455.648, 2465.573, 2475.496, 2485.417, 2495.336]

    # disable_pca
    block_size = 32
    block_density = 0.8
    var_threshold_max = 0

#
if data_source == 'AV320241015t213359':  #
    data_label = 'AV320241015t213359'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))

    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Home\\Downloads\\AV320241015t213359_003_L1B_RDN_1\\")

    spectral_filename = "AV320241015t213359_003_L1B_RDN_f6524bfe_RDN.nc"

    coarse_factor = 4  # 4
    coarse_factor_band = 3  # 3

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = None

    # disable_pca
    block_size = 31  # was 32
    block_density = 0.6
    var_threshold_max = 0  # 0.1
    # pca changed to 5 from 3

#
if data_source == 'Landsat_agriculture':  #
    data_label = 'Landsat_agriculture'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))
    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Home\\PycharmProjects\\hsi\\Data\\Ccsds123_testdata\\Landsat\\Landsat_agriculture-u16be-6x1024x1024.raw\\")

    spectral_filename = "Landsat_agriculture-u16be-6x1024x1024.raw"
    signature_location_yx = (400, 50)
    coarse_factor = 1
    coarse_factor_band = 1

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None  # None  # p=9 >> 47957 # p=0 >> 155299
    plot_specific_band = 0  # int(128 / coarse_factor_band)

    provided_center_bands = [10, 20, 30, 40, 50, 60]

    # disable_pca
    block_size = 32
    block_density = 0.8
    var_threshold_max = 0.1

#
if data_source == 'ang20220814t180200':  #
    data_label = 'ang20220814t180200'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))

    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Home\\PycharmProjects\\hsi\\Data\\AVIRIS\\ang20220814t180200_rdn_v2aa2\\")

    spectral_filename = "ang20220814t180200_rdn_v2aa2_img"

    coarse_factor = 1
    coarse_factor_band = 1

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = None

    # disable_pca
    block_size = 32
    block_density = 0.6
    var_threshold_max = None

# C:4, B:2 14%
if data_source == 'ang20220625t204037':  #
    data_label = 'ang20220625t204037'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))

    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Home\\PycharmProjects\\hsi\\Data\\AvirisNG\\ang20220625t204037\\ang20220625t204037\\ang20220625t204037_rdn_v2aa1\\")

    spectral_filename = "ang20220625t204037_rdn_v2aa1_img"

    coarse_factor = 4
    coarse_factor_band = 2

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = None

    # disable_pca
    block_size = 32
    block_density = 0.5
    var_threshold_max = None

# C:4, B:2 18% # C:2, B:2 10%
if data_source == 'ang20220628t133527':  #
    data_label = 'ang20220628t133527'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))

    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Home\\PycharmProjects\\hsi\\Data\\AvirisNG\\ang20220628t133527\\ang20220628t133527_rdn_v2aa1\\")

    spectral_filename = "ang20220628t133527_rdn_v2aa1_img"

    coarse_factor = 2
    coarse_factor_band = 2

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
    plot_specific_band = None

    # disable_pca
    block_size = 32
    block_density = 0.5
    var_threshold_max = None
## NEED TO CHANGE PATH

if data_source == 'Hyperion_Cupriteflatfield':  #
    data_label = 'Hyperion_Cupriteflatfield'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))
    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Home\\Downloads\\Hyperion\\Hyperion_Cupriteflatfield_s16be-242x1024x256.raw\\")

    spectral_filename = "Hyperion_Cupriteflatfield_s16be-242x1024x256.raw"
    signature_location_yx = (400, 50)
    coarse_factor = 1
    coarse_factor_band = 1

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None  # None  # p=9 >> 47957 # p=0 >> 155299

    block_size = 32
    block_density = 0.8
    var_threshold_max = 0.1

    provided_center_bands = get_hyperion_wavelengths()

if data_source == 'casi_t0180f07':  #
    data_label = 'casi_t0180f07'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))
    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Home\\Downloads\\CASI\\casi_t0180f07-raw-u16be-72x2852x405.raw\\")

    spectral_filename = "casi_t0180f07-raw-u16be-72x2852x405.raw"
    signature_location_yx = (400, 50)
    coarse_factor = 1
    coarse_factor_band = 1

    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None  # None  # p=9 >> 47957 # p=0 >> 155299

    block_size = 32
    block_density = 0.8
    var_threshold_max = 0.1

    provided_center_bands = get_casi_wavelengths()

if data_source == 'hector':  #
    data_label = 'hector'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))
    datapath = Path(r"/home/ohadshapira1/hsi/Data/Hawaii/f180212t01p00r12rdn_e/")
    if setup == 'windows':
        datapath = Path(
            r"C:\\Users\\Home\\Downloads\\AV320230915t192834_L1B_RDN_main_d71e8b07\\")

    spectral_filename = "AV320230915t192834_L1B_RDN_main_d71e8b07_RDN_ORT"
    signature_location_yx = (400, 50)
    coarse_factor = 1
    coarse_factor_band = 1
    var_threshold_max = 0.4
    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None

if data_source == 'bouse':
    data_label = 'bouse'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))
    datapath = Path(r"/home/ohadshapira1/hsi/Data/AVIRIS/bouse/ang20220401t201318/ang20220401t201318_rdn_v2aa1/")
    if setup == 'windows':
        datapath = Path(
            r"G:\\My Drive\\University\\2nd\\HSI\\Data\\AVIRIS\\bouse\\ang20220401t201318\\ang20220401t201318_rdn_v2aa1\\")

    spectral_filename = "ang20220401t201318_rdn_v2aa1_img"
    signature_location_yx = (400, 50)
    coarse_factor = 4
    coarse_factor_band = 8
    threshold_max = 0.005
    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None
if data_source == 'ang20220625t204037_old':
    data_label = 'ang20220625t204037'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))
    datapath = Path(r"/home/ohadshapira1/hsi/Data/AVIRIS/bouse/ang20220401t201318/ang20220401t201318_rdn_v2aa1/")
    if setup == 'windows':
        datapath = Path(
            r"G:\\My Drive\\University\\2nd\\HSI\\Data\\aviris_ang\\y22\\ang20220625t204037\\ang20220625t204037\\ang20220625t204037_rdn_v2aa1\\")

    spectral_filename = "ang20220625t204037_rdn_v2aa1_img"
    signature_location_yx = (400, 50)
    coarse_factor = 4
    coarse_factor_band = 8
    threshold_max = 0.005
    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None

if data_source == 'ang20220628t132627_old':
    data_label = 'ang20220628t132627'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))
    datapath = Path(r"/home/ohadshapira1/hsi/Data/AVIRIS/bouse/ang20220401t201318/ang20220401t201318_rdn_v2aa1/")
    if setup == 'windows':
        datapath = Path(
            r"G:\\My Drive\\University\\2nd\\HSI\\Data\\aviris_ang\\y22\\ang20220628t132627\\ang20220628t132627\\ang20220628t132627_rdn_v2aa1\\")

    spectral_filename = "ang20220628t132627_rdn_v2aa1_img"
    signature_location_yx = (400, 50)
    coarse_factor = 4
    coarse_factor_band = 8
    threshold_max = 0.005
    roi_x = [0, 10000]
    roi_y = [0, 2000]
    roi_z = [0, 10000]
    predictor_max_value = None

if data_source == 'IndianPines':
    data_label = 'IndianPines'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))
    datapath = Path(r"/home/ohadshapira1/hsi/Data/IndianPines/")
    if setup == 'windows':
        datapath = Path(
            r"G:\\My Drive\\University\\2nd\\HSI\\Data\\AVIRIS\\IndianPines\\")

    spectral_filename = "19920612_AVIRIS_IndianPine_EW-line_R.tif"
    signature_location_yx = (400, 50)
    coarse_factor = 4
    coarse_factor_band = 3
    threshold_max = 0.2
    roi_x = [0, 10000]
    roi_y = [0, 10000]
    roi_z = [0, 10000]
    predictor_max_value = None

if data_source == 'bishop_airport':
    data_label = 'bishop_airport'
    logger.debug('Working on: {data_label}'.format(data_label=data_label))
    datapath = Path(r"/home/ohadshapira1/hsi/Data/AVIRIS/bishop_airport/AV320231023t173002_L2A_OE_main_98b13fff/")
    if setup == 'windows':
        datapath = Path(
            r"G:\\My Drive\\University\\2nd\\HSI\\Data\\AVIRIS\\bishop_airport\\AV320231023t173002_L2A_OE_main_98b13fff\\")

    spectral_filename = "AV320231023t173002_L2A_OE_main_98b13fff_RFL_ORT"
    signature_location_yx = (400, 50)
    block_size = 16
    block_density = 0.3
    coarse_factor = 4
    coarse_factor_band = 4
    var_threshold_max = 0.4
    roi_x = [300, 1200]
    roi_y = [400, 2200]
    roi_z = [0, 64]
    predictor_max_value = None

mail_subject = "HSI results - run {start_time}".format(start_time=start_time)

project_path = Path.cwd()
if setup == 'windows':
    project_path = Path.cwd()
logger.debug('project_path={project_path}'.format(project_path=project_path))
outputs_path = project_path.joinpath(
    'Outputs/{start_time}_{label}_{comments}'.format(start_time=start_time, label=data_label, comments=comments))
logger.debug('outputs_path={outputs_path}'.format(outputs_path=outputs_path))
try:
    Path(outputs_path).mkdir(parents=True, exist_ok=True)
    shutil.copy2('config.py', outputs_path)
except Exception as e:
    logger.error('failed to create output directory in {outputs_path}, error: {error}'.format(outputs_path=outputs_path,
                                                                                              error=e))
    # raise e
