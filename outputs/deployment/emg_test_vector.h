// One real test window (quantised) and its expected INT8-model error, for firmware self-test
#pragma once
#include <cstdint>
const int8_t g_test_window[96] = {7, 22, -27, 13, 21, -22, 20, -4, -19, 4, -16, -13, -5, -13, -7, 1, 16, 4, 12, 4, 26, 36, -37, 24, 35, -9, 5, -3, 11, 2, -30, 4, 3, -24, 6, 17, -29, 33, 13, -21, 39, -16, -15, 30, -5, -24, 14, 5, -29, -29, 11, -20, -47, 5, 1, 1, -16, 16, 20, -22, 21, 0, -22, 15, -28, -12, -3, 13, 9, -4, 23, 9, 3, 27, 5, 11, 16, 47, 29, -29, 71, 44, -11, 54, 28, 6, 9, -11, 12, 2, -20, 7, 10, -28, 24, 13};
const float g_test_expected_error = 0.134786f;
