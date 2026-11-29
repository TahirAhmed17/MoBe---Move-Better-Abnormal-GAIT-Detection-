// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.
//
// Copyright (c) 2025 Upside Down Labs
// Author: Mahesh Tupe (tupemahesh@upsidedownlabs.tech)
//
// At Upside Down Labs, we create open-source DIY neuroscience hardware and
// software. Our mission is to make neuroscience affordable and accessible for
// everyone. By supporting us with your purchase, you help spread innovation and
// open science. Thank you for being part of this journey with us!
//
// ---------------------------------------------------------------------------
// EMG gait anomaly detection (TinyML) additions - see CHANGELOG_EMG.md.
// The ESP32-C6 acquires 3 EMG channels at 500 Hz, computes MAV, calibrates,
// normalises, runs the INT8 autoencoder locally and shows NORMAL (green) /
// ANOMALY (red) on the NeoPixels. Experimental, not a clinical device.
// ---------------------------------------------------------------------------
#include <math.h>
#include "common.h"
#include "driver/gpio.h"
#include "esp_adc/adc_continuous.h"
#include "esp_heap_caps.h"
#include "esp_pm.h"
#include "esp_timer.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "gap.h"
#include "gatt.h"
#include "hal/adc_types.h"
#include "hal/gpio_types.h"
#include "neopixel.h"
#include "soc/soc_caps.h"
#include <stdint.h>
#include <inttypes.h>

#include "emg_model.h"
#include "emg_model_params.h"  // Colab run 2026-11-25: filter, calibration, window, quantisation, threshold
#include "emg_pipeline.h"
#include "emg_test_windows.h"

#define SAMPLING_RATE 500
#define PACKET_LEN 25
#define NUM_CHANNELS 4 // 3 BioAmp channels, 1 Battery channel

#define SAMPLE_SIZE ((NUM_CHANNELS - 1) * 2 + 1)
// should be less than 256 - 3 (for ble)
#define PACKET_SIZE (PACKET_LEN * SAMPLE_SIZE)

#define CONV_FRAME_SIZE (NUM_CHANNELS * PACKET_LEN * SOC_ADC_DIGI_RESULT_BYTES)
#define MAX_STORE_BUF_SIZE (CONV_FRAME_SIZE * 10)

#define DEBUG // To disable light sleep & enable debug statements
#ifdef DEBUG
#define DEBUG_PIN_1 22
#define DEBUG_PIN_2 23
#endif

// #define SECONDARY_CH // To use adc channel 3-5, default is 0-2
#ifdef SECONDARY_CH
uint8_t channels[NUM_CHANNELS] = {3, 4, 5, 6};
#else
uint8_t channels[NUM_CHANNELS] = {0, 1, 2, 6};
#endif

/* To Do: add config function which checks max value given by adc and
 * replace 3329 (max output of adc).
 */
// Trying to map adc output to 12bit range
#define MAP(X) ((X) * 4095 / 3329)

// ---------------- EMG TinyML configuration ----------------
#if SAMPLING_RATE != 500
#error "The model was prepared for 500 Hz raw sampling (EMG_DEVICE_FS_HZ); re-derive the filter/MAV before changing it"
#endif
#define EMG_SETTLE_MAV_SAMPLES 16     // ~1 s ignored at start: high-pass filter start-up transient
#define EMG_MIN_CAL_MEAN 1e-3f        // calibration mean (ADC counts) below this = dead channel
#define EMG_LOG_MAV 1                 // 1: print every MAV sample as "MAV,..." (16 lines/s)
#define EMG_RAW_CAPTURE_SAMPLES 1240  // raw samples (= 40 MAV blocks) captured at boot for the C-vs-Python check; 0 = off
#define EMG_STATS_PERIOD_US 5000000   // ADC/MAV rate statistics every 5 s
#define EMG_LED_BRIGHTNESS 10
#define EMG_STATUS_PIXELS 5           // pixels 0..4 show the status; pixel 5 stays the low-battery indicator
#define EMG_MAV_QUEUE_LEN 128         // ~8 s of MAV samples

const char *TAG = "NPG-IDF";

/* Library function declarations */
void ble_store_config_init(void);

/* Private function declarations */
static void on_stack_reset(int reason);
static void on_stack_sync(void);
static void nimble_host_config_init(void);
static void nimble_host_task(void *param);

// ---------------- shared state ----------------
typedef struct {
  float mav[EMG_PIPE_CHANNELS];
  uint32_t index;  // running MAV sample number
} mav_msg_t;

static QueueHandle_t mav_queue;
static SemaphoreHandle_t led_mutex;  // set_pixel() shares one pixel buffer -> serialise callers

// statistics (written by the ADC task / ISR, read for the periodic report)
static volatile uint32_t stat_pool_overflows = 0;
static uint32_t stat_frames = 0, stat_read_errors = 0, stat_order_errors = 0;
static uint32_t stat_samples = 0, stat_mav = 0, stat_queue_drops = 0;
static uint32_t stat_max_frame_us = 0;
static float stat_last_battery_v = 0;

// boot capture of raw samples + the MAV values computed from them (C vs Python check)
#if EMG_RAW_CAPTURE_SAMPLES > 0
static uint16_t capture_raw[EMG_RAW_CAPTURE_SAMPLES][EMG_PIPE_CHANNELS];
static float capture_mav[EMG_RAW_CAPTURE_SAMPLES / EMG_MAV_BLOCK][EMG_PIPE_CHANNELS];
static volatile int capture_n = 0, capture_mav_n = 0;
static volatile bool capture_done = false;
#endif

static void led_set_all(color_t color, uint8_t brightness) {
  xSemaphoreTake(led_mutex, portMAX_DELAY);
  for (int i = 0; i < EMG_STATUS_PIXELS; i++) set_pixel(i, color, brightness);
  xSemaphoreGive(led_mutex);
}

static void led_set_one(uint8_t pixel, color_t color, uint8_t brightness) {
  xSemaphoreTake(led_mutex, portMAX_DELAY);
  set_pixel(pixel, color, brightness);
  xSemaphoreGive(led_mutex);
}

static TaskHandle_t adc_conv_task_handle;
static bool IRAM_ATTR conv_done_cb(adc_continuous_handle_t handle,
                                   const adc_continuous_evt_data_t *edata,
                                   void *user_data) {
  BaseType_t mustYield = pdFALSE;
  // Notify that ADC continuous driver has done enough number of conversions
  vTaskNotifyGiveFromISR(adc_conv_task_handle, &mustYield);

  return (mustYield == pdTRUE);
}

static bool IRAM_ATTR pool_ovf_cb(adc_continuous_handle_t handle,
                                  const adc_continuous_evt_data_t *edata,
                                  void *user_data) {
  // The driver's internal pool was full: conversion results were lost.
  stat_pool_overflows++;
  return false;
}

adc_continuous_handle_t adc_handle = NULL;

static void on_stack_reset(int reason) {
  /* On reset, print reset reason to console */
  ESP_LOGI(TAG, "nimble stack reset, reset reason: %d", reason);
}

static void on_stack_sync(void) {
  /* On stack sync, do advertising initialization */
  adv_init();
}

static void nimble_host_config_init(void) {
  /* Set host callbacks */
  ble_hs_cfg.reset_cb = on_stack_reset;
  ble_hs_cfg.sync_cb = on_stack_sync;
  ble_hs_cfg.gatts_register_cb = gatt_svr_register_cb;
  ble_hs_cfg.store_status_cb = ble_store_util_status_rr;

  /* Store host configuration */
  ble_store_config_init();
}

static void nimble_host_task(void *param) {
  /* Task entry log */
  ESP_LOGI(TAG, "nimble host task has been started!");
  /* This function won't return until nimble_port_stop() is executed */
  nimble_port_run();
  /* Clean up at exit */
  vTaskDelete(NULL);
}

void continuous_adc_init() {
  adc_digi_pattern_config_t pattern[NUM_CHANNELS] = {0};
  adc_continuous_handle_cfg_t handle_conf = {
      .max_store_buf_size = MAX_STORE_BUF_SIZE,
      .conv_frame_size = CONV_FRAME_SIZE,
  };

  for (int i = 0; i < NUM_CHANNELS; i++) {
    pattern[i].atten = ADC_ATTEN_DB_12;
    pattern[i].bit_width = ADC_BITWIDTH_12;
    pattern[i].channel = channels[i];
    pattern[i].unit = ADC_UNIT_1;
  }
  adc_continuous_config_t adc_conf = {
      .adc_pattern = pattern,
      .pattern_num = NUM_CHANNELS,
      .conv_mode = ADC_CONV_SINGLE_UNIT_1,

      /* should be less than SOC_ADC_SAMPLE_FREQ_THRES_HIGH
       * and more than SOC_ADC_SAMPLE_FREQ_THRES_LOW
       * refer "soc/soc_caps.h"
       */
      .sample_freq_hz = SAMPLING_RATE * NUM_CHANNELS,
      .format = ADC_DIGI_OUTPUT_FORMAT_TYPE2,
  };
  ESP_ERROR_CHECK(adc_continuous_new_handle(&handle_conf, &adc_handle));
  ESP_ERROR_CHECK(adc_continuous_config(adc_handle, &adc_conf));
  adc_continuous_evt_cbs_t cbs = {
      .on_conv_done = conv_done_cb,
      .on_pool_ovf = pool_ovf_cb,
  };
  ESP_ERROR_CHECK(
      adc_continuous_register_event_callbacks(adc_handle, &cbs, NULL));
}

typedef struct {
  float voltage;
  uint8_t percent;
} batt_point_t;

static const batt_point_t batt_table[] = {
    {3.27, 0},  {3.61, 5},  {3.69, 10}, {3.71, 15}, {3.73, 20}, {3.75, 25},
    {3.77, 30}, {3.79, 35}, {3.80, 40}, {3.82, 45}, {3.84, 50}, {3.85, 55},
    {3.87, 60}, {3.91, 65}, {3.95, 70}, {3.98, 75}, {4.02, 80}, {4.08, 85},
    {4.11, 90}, {4.15, 95}, {4.20, 100}};

const uint8_t batt_table_len = sizeof(batt_table) / sizeof(batt_table[0]);

void battery_check(int battery_reading) {
  float voltage = (battery_reading / 4095.0) * 3.3 - 0.14;
  // (the per-frame "vol bat" debug log was moved into the 5 s statistics report)
  stat_last_battery_v = voltage;
  uint8_t percent = 0;
  if (voltage < batt_table[0].voltage) {
    percent = batt_table[0].percent;
  } else if (voltage > batt_table[batt_table_len - 1].voltage) {
    percent = batt_table[batt_table_len - 1].percent;
  } else {
    for (int i = 0; i < batt_table_len - 1; i++) {
      float v1 = batt_table[i].voltage;
      float v2 = batt_table[i + 1].voltage;

      if (voltage >= v1 && voltage <= v2) {
        uint8_t p1 = batt_table[i].percent;
        uint8_t p2 = batt_table[i + 1].percent;

        /* Linear interpolation */
        percent = (uint8_t)(p1 + (voltage - v1) * (p2 - p1) / (v2 - v1));
        break;
      }
    }
  }
  if (percent < 5) {
    // To Do: change to heartbeat
    led_set_one(5, RED, 10);
    nimble_port_stop(); // stop ble
    adc_continuous_stop(adc_handle);
    ESP_LOGE("NPG-IDF", "Low Battery, please charge device before use");
  }
}

static void print_stats(int64_t elapsed_us) {
  static uint32_t last_samples = 0, last_mav = 0;
  float secs = elapsed_us / 1e6f;
  ESP_LOGI("STATS",
           "ADC %.2f samples/s per channel (target %d) | MAV %.3f/s (target %.3f) | frames %" PRIu32
           " | read errors %" PRIu32 " | channel-order errors %" PRIu32 " | pool overflows %" PRIu32
           " | MAV queue drops %" PRIu32 " | max frame time %" PRIu32 " us | battery %.2f V",
           (stat_samples - last_samples) / secs, SAMPLING_RATE, (stat_mav - last_mav) / secs,
           (double)EMG_MAV_FS_HZ, stat_frames, stat_read_errors, stat_order_errors, stat_pool_overflows,
           stat_queue_drops, stat_max_frame_us, stat_last_battery_v);
  last_samples = stat_samples;
  last_mav = stat_mav;
}

static void adc_conv_task(void *arg) {
    esp_err_t ret = ESP_OK;
    uint32_t size_ret = 0;

    uint8_t result[CONV_FRAME_SIZE] = {0};
    uint16_t adc_reading = 0;

    uint8_t chords_packet[PACKET_LEN][SAMPLE_SIZE];
    uint8_t counter = 0;
    int battery_reading = 0;

    // EMG pipeline: exact Colab filter coefficients (emg_model_params.h), 31-sample MAV.
    const emg_biquad_coeffs_t hp = {EMG_HP_B[0], EMG_HP_B[1], EMG_HP_B[2], EMG_HP_A[1], EMG_HP_A[2]};
    static emg_mav_t mav_state;
    emg_mav_init(&mav_state, &hp, EMG_MAV_BLOCK);
    uint32_t mav_index = 0;

    // Store the task handle before starting ADC.
    adc_conv_task_handle = xTaskGetCurrentTaskHandle();

    continuous_adc_init();
    ESP_ERROR_CHECK(adc_continuous_start(adc_handle));
    int64_t stats_t0 = esp_timer_get_time();

    // Continuously acquire ADC frames without waiting for BLE START.
    while (1) {

        // Wait until the ADC callback signals that a frame is ready.
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);

        // Drain every complete frame that is waiting (a notification may stand for several frames).
        while (1) {
#ifdef DEBUG
        gpio_set_level(DEBUG_PIN_1, 1);
#endif
        int64_t frame_t0 = esp_timer_get_time();
        ret = adc_continuous_read(adc_handle, result, CONV_FRAME_SIZE, &size_ret, 0);
        if (ret == ESP_ERR_TIMEOUT) {
#ifdef DEBUG
            gpio_set_level(DEBUG_PIN_1, 0);
#endif
            break;  // nothing more to read
        }

        if (ret == ESP_OK && size_ret == CONV_FRAME_SIZE) {
            stat_frames++;
            battery_reading = 0;

            // Process all samples in the frame.
            for (int j = 0; j < PACKET_LEN; j++) {

                chords_packet[j][0] = counter++;
                float raw[EMG_PIPE_CHANNELS];
                bool sample_ok = true;

                // Read the three EMG channels and battery channel.
                for (int i = 0; i < NUM_CHANNELS; i++) {
                    adc_digi_output_data_t *parsed_data =
                        (void *)&result[(i + j * NUM_CHANNELS) * SOC_ADC_DIGI_RESULT_BYTES];

                    // Every result carries its channel number: check the frame is aligned.
                    // (ESP32-C6 type2 has data:12 / channel:4 and no unit field; only ADC1 is used.)
                    if (parsed_data->type2.channel != channels[i]) {
                        sample_ok = false;
                    }

                    if (i < 3) {
                        // EMG pipeline uses the raw 12-bit reading (scale cancels in calibration).
                        raw[i] = (float)parsed_data->type2.data;
                        // BLE packet keeps the original Chords format (mapped raw values).
                        adc_reading = MAP(parsed_data->type2.data);
                        chords_packet[j][1 + i * 2] = (adc_reading >> 8) & 0xFF;
                        chords_packet[j][2 + i * 2] = adc_reading & 0xFF;
                    } else {
                        // Battery processing remains unchanged
                        adc_reading = MAP(parsed_data->type2.data * 2);
                        battery_reading += adc_reading;
                    }
                }

                if (!sample_ok) {
                    stat_order_errors++;
                    continue;  // never feed a mis-assigned sample into the filter/MAV
                }
                stat_samples++;

#if EMG_RAW_CAPTURE_SAMPLES > 0
                if (capture_n < EMG_RAW_CAPTURE_SAMPLES) {
                    for (int ch = 0; ch < EMG_PIPE_CHANNELS; ch++) capture_raw[capture_n][ch] = (uint16_t)raw[ch];
                    capture_n++;
                }
#endif
                float mav[EMG_PIPE_CHANNELS];
                if (emg_mav_push(&mav_state, raw, mav)) {
                    stat_mav++;
#if EMG_RAW_CAPTURE_SAMPLES > 0
                    if (!capture_done && capture_mav_n < EMG_RAW_CAPTURE_SAMPLES / EMG_MAV_BLOCK) {
                        for (int ch = 0; ch < EMG_PIPE_CHANNELS; ch++) capture_mav[capture_mav_n][ch] = mav[ch];
                        if (++capture_mav_n == EMG_RAW_CAPTURE_SAMPLES / EMG_MAV_BLOCK) capture_done = true;
                    }
#endif
                    mav_msg_t msg = {.index = mav_index++};
                    memcpy(msg.mav, mav, sizeof(mav));
                    if (xQueueSend(mav_queue, &msg, 0) != pdTRUE) stat_queue_drops++;
                }
            }

            // Check battery level.
            battery_reading /= PACKET_LEN;
            battery_check(battery_reading);

            // Original behaviour: stream the frame to the Chords app over BLE after "START".
            if (streaming) {
                struct os_mbuf *om = ble_hs_mbuf_from_flat((void *)chords_packet, PACKET_SIZE);
                if (om) {
                    int rc = ble_gatts_notify_custom(conn_handle, data_char_handle, om);
                    if (rc != 0) ESP_LOGE(TAG, "Notification failed, rc=%d", rc);
                }
            }
        } else {
            stat_read_errors++;
            ESP_LOGE("ADC", "ADC read failed: ret=%d, size_ret=%" PRIu32, (int)ret, size_ret);
        }

        uint32_t frame_us = (uint32_t)(esp_timer_get_time() - frame_t0);
        if (frame_us > stat_max_frame_us) stat_max_frame_us = frame_us;
#ifdef DEBUG
        gpio_set_level(DEBUG_PIN_1, 0);
#endif
        }

        int64_t now = esp_timer_get_time();
        if (now - stats_t0 >= EMG_STATS_PERIOD_US) {
            print_stats(now - stats_t0);
            stats_t0 = now;
        }
    }
}

// ---------------- EMG inference task ----------------
static void run_self_test(void) {
  int pass = 0;
  for (int i = 0; i < EMG_N_TEST_WINDOWS; i++) {
    const emg_test_window_t *tw = &g_emg_test_windows[i];
    float mse = -1;
    uint32_t us = 0;
    bool ok = emg_model_run(tw->x, &mse, &us);
    bool anomaly = mse > EMG_THRESHOLD;
    float diff = fabsf(mse - tw->expected_mse);
    // tolerance: INT8 kernels may round a few values differently between platforms
    bool p = ok && diff < 2e-3f && anomaly == (bool)tw->expected_anomaly;
    pass += p;
    ESP_LOGI("SELFTEST", "%s window %d (%s): device MSE %.6f | Python %.6f | diff %.1e | %s (expected %s) | %" PRIu32 " us",
             p ? "PASS" : "FAIL", i, tw->label, mse, tw->expected_mse, diff, anomaly ? "ANOMALY" : "NORMAL",
             tw->expected_anomaly ? "ANOMALY" : "NORMAL", us);
  }
  ESP_LOGI("SELFTEST", "%d/%d model self-test windows passed", pass, EMG_N_TEST_WINDOWS);
}

#if EMG_RAW_CAPTURE_SAMPLES > 0
static void print_capture(void) {
  // One block of text the host script tools/compare_capture.py turns into a C-vs-Python report.
  printf("CAPTURE_BEGIN,%d,%d\n", EMG_RAW_CAPTURE_SAMPLES, capture_mav_n);
  for (int i = 0; i < EMG_RAW_CAPTURE_SAMPLES; i++) {
    printf("R,%u,%u,%u\n", capture_raw[i][0], capture_raw[i][1], capture_raw[i][2]);
    if (i % 40 == 39) vTaskDelay(1);  // let IDLE run (task watchdog) while printing
  }
  for (int i = 0; i < capture_mav_n; i++) {
    printf("M,%.6f,%.6f,%.6f\n", capture_mav[i][0], capture_mav[i][1], capture_mav[i][2]);
  }
  printf("CAPTURE_END\n");
}
#endif

static void emg_ml_task(void *arg) {
  emg_model_info_t info;
  bool model_ok = emg_model_init(&info);
  ESP_LOGI("EMG_MODEL", "model %u bytes | arena used %u of %u bytes | input int8=%d [%d,%d,%d] scale %.9f zp %d | "
           "output int8=%d [%d,%d,%d] scale %.9f zp %d | matches emg_model_params.h: %s",
           (unsigned)info.model_bytes, (unsigned)info.arena_used, (unsigned)info.arena_size, info.in_int8,
           info.in_dims[0], info.in_dims[1], info.in_dims[2], info.in_scale, info.in_zero_point, info.out_int8,
           info.out_dims[0], info.out_dims[1], info.out_dims[2], info.out_scale, info.out_zero_point,
           info.quant_matches_header ? "yes" : "NO");
  if (!model_ok) {
    ESP_LOGE("EMG_MODEL", "model initialisation FAILED - no classification will be shown");
    led_set_all(MAGENTA, EMG_LED_BRIGHTNESS);
    vTaskDelete(NULL);
    return;
  }
  ESP_LOGI("EMG_MODEL", "threshold %.6f (INT8 model, Colab run) | window %d x 3, step %d | calibration %d MAV samples "
           "(%.1f s at %.3f MAV/s) after %d settle samples",
           (double)EMG_THRESHOLD, EMG_WINDOW, EMG_STEP, EMG_CAL_SAMPLES, EMG_CAL_SAMPLES / (double)EMG_MAV_FS_HZ,
           (double)EMG_MAV_FS_HZ, EMG_SETTLE_MAV_SAMPLES);
  run_self_test();
  ESP_LOGI("EMG_ML", "free heap %u bytes, min ever %u bytes", (unsigned)esp_get_free_heap_size(),
           (unsigned)esp_get_minimum_free_heap_size());

  emg_cal_t cal;
  emg_cal_init(&cal, EMG_SETTLE_MAV_SAMPLES, EMG_CAL_SAMPLES, EMG_MIN_CAL_MEAN);
  emg_window_t win;
  emg_window_init(&win, EMG_STEP);
  int last_led = -1;  // 0 normal, 1 anomaly
  uint32_t n_inf = 0, n_anom = 0;
#if EMG_RAW_CAPTURE_SAMPLES > 0
  bool capture_printed = false;
#endif
  ESP_LOGI("CAL", "Calibration starts after ~1 s: WALK NORMALLY for %.0f s (LEDs blue)", (double)EMG_CAL_SECONDS);

  while (1) {
    mav_msg_t msg;
    if (xQueueReceive(mav_queue, &msg, portMAX_DELAY) != pdTRUE) continue;
#if EMG_RAW_CAPTURE_SAMPLES > 0
    if (!capture_printed && capture_done) {
      print_capture();
      capture_printed = true;
    }
#endif
#if EMG_LOG_MAV
    printf("MAV,%" PRIu32 ",%.3f,%.3f,%.3f\n", msg.index, msg.mav[0], msg.mav[1], msg.mav[2]);
#endif
    if (!cal.done) {
      emg_cal_status_t st = emg_cal_push(&cal, msg.mav);
      if (st == EMG_CAL_COLLECTING && cal.count % 32 == 0) {
        ESP_LOGI("CAL", "calibrating: %d / %d samples (%.0f%%)", cal.count, cal.needed, 100.0 * cal.count / cal.needed);
      } else if (st == EMG_CAL_FAILED) {
        ESP_LOGE("CAL", "calibration FAILED: channel %d mean is invalid (no signal?) - check electrodes; restarting",
                 cal.failed_channel + 1);
        led_set_all(YELLOW, EMG_LED_BRIGHTNESS);
      } else if (st == EMG_CAL_DONE) {
        ESP_LOGI("CAL", "calibration DONE: mean MAV CH1(R-TA) %.3f | CH2(R-GM) %.3f | CH3(L-TA) %.3f (ADC counts)",
                 cal.mean[0], cal.mean[1], cal.mean[2]);
        led_set_all(BLUE, EMG_LED_BRIGHTNESS);  // stays blue until the first window is classified
      }
      continue;  // no inference before calibration is complete
    }

    float x[EMG_PIPE_CHANNELS];
    emg_normalise(msg.mav, cal.mean, EMG_RATIO_MIN, EMG_RATIO_MAX, x);
    if (!emg_window_push(&win, x)) continue;

    float window[EMG_PIPE_VALUES];
    emg_window_copy(&win, window);
    float mse = 0;
    uint32_t us = 0;
    if (!emg_model_run(window, &mse, &us)) {
      ESP_LOGE("INF", "inference FAILED");
      led_set_all(MAGENTA, EMG_LED_BRIGHTNESS);
      last_led = -1;
      continue;
    }
    bool anomaly = mse > EMG_THRESHOLD;
    n_inf++;
    n_anom += anomaly;
    ESP_LOGI("INF", "#%" PRIu32 " MSE %.4f | threshold %.6f | %s | %" PRIu32 " us | anomalies so far %" PRIu32 "/%" PRIu32,
             n_inf, mse, (double)EMG_THRESHOLD, anomaly ? "ANOMALY" : "NORMAL", us, n_anom, n_inf);
    if ((int)anomaly != last_led) {
      led_set_all(anomaly ? RED : GREEN, EMG_LED_BRIGHTNESS);
      last_led = anomaly;
    }
  }
}

void app_main(void) {
  led_mutex = xSemaphoreCreateMutex();
  mav_queue = xQueueCreate(EMG_MAV_QUEUE_LEN, sizeof(mav_msg_t));
  neopixel_init();
  led_set_all(BLUE, EMG_LED_BRIGHTNESS);  // starting / calibrating (never red at start-up)
  /*
   * NVS flash initialization
   * Dependency of BLE stack to store configurations
   */
#ifdef DEBUG
  esp_log_level_set("*", ESP_LOG_DEBUG);
#else
  esp_log_level_set("*", ESP_LOG_ERROR);
#endif
  int rc = 0;
  esp_err_t ret = nvs_flash_init();
  if (ret == ESP_ERR_NVS_NO_FREE_PAGES ||
      ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
    ESP_ERROR_CHECK(nvs_flash_erase());
    ret = nvs_flash_init();
  }

  esp_pm_config_t pm_config = {.max_freq_mhz = 160,
                               .min_freq_mhz = 40,
#ifndef DEBUG
#if CONFIG_FREERTOS_USE_TICKLESS_IDLE
                               .light_sleep_enable = true
#endif
#endif
  };
  (void)pm_config;
  // Disabled by the previous developer: returns ESP_ERR_NOT_SUPPORTED because
  // CONFIG_PM_ENABLE is off in this ESP-IDF 5.3.1 sdkconfig.
  //ESP_ERROR_CHECK(esp_pm_configure(&pm_config));

  if (ret != ESP_OK) {
    ESP_LOGE(TAG, "failed to initialize nvs flash, error code: %d ", ret);
    return;
  }
#ifdef DEBUG
  gpio_config_t gpio_conf = {.pin_bit_mask =
                                 (1ULL << DEBUG_PIN_1) | (1ULL << DEBUG_PIN_2),
                             .mode = GPIO_MODE_OUTPUT,
                             .pull_down_en = GPIO_PULLDOWN_DISABLE,
                             .pull_up_en = GPIO_PULLUP_DISABLE};
  gpio_config(&gpio_conf);
#endif

  /* NimBLE stack initialization */
  ret = nimble_port_init();
  if (ret != ESP_OK) {
    ESP_LOGE(TAG, "failed to initialize nimble stack, error code: %d ", ret);
    return;
  }

#if CONFIG_BT_NIMBLE_GAP_SERVICE
  /* GAP service initialization */
  rc = gap_init();
  if (rc != 0) {
    ESP_LOGE(TAG, "failed to initialize GAP service, error code: %d", rc);
    return;
  }
#endif

  /* GATT server initialization */
  rc = gatt_svc_init();
  if (rc != 0) {
    ESP_LOGE(TAG, "failed to initialize GATT server, error code: %d", rc);
    return;
  }

  /* NimBLE host configuration initialization */
  nimble_host_config_init();

  /* Start NimBLE host task thread and return */
  xTaskCreate(nimble_host_task, "NimBLE Host", 4 * 1024, NULL, 5, NULL);

  // Inference task first (lower priority than acquisition), then the ADC task.
  xTaskCreate(emg_ml_task, "emg_ml_task", 8 * 1024, NULL, 4, NULL);
  xTaskCreate(adc_conv_task, "adc_conv_task", 4 * 1024, NULL, 5, NULL);
}
