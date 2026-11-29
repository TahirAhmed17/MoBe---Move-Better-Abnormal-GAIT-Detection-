// INT8 autoencoder inference with TensorFlow Lite Micro (espressif/esp-tflite-micro).
#include "emg_model.h"

#include <cmath>

#include "emg_model_data.h"    // g_emg_model: the Colab INT8 .tflite as a C array
#include "emg_model_params.h"  // Colab scales / zero points / threshold
#include "emg_pipeline.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"  // location in esp-tflite-micro 1.4.x

namespace {
const char *TAG = "EMG_MODEL";
// The model needs only a few KB; 16 KB leaves room. Actual use is logged at start-up.
constexpr size_t kArenaSize = 16 * 1024;
alignas(16) uint8_t g_arena[kArenaSize];
tflite::MicroInterpreter *g_interp = nullptr;
TfLiteTensor *g_in = nullptr;
TfLiteTensor *g_out = nullptr;
float g_in_scale = 0, g_out_scale = 0;
int g_in_zp = 0, g_out_zp = 0;
}  // namespace

extern "C" bool emg_model_init(emg_model_info_t *info) {
  *info = emg_model_info_t{};
  info->model_bytes = g_emg_model_len;
  info->arena_size = kArenaSize;

  const tflite::Model *model = tflite::GetModel(g_emg_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    ESP_LOGE(TAG, "model schema %lu != supported %d", (unsigned long)model->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }
  // Exactly the ops listed in deployment_spec.json: CONV_2D, FULLY_CONNECTED, RESHAPE, TRANSPOSE_CONV.
  static tflite::MicroMutableOpResolver<4> resolver;
  if (resolver.AddConv2D() != kTfLiteOk || resolver.AddTransposeConv() != kTfLiteOk ||
      resolver.AddFullyConnected() != kTfLiteOk || resolver.AddReshape() != kTfLiteOk) {
    ESP_LOGE(TAG, "failed to register ops");
    return false;
  }
  static tflite::MicroInterpreter interpreter(model, resolver, g_arena, kArenaSize);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    ESP_LOGE(TAG, "AllocateTensors failed (arena %u bytes)", (unsigned)kArenaSize);
    return false;
  }
  g_interp = &interpreter;
  g_in = interpreter.input(0);
  g_out = interpreter.output(0);
  info->arena_used = interpreter.arena_used_bytes();

  info->in_int8 = g_in->type == kTfLiteInt8;
  info->out_int8 = g_out->type == kTfLiteInt8;
  info->in_ndims = g_in->dims->size;
  info->out_ndims = g_out->dims->size;
  for (int i = 0; i < g_in->dims->size && i < 4; i++) info->in_dims[i] = g_in->dims->data[i];
  for (int i = 0; i < g_out->dims->size && i < 4; i++) info->out_dims[i] = g_out->dims->data[i];
  g_in_scale = info->in_scale = g_in->params.scale;
  g_in_zp = info->in_zero_point = g_in->params.zero_point;
  g_out_scale = info->out_scale = g_out->params.scale;
  g_out_zp = info->out_zero_point = g_out->params.zero_point;

  bool shape_ok = info->in_ndims == 3 && info->in_dims[0] == 1 && info->in_dims[1] == EMG_WINDOW &&
                  info->in_dims[2] == 3 && info->out_ndims == 3 && info->out_dims[0] == 1 &&
                  info->out_dims[1] == EMG_WINDOW && info->out_dims[2] == 3;
  info->quant_matches_header = std::fabs(g_in_scale - EMG_IN_SCALE) < 1e-8f && g_in_zp == EMG_IN_ZERO_POINT &&
                               std::fabs(g_out_scale - EMG_OUT_SCALE) < 1e-8f && g_out_zp == EMG_OUT_ZERO_POINT;
  if (!info->in_int8 || !info->out_int8 || !shape_ok) {
    ESP_LOGE(TAG, "unexpected tensor type/shape");
    return false;
  }
  if (!info->quant_matches_header) {
    // Refuse to run a model whose quantisation does not belong to emg_model_params.h:
    // that would mean model and threshold come from different trainings.
    ESP_LOGE(TAG, "model quantisation does not match emg_model_params.h - mixed model versions?");
    return false;
  }
  return true;
}

extern "C" bool emg_model_run(const float *x, float *mse, uint32_t *elapsed_us) {
  if (!g_interp) return false;
  int64_t t0 = esp_timer_get_time();
  emg_quantize(x, EMG_PIPE_VALUES, g_in_scale, g_in_zp, g_in->data.int8);
  if (g_interp->Invoke() != kTfLiteOk) return false;
  *mse = emg_mse(x, g_out->data.int8, EMG_PIPE_VALUES, g_out_scale, g_out_zp);
  if (elapsed_us) *elapsed_us = (uint32_t)(esp_timer_get_time() - t0);
  return true;
}
