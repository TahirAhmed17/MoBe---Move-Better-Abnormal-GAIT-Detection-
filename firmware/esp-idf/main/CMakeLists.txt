idf_component_register(SRCS main.c src/gap.c src/gatt.c src/led_strip_encoder.c src/neopixel.c
                            src/emg_pipeline.c src/emg_model.cc
                       PRIV_REQUIRES bt nvs_flash esp_driver_gpio esp_adc esp_pm esp_driver_rmt esp_timer
                       INCLUDE_DIRS "./include")
