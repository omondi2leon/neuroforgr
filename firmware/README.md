# Firmware Examples

This directory contains example code for deploying NeuroGlialNet models on embedded systems.

## Prerequisites

Before you can compile these examples, you need to:

1. **Train and Export a Model**
   - Start the NeuroForgr application (see main README.md)
   - Train a model using the Glial Studio UI
   - Click "Export C++ Library" to download `ngn_model.h`
   - Place `ngn_model.h` in this directory

2. **Install a C++ Compiler**
   - Generic: `g++` or `clang++`
   - Arduino: `arduino-cli`
   - ESP32: ESP-IDF toolchain
   - STM32: ARM GCC toolchain

## Files

- **`example_usage.cpp`**: Complete example showing how to use the exported model
- **`ngn_model.h`**: (Generated) Your exported model - not included in repo

## Quick Test

Once you have `ngn_model.h`:

```bash
g++ -o demo example_usage.cpp -std=c++11
./demo
```

## Platform-Specific Notes

### Arduino
The exported model uses static buffers and should work on most Arduino boards with sufficient RAM (recommend 32KB+, e.g., Arduino Mega, ESP32).

### ESP32
Perfect fit - plenty of RAM and processing power. Can run inference at high frequency.

### STM32 (Cortex-M4)
Recommended for production deployments. The model's <100KB size fits easily in flash.

## Memory Requirements

- **Flash**: ~100KB (model weights)
- **RAM**: ~50KB (inference buffers)
- **Stack**: ~4KB

## Performance

Typical inference time on different platforms:
- ESP32 (240MHz): ~5-10ms
- STM32F4 (168MHz): ~10-20ms
- Arduino Mega (16MHz): ~100-200ms
