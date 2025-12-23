Product Requirements Document (PRD): NeuroForgr

**Product Name:** NeuroForgr (Edge AI Optimization Platform)
**Version:** 1.0
**Status:** Draft
**Date:** December 23, 2025
**Based on:** NeuroGlialNet (NGN) Architecture (<0.1 MB params, Reaction-Diffusion Dynamics)

---

## 1. Executive Summary
**NeuroForge** is a web-based SaaS platform that enables embedded systems engineers to train, compress, and deploy **NeuroGlialNet (NGN)** models onto ultra-low-power microcontrollers (MCUs).

Unlike traditional Edge AI tools (like Edge Impulse or TensorFlow Lite Micro) that strip-down large models to fit small chips, NeuroForge builds models that are **native to the edge**. By utilizing the biological "Astrocyte" architecture from the NGN paper, we offer models that are:
1.  **Tiny:** <100KB footprint (fits on $1 chips).
2.  **Noise-Resilient:** Uses reaction-diffusion dynamics to filter environmental noise naturally.
3.  **Context-Aware:** Maintains temporal memory without heavy LSTM/Transformer overhead.

## 2. Problem Statement
*   **The Gap:** Current AI models are too heavy for cheap microcontrollers (Arduino, ESP32, Cortex M0). Compressing them results in significant accuracy loss.
*   **The Noise Issue:** Sensors in the real world are noisy. Traditional lightweight models jitter constantly, leading to false alarms in industrial and consumer applications.
*   **The Skill Barrier:** Embedded engineers know C/C++ and hardware, but they rarely understand hyperparameter tuning for neural networks.

## 3. Target Audience
1.  **Primary:** Embedded Firmware Engineers (IoT, Industrial Automation, Wearables).
2.  **Secondary:** Hardware Startups (Smart Toys, AgriTech, Security).
3.  **Tertiary:** DIY/Maker Community (Arduino/Raspberry Pi enthusiasts).

## 4. User Stories
*   **As an Industrial Engineer,** I want to detect motor vibrations on a factory floor, but I need the AI to ignore the background hum of the facility so I don't get false alarms.
*   **As a Wearable Tech Developer,** I need a voice command model that fits on a chip with only 256KB of RAM, so I can keep costs under $5 per unit.
*   **As a Security System Designer,** I want my camera to ignore wind blowing through trees (background noise) and only trigger when a person enters the frame, saving bandwidth.

## 5. Functional Requirements

### 5.1 Data Ingestion & Pre-processing
*   **FR-01:** System must accept upload of time-series data (CSV, JSON) and Audio (WAV).
*   **FR-02:** System must provide an "Astrocyte Calibration" tool—analyzing the uploaded data to automatically estimate "background noise" levels (determining the diffusion coefficient $D$ mentioned in the paper).
*   **FR-03:** Auto-augmentation: The system should artificially inject noise into training data to ensure the NGN model learns to use its glial layers effectively.

### 5.2 Model Configuration (The "Glial Studio")
*   **FR-04:** **Memory Slider:** Instead of complex params, provide a simple slider: *“How long should the device remember an event?”* (Maps to the decay rate $\beta$ and diffusion parameters).
    *   *Setting: "Instant" (Neurons dominant)*
    *   *Setting: "Lingering" (Astrocytes dominant)*
*   **FR-05:** **Stability Toggle:** An option to enforce the "Stability-by-design" constraints (clamping values to [0.7, 1.3] as per paper Section 3.6) to prevent mathematical explosions on hardware.

### 5.3 Training & Visualization
*   **FR-06:** Server-side training of the 17,000-parameter NGN model.
*   **FR-07:** **Live Reaction View:** A real-time graph showing the training process. Uniquely, it must show two lines:
    *   *Line A (Neurons):* The raw, noisy fast signal.
    *   *Line B (Astrocytes):* The slow, smoothed "calcium wave" signal.
    *   *Why?* To prove to the user that the noise cancellation is working.

### 5.4 Export & Deployment
*   **FR-08:** One-click compilation to C++ Header libraries (`model.h`).
*   **FR-09:** The output code must be **dependency-free C++11**. No external libraries (like TensorFlow Lite) required.
*   **FR-10:** Target Presets:
    *   Generic C++
    *   Arduino Library format
    *   Espressif (ESP-IDF) component
    *   STM32 CubeMX compatible

## 6. Technical Architecture

### 6.1 The "Astrocyte" Engine (Backend)
*   **Core:** PyTorch-based implementation of the NGN paper.
*   **Innovation:** A custom loss function generator that balances `L_class` (accuracy) and `L_smooth` (astrocyte stability) automatically based on user data volatility.
*   **Compiler:** A Python-to-C transpiler that converts the trained PyTorch weights and the Reaction-Diffusion PDE equations into static C arrays and `for` loops.

### 6.2 The Frontend
*   **Framework:** React or Vue.js.
*   **Visualization:** WebGL (Three.js) to visualize the "Calcium Waves" on a 2D grid, making the abstract math look like a biological heatmap.

## 7. UX Flow (The "Happy Path")

1.  **Upload:** User drags and drops a folder of "Normal Machinery Sounds" and "Broken Machinery Sounds."
2.  **Analyze:** System scans data. *Popup: "Your data is very noisy. We recommend setting Astrocyte Diffusion to 'High'. Apply?"*
3.  **Train:** User clicks "NeuroForge It." A progress bar fills. A graph shows the model learning to ignore the background hum.
4.  **Verify:** User plays a test sound. The visualizer shows the "Neuron" firing only when the specific "Broken" sound occurs.
5.  **Deploy:** User selects "ESP32" and clicks "Download Library."
6.  **Code:** User gets a zip file. Inside is a C++ file with a function `bool is_machine_broken(float* audio_buffer);`.

## 8. Success Metrics (KPIs)
1.  **Model Size:** 100% of generated models must be <150KB.
2.  **False Positive Reduction:** Generated models must demonstrate a 30% reduction in false positives compared to a standard CNN of the same size on noisy datasets.
3.  **Time-to-Deploy:** A new user should be able to go from CSV upload to downloaded C++ code in under 10 minutes.

## 9. Roadmap

*   **Phase 1 (MVP):** Support for 1D sensor data (Vibration, Temperature, simple Current monitoring).
*   **Phase 2 (Audio):** Support for Mel-spectrogram conversion for voice/sound classification (as detailed in the paper).
*   **Phase 3 (Vision):** Support for low-res (64x64) image sensors using the Multi-Scale Cortical Processing described in Section 3.1.

## 10. Risks & Mitigation
*   **Risk:** Users might find the concept of "Astrocytes" confusing.
    *   *Mitigation:* Abstract the biology. In the UI, call it "Context Layer" or "Noise Stabilizer" rather than "Astrocyte Calcium Dynamics."
*   **Risk:** The Reaction-Diffusion math is computationally heavy for *very* old chips (8-bit).
    *   *Mitigation:* The compiler will restrict support to 32-bit chips (ARM Cortex M0+) minimum, which covers 95% of the modern IoT market.