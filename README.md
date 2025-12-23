# NeuroForgr 🧠⚡

**Train ultra-lightweight AI models with brain-inspired astrocyte dynamics and deploy them to microcontrollers.**

NeuroForgr is a complete platform for creating AI models that run on edge devices like ESP32, Arduino, and STM32. Using the NeuroGlialNet architecture, you can train models that are <100KB and run inference in 5-10ms on a $2 chip.

---

## ✨ Features

### 🎨 Modern Web Interface
- **Training Data Tab**: Upload datasets, learn data collection, and format guides
- **Training Studio**: Real-time visualization of astrocyte dynamics during training
- **Deployment Guide**: Step-by-step instructions for deploying to hardware
- **Premium Design**: Organic shapes, smooth animations, fully accessible

### 📊 Dataset Management
- **CSV Upload**: Drag-and-drop dataset upload with validation
- **Real-time Feedback**: Instant validation and statistics
- **Collection Guides**: Learn how to collect sensor data for motion, sound, and vibration
- **Format Helper**: Python scripts and Excel templates included

### 🚀 Training & Export
- **Live Visualization**: Watch neural and astrocyte signals in real-time
- **Configurable Parameters**: Adjust memory (β) and stability constraints
- **One-Click Export**: Download C++ header file ready for deployment
- **WebSocket Streaming**: Real-time training updates

### 🔧 Hardware Deployment
- **Ultra-Lightweight**: <100KB model size, ~17K parameters
- **Fast Inference**: 5-10ms on ESP32 (240 MHz)
- **Multiple Platforms**: Arduino, ESP32, STM32, Raspberry Pi Pico
- **Zero Dependencies**: Pure C++11, no external libraries

---

## 🚀 Quick Start

### Prerequisites
- **Backend**: Python 3.8+, PyTorch
- **Frontend**: Node.js 16+, npm
- **Deployment**: C++ compiler (g++, Arduino IDE, or ESP-IDF)

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd "neuro forgr"
```

2. **Install backend dependencies**
```bash
pip install -r backend/requirements.txt
```

3. **Install frontend dependencies**
```bash
cd frontend
npm install
cd ..
```

### Running the Application

1. **Start the backend** (Terminal 1)
```bash
uvicorn backend.api.main:app --reload
```

2. **Start the frontend** (Terminal 2)
```bash
cd frontend
npm run dev
```

3. **Open your browser**
```
http://localhost:5173
```

---

## 📖 Usage Guide

### 1. Prepare Training Data

**Option A: Upload Your Own Dataset**
1. Go to the **Training Data** tab
2. Navigate to **3. Upload Dataset**
3. Upload a CSV file with:
   - 128 sensor values per row (normalized 0-1)
   - 1 label column (0 or 1)
   - At least 10 samples (200+ recommended)

**Option B: Use Synthetic Data**
- Skip upload to use built-in synthetic dataset for testing

**Learn Data Collection:**
- **Tab 1: Collect Data** - Guides for motion, sound, and vibration sensors
- **Tab 2: Format Guide** - Python scripts and CSV formatting help

### 2. Train Your Model

1. Go to **Training Studio** tab
2. Configure parameters:
   - **Astrocyte Memory (β)**: 0.5-0.99 (default: 0.95)
     - Lower = quick reactions
     - Higher = noise filtering
   - **Stability Constraint**: ON (recommended)
3. Click **Start Calibration**
4. Watch real-time visualization:
   - **Magenta line**: Raw neural signal (noisy)
   - **Cyan line**: Astrocyte calcium wave (smooth)

### 3. Export for Deployment

1. Click **Export C++ Library**
2. Download `ngn_model.h` file
3. Go to **Deployment Guide** tab for platform-specific instructions

### 4. Deploy to Hardware

**Quick Test (Computer):**
```bash
g++ test.cpp -o test -std=c++11
./test
```

**ESP32 (Arduino IDE):**
1. Install Arduino IDE
2. Add ESP32 board support
3. Copy `ngn_model.h` to sketch folder
4. Upload and run

**See full deployment guide in the app's Deployment Guide tab!**

---

## 🏗️ Architecture

### NeuroGlialNet Model
- **Input**: 128-value 1D time series
- **Backbone**: 1D CNN for feature extraction
- **Astrocyte Layers**: 3-layer reaction-diffusion system
- **Output**: Binary classification (2 classes)
- **Size**: <100KB, ~17K parameters

### Technology Stack

**Backend:**
- FastAPI - REST API + WebSocket
- PyTorch - Model training
- Pandas/NumPy - Data processing
- Custom C++ transpiler

**Frontend:**
- React + Vite - Modern UI framework
- Recharts - Real-time visualization
- Lucide Icons - Beautiful icons
- CSS Variables - Design system

**Deployment:**
- Pure C++11 - No dependencies
- Header-only - Single file deployment
- Optimized - Fast inference on MCUs

---

## 📁 Project Structure

```
neuro forgr/
├── backend/
│   ├── api/
│   │   └── main.py              # FastAPI server + endpoints
│   ├── engine/
│   │   ├── models/
│   │   │   └── ngn_1d.py        # NeuroGlialNet model
│   │   └── training/
│   │       └── trainer.py       # Training logic
│   └── compiler/
│       └── transpiler.py        # C++ code generator
├── frontend/
│   └── src/
│       ├── App.jsx              # Main UI (3 tabs)
│       └── index.css            # Design system
├── datasets/                    # Uploaded datasets (auto-created)
├── firmware/
│   ├── example_usage.cpp        # Deployment example
│   └── README.md                # Firmware guide
├── DATASET_GUIDE.md             # Data collection & formatting
├── DEPLOYMENT_GUIDE.md          # Hardware deployment guide
├── FRONTEND_GUIDE.md            # UI explanation
├── neuroglialnet.md             # Architecture paper
├── PRD.md                       # Product requirements
└── README.md                    # This file
```

---

## 🎯 Use Cases

### Motion Detection
- Accelerometer-based activity recognition
- Gesture detection
- Fall detection for elderly care

### Sound Recognition
- Voice command detection ("start", "stop")
- Keyword spotting
- Anomaly detection in machinery

### Vibration Monitoring
- Predictive maintenance in factories
- Bearing failure detection
- Machine health monitoring

---

## 🔬 Technical Details

### Model Performance

| Platform | Clock Speed | Inference Time | Memory |
|----------|-------------|----------------|--------|
| ESP32 | 240 MHz | ~5-10 ms | 64 KB RAM |
| STM32F4 | 168 MHz | ~10-20 ms | 64 KB RAM |
| Arduino Mega | 16 MHz | ~100-200 ms | 8 KB RAM |

### Dataset Requirements

- **Format**: CSV (no headers)
- **Columns**: 129 (128 features + 1 label)
- **Values**: Normalized 0-1
- **Labels**: Binary (0 or 1)
- **Samples**: Minimum 10, recommended 200+ per class
- **Balance**: Equal samples per class

### API Endpoints

- `POST /api/upload-dataset` - Upload and validate CSV
- `WS /api/ws/train` - Real-time training stream
- `GET /api/export` - Download C++ model

---

## 📚 Documentation

- **[DATASET_GUIDE.md](DATASET_GUIDE.md)** - How to collect and format data
- **[DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md)** - Deploy to microcontrollers
- **[FRONTEND_GUIDE.md](FRONTEND_GUIDE.md)** - UI walkthrough
- **[firmware/README.md](firmware/README.md)** - Firmware integration
- **[neuroglialnet.md](neuroglialnet.md)** - Architecture research paper

---

## 🎨 Design System

- **Colors**: Beige (#E6E1D6), Yellow (#FBEF78), Green (#98E8BA), Purple (#E8D1FA)
- **Typography**: DM Sans (body), fluid sizing with clamp()
- **Shapes**: 30px border radius (cards), 12px (buttons)
- **Spacing**: 8px base scale (--space-1 to --space-8)
- **Accessibility**: ARIA labels, semantic HTML, keyboard navigation

---

## 🛠️ Development

### Running Tests
```bash
# Backend verification
python backend/compiler/test_transpiler.py

# Dry run training
python backend/dry_run.py
```

### Building for Production
```bash
# Frontend build
cd frontend
npm run build
```

---

## 🤝 Contributing

This is a research project demonstrating the NeuroGlialNet architecture. Contributions are welcome!

### Areas for Enhancement
- Multi-class classification (>2 classes)
- 2D data support (images)
- Audio preprocessing pipeline
- Model compression techniques
- Additional hardware platforms

---

## 📄 License

See LICENSE file for details.

---

## 👥 Authors

**NeuroGlialNet Architecture**
- Wendy Frezah (research@spairally.com)

**NeuroForgr Platform**
- Built with ❤️ for edge AI deployment

---

## 🙏 Acknowledgments

- PyTorch team for the deep learning framework
- FastAPI for the excellent web framework
- React team for the UI library
- ESP32 community for hardware support

---

## 📞 Support

For questions or issues:
1. Check the in-app **Deployment Guide** tab
2. Review documentation in the `docs/` folder
3. See example code in `firmware/example_usage.cpp`

---

**NeuroForgr: From sensor data to deployed AI in minutes, not months.** 🚀
