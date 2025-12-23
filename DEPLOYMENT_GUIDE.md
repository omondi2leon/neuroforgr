# C++ Library Deployment Guide for Beginners 🚀

This guide will walk you through deploying your trained AI model to a microcontroller, step by step. **No programming experience required!**

---

## What You'll Need

Before starting, gather these items:

1. **A Computer** (Windows, Mac, or Linux)
2. **Your Exported Model** (the `ngn_model.h` file you downloaded)
3. **A Microcontroller Board** (recommended: ESP32 - costs about $5-10)
4. **A USB Cable** (to connect the board to your computer)

---

## Part 1: Understanding What You Have

### What is `ngn_model.h`?

Think of this file as a recipe for your AI. It contains:
- All the "knowledge" your AI learned during training
- Instructions for how to make predictions
- Everything needed to run on a tiny chip

**Important:** This file is completely self-contained. It doesn't need the internet or any other files to work!

---

## Part 2: Testing on Your Computer First

Before putting your AI on a microcontroller, let's make sure it works on your computer.

### Step 1: Install a C++ Compiler

**On Mac:**
1. Open Terminal (press `Cmd + Space`, type "Terminal", press Enter)
2. Type this command and press Enter:
   ```bash
   xcode-select --install
   ```
3. Click "Install" when a window pops up
4. Wait for it to finish (takes 5-10 minutes)

**On Windows:**
1. Download MinGW from: https://sourceforge.net/projects/mingw/
2. Run the installer
3. Select "mingw32-gcc-g++" in the installation manager
4. Click "Apply Changes"

**On Linux:**
```bash
sudo apt-get install g++
```

### Step 2: Create a Test Program

1. **Create a new folder** on your Desktop called `ai-test`
2. **Move your `ngn_model.h` file** into this folder
3. **Create a new text file** called `test.cpp` in the same folder

4. **Open `test.cpp`** with any text editor (Notepad, TextEdit, etc.)
5. **Copy and paste** this code:

```cpp
#include <iostream>
#include "ngn_model.h"

int main() {
    std::cout << "Testing your AI model...\n\n";
    
    // Step 1: Prepare some test data
    // (In real use, this would be sensor readings)
    float sensor_data[INPUT_LENGTH];
    for(int i = 0; i < INPUT_LENGTH; i++) {
        sensor_data[i] = 0.5f;  // Just using 0.5 for testing
    }
    
    // Step 2: Run the AI
    float predictions[NUM_CLASSES];
    ngn_inference(sensor_data, predictions);
    
    // Step 3: Show the results
    std::cout << "AI Predictions:\n";
    std::cout << "  Class 0: " << predictions[0] << "\n";
    std::cout << "  Class 1: " << predictions[1] << "\n";
    
    // Step 4: Determine which class won
    if(predictions[0] > predictions[1]) {
        std::cout << "\nResult: Class 0 (Confidence: " 
                  << (predictions[0] * 100) << "%)\n";
    } else {
        std::cout << "\nResult: Class 1 (Confidence: " 
                  << (predictions[1] * 100) << "%)\n";
    }
    
    std::cout << "\nSuccess! Your AI is working!\n";
    return 0;
}
```

6. **Save the file**

### Step 3: Compile and Run

**On Mac/Linux:**
1. Open Terminal
2. Navigate to your folder:
   ```bash
   cd ~/Desktop/ai-test
   ```
3. Compile the code:
   ```bash
   g++ test.cpp -o test -std=c++11
   ```
4. Run it:
   ```bash
   ./test
   ```

**On Windows:**
1. Open Command Prompt
2. Navigate to your folder:
   ```
   cd Desktop\ai-test
   ```
3. Compile:
   ```
   g++ test.cpp -o test.exe -std=c++11
   ```
4. Run:
   ```
   test.exe
   ```

**What You Should See:**
```
Testing your AI model...

AI Predictions:
  Class 0: 0.523
  Class 1: 0.477

Result: Class 0 (Confidence: 52.3%)

Success! Your AI is working!
```

✅ **If you see this, congratulations! Your AI works!**

---

## Part 3: Deploying to a Microcontroller

Now let's put your AI on a real chip!

### Option A: Using ESP32 (Easiest - Recommended for Beginners)

#### What You'll Need:
- ESP32 board ($5-10 on Amazon)
- USB cable (usually comes with the board)

#### Step 1: Install Arduino IDE

1. Go to: https://www.arduino.cc/en/software
2. Download Arduino IDE for your operating system
3. Install it (just click "Next" through the installer)
4. Open Arduino IDE

#### Step 2: Set Up ESP32 Support

1. In Arduino IDE, go to **File → Preferences**
2. Find "Additional Board Manager URLs"
3. Paste this URL:
   ```
   https://dl.espressif.com/dl/package_esp32_index.json
   ```
4. Click "OK"
5. Go to **Tools → Board → Boards Manager**
6. Search for "esp32"
7. Click "Install" on "esp32 by Espressif Systems"
8. Wait for it to finish

#### Step 3: Create Your Arduino Project

1. Click **File → New** (or press Ctrl+N / Cmd+N)
2. Delete everything in the window
3. Copy and paste this code:

```cpp
#include "ngn_model.h"

// This runs once when the board starts
void setup() {
  Serial.begin(115200);  // Start communication with computer
  delay(1000);  // Wait 1 second
  
  Serial.println("NeuroForgr AI - Running on ESP32!");
  Serial.println("================================");
}

// This runs over and over
void loop() {
  // Step 1: Collect sensor data
  // (For this example, we'll use random numbers)
  float sensor_data[INPUT_LENGTH];
  for(int i = 0; i < INPUT_LENGTH; i++) {
    sensor_data[i] = random(0, 100) / 100.0;  // Random 0.0 to 1.0
  }
  
  // Step 2: Run AI prediction
  float predictions[NUM_CLASSES];
  ngn_inference(sensor_data, predictions);
  
  // Step 3: Show results
  Serial.print("Prediction: ");
  if(predictions[0] > predictions[1]) {
    Serial.print("Class 0 (");
    Serial.print(predictions[0] * 100);
    Serial.println("%)");
  } else {
    Serial.print("Class 1 (");
    Serial.print(predictions[1] * 100);
    Serial.println("%)");
  }
  
  // Wait 2 seconds before next prediction
  delay(2000);
}
```

4. **Save your project**: File → Save As → Name it "MyAI"

#### Step 4: Add Your Model File

1. Go to **Sketch → Show Sketch Folder**
2. A folder will open
3. **Copy your `ngn_model.h` file** into this folder

#### Step 5: Upload to ESP32

1. **Connect your ESP32** to your computer with USB cable
2. In Arduino IDE:
   - Go to **Tools → Board** → Select "ESP32 Dev Module"
   - Go to **Tools → Port** → Select the port with your ESP32 (usually shows "USB" or "Serial")
3. Click the **Upload button** (→ arrow icon at the top)
4. Wait for "Done uploading" message

#### Step 6: See It Working!

1. Click the **Serial Monitor** button (magnifying glass icon, top right)
2. Set the speed to "115200" (bottom right dropdown)
3. You should see:
   ```
   NeuroForgr AI - Running on ESP32!
   ================================
   Prediction: Class 0 (67.3%)
   Prediction: Class 1 (52.1%)
   Prediction: Class 0 (78.9%)
   ...
   ```

🎉 **Congratulations! Your AI is now running on a $5 chip!**

---

## Part 4: Real-World Applications

Now that your AI is running, here's how to use it for real tasks:

### Example 1: Motion Detection

Replace the random data with actual sensor readings:

```cpp
void loop() {
  float sensor_data[INPUT_LENGTH];
  
  // Read from accelerometer (motion sensor)
  for(int i = 0; i < INPUT_LENGTH; i++) {
    sensor_data[i] = analogRead(A0) / 1023.0;  // Read sensor
    delayMicroseconds(100);  // Small delay between readings
  }
  
  float predictions[NUM_CLASSES];
  ngn_inference(sensor_data, predictions);
  
  // If AI detects motion (Class 1)
  if(predictions[1] > 0.8) {
    digitalWrite(LED_PIN, HIGH);  // Turn on LED
    Serial.println("Motion detected!");
  } else {
    digitalWrite(LED_PIN, LOW);   // Turn off LED
  }
  
  delay(100);
}
```

### Example 2: Sound Recognition

```cpp
void loop() {
  float sensor_data[INPUT_LENGTH];
  
  // Record audio samples
  for(int i = 0; i < INPUT_LENGTH; i++) {
    sensor_data[i] = analogRead(MIC_PIN) / 1023.0;
    delayMicroseconds(125);  // 8kHz sampling
  }
  
  float predictions[NUM_CLASSES];
  ngn_inference(sensor_data, predictions);
  
  // If AI hears the wake word (Class 1)
  if(predictions[1] > 0.9) {
    Serial.println("Wake word detected!");
    // Do something (turn on device, etc.)
  }
  
  delay(100);
}
```

---

## Troubleshooting

### "ngn_model.h: No such file"
- Make sure `ngn_model.h` is in the same folder as your code
- Check the filename is exactly `ngn_model.h` (not `ngn_model.h.txt`)

### "INPUT_LENGTH not defined"
- You forgot to include `ngn_model.h` at the top of your code
- Add: `#include "ngn_model.h"`

### Upload Failed / Port Not Found
- Make sure USB cable is connected
- Try a different USB port
- Install ESP32 drivers: https://www.silabs.com/developers/usb-to-uart-bridge-vcp-drivers

### Code is Too Big
- Your microcontroller might not have enough memory
- Try an ESP32 instead (has more memory)

### AI Gives Wrong Results
- Make sure your sensor data is normalized (values between 0 and 1)
- Check that you're reading the right sensor pin
- Verify your training data matched your real-world data

---

## Next Steps

### Learn More:
1. **Add more sensors**: Temperature, light, pressure, etc.
2. **Connect to WiFi**: Send predictions to your phone
3. **Add a display**: Show results on an OLED screen
4. **Battery power**: Make it portable

### Get Help:
- Arduino Forums: https://forum.arduino.cc/
- ESP32 Community: https://esp32.com/
- NeuroForgr Documentation: See `README.md`

---

## Summary

You've learned how to:
- ✅ Test your AI model on your computer
- ✅ Set up Arduino IDE for ESP32
- ✅ Upload your AI to a microcontroller
- ✅ See it running in real-time
- ✅ Adapt it for real sensors

**Your AI is now running on a chip smaller than a coin, with no internet required!** 🧠⚡

---

## Glossary (Terms Explained)

- **Microcontroller**: A tiny computer on a single chip (like ESP32)
- **Compiler**: Software that translates code into instructions the chip understands
- **Upload**: Sending your program to the microcontroller
- **Serial Monitor**: A window that shows messages from your microcontroller
- **Sensor**: A device that measures things (motion, sound, temperature, etc.)
- **Inference**: When the AI makes a prediction
- **Class**: A category the AI can recognize (like "motion" vs "no motion")
