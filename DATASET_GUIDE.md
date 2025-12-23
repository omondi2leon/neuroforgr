# Adding Your Own Dataset to NeuroForgr 📊

This guide explains how to train NeuroForgr with your own real-world data instead of synthetic examples.

---

## Understanding the Data Format

NeuroForgr expects **1D time-series data** in a specific format:

### Input Requirements:
- **Format**: CSV file
- **Columns**: `data,label`
- **Data**: 128 consecutive sensor readings (one row per sample)
- **Label**: 0 or 1 (for binary classification)

### Example CSV Structure:
```csv
data,label
0.5,0.3,0.7,0.2,...(128 values total),0
0.1,0.9,0.4,0.6,...(128 values total),1
0.3,0.2,0.8,0.5,...(128 values total),0
```

---

## Step 1: Collect Your Data

### Example: Motion Detection

If you're building a motion detector:

1. **Collect "No Motion" samples** (Label 0):
   - Record accelerometer data while device is still
   - Take 128 readings at regular intervals (e.g., every 10ms)
   - Save as one row in CSV

2. **Collect "Motion" samples** (Label 1):
   - Record accelerometer data during movement
   - Take 128 readings at regular intervals
   - Save as one row in CSV

### Example: Sound Recognition

For voice commands ("start" vs "stop"):

1. **Record "Start" command** (Label 0):
   - Record microphone for ~1 second
   - Sample at 8kHz → 128 samples
   - Normalize to 0-1 range

2. **Record "Stop" command** (Label 1):
   - Same process
   - 128 samples, normalized

---

## Step 2: Format Your Data

### Option A: Using Python (Recommended)

Create a script to convert your raw sensor data:

```python
import numpy as np
import pandas as pd

# Example: Converting accelerometer readings
def create_dataset(motion_files, no_motion_files):
    data = []
    labels = []
    
    # Process "no motion" files
    for file in no_motion_files:
        readings = np.loadtxt(file)  # Load your sensor data
        
        # Normalize to 0-1
        readings = (readings - readings.min()) / (readings.max() - readings.min())
        
        # Take 128 samples (or resample if different length)
        if len(readings) > 128:
            readings = readings[:128]
        elif len(readings) < 128:
            readings = np.pad(readings, (0, 128 - len(readings)))
        
        data.append(readings)
        labels.append(0)
    
    # Process "motion" files
    for file in motion_files:
        readings = np.loadtxt(file)
        readings = (readings - readings.min()) / (readings.max() - readings.min())
        
        if len(readings) > 128:
            readings = readings[:128]
        elif len(readings) < 128:
            readings = np.pad(readings, (0, 128 - len(readings)))
        
        data.append(readings)
        labels.append(1)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    df['label'] = labels
    
    # Save to CSV
    df.to_csv('my_dataset.csv', index=False)
    print(f"Dataset created: {len(data)} samples")

# Usage
no_motion = ['still_1.txt', 'still_2.txt', 'still_3.txt']
motion = ['moving_1.txt', 'moving_2.txt', 'moving_3.txt']
create_dataset(motion, no_motion)
```

### Option B: Using Excel

1. Open Excel/Google Sheets
2. Create columns: `col_0`, `col_1`, ... `col_127`, `label`
3. Each row = one sample (128 values + label)
4. Save as CSV

---

## Step 3: Upload to NeuroForgr

### Current Method (Manual):

1. **Place your CSV** in the project directory:
   ```
   /neuro forgr/datasets/my_dataset.csv
   ```

2. **Update the backend** to use your data:
   
   Edit `backend/api/main.py`:
   ```python
   import pandas as pd
   
   def training_worker(config, msg_queue):
       # Load your custom dataset
       df = pd.read_csv('datasets/my_dataset.csv')
       
       # Separate features and labels
       X = df.iloc[:, :-1].values  # All columns except last
       y = df.iloc[:, -1].values   # Last column (labels)
       
       # Convert to PyTorch tensors
       x_tensor = torch.FloatTensor(X).unsqueeze(1)  # Add channel dim
       y_tensor = torch.LongTensor(y)
       
       # Create DataLoader
       dataset = TensorDataset(x_tensor, y_tensor)
       dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
       
       # Continue with training...
   ```

3. **Restart the backend** to load new data

### Future Enhancement (File Upload UI):

We'll add a file upload button in the UI soon! For now, use the manual method above.

---

## Step 4: Best Practices

### Data Collection Tips:

1. **Collect Enough Samples**:
   - Minimum: 50 samples per class
   - Recommended: 200+ samples per class
   - More data = better accuracy

2. **Balance Your Classes**:
   - Equal number of samples for each label
   - Example: 100 "motion" + 100 "no motion"

3. **Vary Your Conditions**:
   - Different speeds (for motion)
   - Different volumes (for sound)
   - Different environments

4. **Normalize Consistently**:
   - Always scale to 0-1 range
   - Use same normalization for training and deployment

### Data Quality Checklist:

- ✅ All samples are exactly 128 values
- ✅ Values are between 0 and 1
- ✅ Labels are 0 or 1 (not strings)
- ✅ No missing values (NaN)
- ✅ Classes are balanced
- ✅ CSV has no header row with column names (or remove it)

---

## Example Datasets

### Motion Detection (Accelerometer)

```csv
0.51,0.49,0.52,0.48,...,0  # Still
0.89,0.12,0.95,0.08,...,1  # Moving
0.50,0.51,0.49,0.50,...,0  # Still
0.76,0.34,0.88,0.21,...,1  # Moving
```

### Sound Classification (Microphone)

```csv
0.1,0.2,0.8,0.9,0.7,...,0  # "Start" command
0.3,0.1,0.2,0.1,0.3,...,1  # "Stop" command
0.2,0.3,0.9,0.8,0.6,...,0  # "Start" command
0.4,0.2,0.1,0.2,0.4,...,1  # "Stop" command
```

### Vibration Monitoring (Industrial)

```csv
0.5,0.5,0.5,0.5,0.5,...,0  # Normal operation
0.8,0.3,0.9,0.2,0.7,...,1  # Faulty bearing
0.5,0.5,0.5,0.5,0.5,...,0  # Normal operation
0.7,0.4,0.8,0.3,0.6,...,1  # Faulty bearing
```

---

## Troubleshooting

### "ValueError: Expected 128 values, got X"
- **Problem**: Your samples aren't exactly 128 values
- **Solution**: Pad short samples or truncate long ones

### "Model accuracy is poor"
- **Problem**: Not enough data or poor quality
- **Solutions**:
  - Collect more samples (aim for 200+ per class)
  - Check data normalization
  - Ensure labels are correct
  - Verify sensor is working properly

### "Training crashes"
- **Problem**: Data format issues
- **Solutions**:
  - Check for NaN values
  - Verify all values are numeric
  - Ensure CSV is properly formatted

---

## Quick Start Template

Here's a complete Python script to get you started:

```python
import numpy as np
import pandas as pd
from scipy import signal

def collect_and_format_data():
    """
    Template for collecting and formatting your sensor data
    """
    all_samples = []
    all_labels = []
    
    # TODO: Replace this with your actual sensor reading code
    # Example: Reading from Arduino serial port, file, etc.
    
    # Simulate collecting 10 samples of each class
    for i in range(10):
        # Class 0 samples (e.g., "no motion")
        sample_0 = np.random.rand(128)  # Replace with actual sensor read
        all_samples.append(sample_0)
        all_labels.append(0)
        
        # Class 1 samples (e.g., "motion detected")
        sample_1 = np.random.rand(128)  # Replace with actual sensor read
        all_samples.append(sample_1)
        all_labels.append(1)
    
    # Create DataFrame
    df = pd.DataFrame(all_samples)
    df['label'] = all_labels
    
    # Save
    df.to_csv('my_dataset.csv', index=False, header=False)
    print(f"✅ Created dataset with {len(all_samples)} samples")
    print(f"   Class 0: {sum(1 for l in all_labels if l == 0)} samples")
    print(f"   Class 1: {sum(1 for l in all_labels if l == 1)} samples")

if __name__ == "__main__":
    collect_and_format_data()
```

---

## Next Steps

1. ✅ Collect your sensor data
2. ✅ Format as CSV (128 values + label per row)
3. ✅ Place in `datasets/` folder
4. ✅ Update `backend/api/main.py` to load your CSV
5. ✅ Train your model
6. ✅ Export and deploy!

**Need help?** Check the `backend/dry_run.py` file for a complete example of loading and training with data.
