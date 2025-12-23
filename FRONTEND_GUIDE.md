# NeuroForgr UI - Simple Guide 🎨

**What you're looking at:** A tool that helps tiny computer chips "learn" to recognize patterns, inspired by how your brain works.

---

## The Main Screen

When you open NeuroForgr, you'll see two main areas:

### Left Side: The Control Panel 🎛️

This is where you tell the AI how to behave.

#### 1. **Astrocyte Memory Slider** (β)
*Think of this like adjusting how long your AI "remembers" what it just saw.*

- **Slide LEFT (toward "Instant/Neuron")**: 
  - The AI reacts quickly to every little change
  - Like a jumpy guard dog that barks at every sound
  - Good for: Detecting sudden events (like a door slam)

- **Slide RIGHT (toward "Lingering/Glial")**:
  - The AI smooths things out, ignores quick blips
  - Like a wise old dog that only barks at real threats
  - Good for: Filtering out noise (like ignoring wind rattling a window)

**Real-world example:** Imagine you're monitoring a factory machine. The machine vibrates normally, but when it's breaking, it vibrates differently. If you set the slider too far left, the AI freaks out at every normal vibration. Too far right, and it might miss the problem. The sweet spot? Around 0.95.

#### 2. **Stability Constraint Toggle**
*This is like a safety limiter on a car engine.*

- **ON (Blue)**: Keeps the math from going crazy. Always leave this ON unless you know what you're doing.
- **OFF (Red)**: Removes safety limits. The AI might produce nonsense. Don't use this.

**Why it exists:** The biological brain simulation can sometimes produce extreme numbers. This keeps everything in check.

#### 3. **Start Calibration Button**
*Starts the training process.*

When you click this, the AI begins learning from your data. You'll see the graph on the right start moving.

#### 4. **Export C++ Library Button** (Green)
*Downloads the trained AI as code you can put on a microchip.*

After training, click this to get a file called `ngn_model.h`. This file contains your AI, ready to run on a $1 chip with no internet needed.

---

### Right Side: The Live Reaction View 📊

This graph shows you what's happening inside the AI in real-time.

#### The Two Lines:

**🟣 Magenta Line (Neuron - Fast/Noisy)**
- This is the "raw" signal - what the AI sees directly
- It's jumpy and chaotic, like static on a radio
- Represents the fast-reacting "neuron" part of the brain

**🔵 Cyan Line (Astrocyte - Ca²⁺ Wave)**
- This is the "smoothed" signal - what the AI actually uses to make decisions
- It's calm and flowing, like a gentle wave
- Represents the slow, stabilizing "astrocyte" part of the brain

#### What You're Watching:

The magic happens when you see the **cyan line staying smooth** even when the **magenta line is jumping around**. This means your AI has learned to ignore noise and focus on the real pattern.

**Example:** 
- Magenta line: A microphone picking up someone talking + wind + traffic
- Cyan line: Just the voice, with background noise filtered out

---

## How Your Brain Inspired This

### The Science (Simplified)

Your brain has two types of cells working together:

1. **Neurons** (the famous ones): Fast, reactive, send electrical signals
2. **Astrocytes** (the helpers): Slow, stabilizing, use calcium waves to modulate neurons

Traditional AI only copies neurons. NeuroForgr copies BOTH, which is why it's so good at handling noisy real-world data.

### Why This Matters for Tiny Chips

Most AI models are huge (100+ MB) and need powerful computers. By copying how the brain efficiently processes information, NeuroForgr creates models that are:

- **Tiny**: <100 KB (smaller than a photo)
- **Smart**: Naturally filters noise
- **Cheap**: Runs on $1 chips
- **Fast**: Makes decisions in milliseconds

---

## Common Use Cases

### 1. **Factory Machine Monitoring**
- **Problem**: Detect when a motor is about to fail
- **Slider Setting**: High (0.95+) - ignore normal vibrations
- **What you see**: Cyan line stays flat during normal operation, spikes when there's a problem

### 2. **Voice Commands on Toys**
- **Problem**: Recognize "start" vs "stop" in a noisy room
- **Slider Setting**: Medium (0.90) - filter background noise but stay responsive
- **What you see**: Cyan line shows clear patterns for each word

### 3. **Security Camera Motion**
- **Problem**: Detect people, ignore trees swaying
- **Slider Setting**: High (0.97) - ignore constant small movements
- **What you see**: Cyan line only moves when a person walks by

---

## Quick Start Workflow

1. **Adjust the Memory Slider** based on how noisy your data is
2. **Keep Stability ON**
3. **Click "Start Calibration"**
4. **Watch the graph** - cyan should be smoother than magenta
5. **Click "Export C++ Library"** when done
6. **Copy the downloaded file to your microcontroller project**

That's it! You now have AI running on a chip smaller than your fingernail. 🧠✨

---

## Troubleshooting

**Q: Both lines look identical**
- Your Memory slider is too low. Slide it right.

**Q: The cyan line is completely flat**
- Your Memory slider is too high. Slide it left a bit.

**Q: The graph is going crazy**
- Turn Stability ON (it should be blue)

**Q: Nothing happens when I click Start**
- Make sure the backend server is running (see main README.md)

---

**Remember:** You're not just training an AI. You're teaching a tiny digital brain to think like yours does - filtering noise, focusing on what matters, and making smart decisions in milliseconds. 🚀
