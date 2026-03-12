# OPTICS Plus: Predictive Human Activity Aware Optical Link Prototype

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Optical Communication](https://img.shields.io/badge/Research-Optical%20Communication-orange.svg)](https://github.com/topics/optical-communication)

<p align="center">
  <img src="results/prototype_demo.png" alt="Prototype demonstration" width="900">
</p>

<p align="center">
  <img src="results/comparison_bar_chart.png" alt="Baseline versus adaptive comparison" width="700">
</p>

<p align="center">
  <img src="results/confusion_matrix.png" alt="Confusion matrix" width="700">
</p>

## 🔎 Overview

OPTICS Plus is a research-inspired Python prototype that explores predictive adaptation in optical wireless communication systems. The project studies how optical signal behavior can be used not only for communication, but also for sensing human-caused disturbances that affect link quality.

This prototype is inspired by the paper **"OPTICS: Human Activity Aware Integrated Optical Wireless Communication and Sensing"** and presents a software-based extension that focuses on **predictive link state awareness**. Instead of waiting for severe degradation, the system attempts to detect upcoming disturbances early and adjust communication behavior in advance.

### Key Features
- 🎯 **Predictive Link State Classification**: Machine learning-based prediction of optical link conditions
- 📡 **Adaptive Communication Modes**: Dynamic adjustment of transmission parameters based on predictions
- 📊 **Comprehensive Evaluation**: Performance comparison between baseline and adaptive approaches
- 🎨 **Rich Visualizations**: Real-time plotting of signal behavior, predictions, and performance metrics
- 🔬 **Research-Grade Implementation**: Clean, documented code suitable for academic research

## 🚀 Motivation

Optical wireless communication can provide high bandwidth and low interference, but it is very sensitive to physical changes in the environment. Human motion near the optical path can weaken the received signal and reduce communication reliability.

This project explores a simple but meaningful idea:

1. **Sensing Integration**: Treat optical signal changes as useful sensing information
2. **Pattern Learning**: Learn link states from historical signal patterns  
3. **Predictive Adaptation**: Adjust transmission behavior based on predicted conditions
4. **Performance Evaluation**: Compare fixed communication with adaptive communication

The result is a compact prototype that demonstrates how communication and sensing can work together in a shared optical channel.

## 🎯 Project Goal

The main goal of this prototype is to simulate an optical link where human-related disturbances affect signal quality, then use machine learning to predict the current link state and adapt communication settings accordingly.

**Research Question**: *Can predicted optical link states improve communication reliability under dynamic disturbances?*

## 🏗️ System Architecture

The prototype implements a complete pipeline from signal simulation to performance evaluation:

```text
┌─────────────────────┐    ┌──────────────────┐    ┌─────────────────────┐
│  Synthetic Optical  │───▶│   Feature        │───▶│  Machine Learning   │
│  Signal Generation  │    │   Extraction     │    │  Classifier (RF)    │
└─────────────────────┘    └──────────────────┘    └─────────────────────┘
           │                          │                        │
           ▼                          ▼                        ▼
┌─────────────────────┐    ┌──────────────────┐    ┌─────────────────────┐
│  Link State         │    │   Window-based   │    │  Link State         │
│  Simulation         │    │   Processing     │    │  Prediction         │
└─────────────────────┘    └──────────────────┘    └─────────────────────┘
           │                                                   │
           └─────────────────┐                 ┌───────────────┘
                             ▼                 ▼
                    ┌─────────────────────────────────┐
                    │   Adaptive Communication        │
                    │   Control & Evaluation          │
                    └─────────────────────────────────┘
```

### Link States
The system models four distinct optical link states:
- **🟢 Clear**: Optimal signal conditions, no obstructions
- **🟡 Approaching**: Degradation beginning, human activity detected
- **🔴 Blocked**: Severe signal attenuation, path obstructed  
- **🟠 Recovery**: Signal improving, returning to normal

### Communication Modes
The adaptive system employs three communication modes:

| Mode | Rate | Redundancy | Use Case |
|------|------|------------|----------|
| **Normal** | 1.00× | 1.00× | Clear conditions |
| **Protected** | 0.82× | 1.25× | Approaching disturbance |
| **High Protection** | 0.65× | 1.55× | Blocked conditions |

## 🛠️ Installation & Requirements

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Quick Setup
```bash
# Clone the repository
git clone <repository-url>
cd "OPTICS Plus Predictive Human Activity Aware Optical Link Prototype"

# Install dependencies
pip install -r requirements.txt
```

### Dependencies
- `numpy`: Numerical computing and array operations
- `matplotlib`: Data visualization and plotting  
- `scikit-learn`: Machine learning algorithms and metrics

## 🚀 Usage

### Basic Execution
Run the complete simulation pipeline:

```bash
python optics_plus_prototype.py
```

### What the Script Does

1. **Dataset Generation**: Creates synthetic optical signals with realistic disturbance patterns
2. **Model Training**: Trains a Random Forest classifier on extracted signal features  
3. **Performance Evaluation**: Compares baseline vs. adaptive communication strategies
4. **Visualization**: Generates comprehensive plots and performance charts
5. **Results Export**: Saves all outputs to the `results/` directory

### Sample Output
```
Building synthetic dataset...
Training predictive link state classifier...

=== CLASSIFICATION REPORT ===
Accuracy: 0.9156

              precision    recall  f1-score   support

       clear     0.9749    0.9014    0.9367      1042
 approaching     0.8128    0.9057    0.8568       265
     blocked     0.9167    0.9167    0.9167       264  
    recovery     0.8966    0.9057    0.9011       265

    accuracy                         0.9156      1836
   macro avg     0.9003    0.9074    0.9028      1836
weighted avg     0.9186    0.9156    0.9167      1836

=== COMMUNICATION RESULTS ===
Baseline packet success rate : 0.7875
Adaptive packet success rate : 0.8708
Baseline average throughput  : 0.7875
Adaptive average throughput  : 0.7854

Packet success improvement   : 10.58%
Throughput improvement       : -0.27%
```

## 📊 Results & Analysis

The prototype generates three key visualizations:

### 1. System Demonstration Plot (`prototype_demo.png`)
- **Signal Monitoring**: Real-time optical signal strength
- **State Prediction**: True vs. predicted link states
- **Throughput Comparison**: Baseline vs. adaptive performance
- **Success Rate Analysis**: Rolling packet success rates

### 2. Performance Comparison (`comparison_bar_chart.png`)  
- **Packet Success Rate**: Reliability comparison between approaches
- **Average Throughput**: Data rate performance analysis

### 3. Classification Accuracy (`confusion_matrix.png`)
- **Prediction Quality**: Detailed breakdown of state classification accuracy
- **Error Analysis**: Identification of prediction failure modes

### Key Findings
- **Improved Reliability**: ~10.6% increase in packet success rate
- **High Classification Accuracy**: >91% link state prediction accuracy
- **Balanced Trade-offs**: Slight throughput reduction for significant reliability gains

## 🔧 Technical Implementation

### Signal Feature Extraction
The system extracts 11 key features from sliding windows:
- Statistical measures (mean, std, min, max, range)
- Temporal dynamics (slope, energy, derivatives)
- Frequency domain characteristics (FFT-based power features)
- Disturbance indicators (negative/positive jumps)

### Machine Learning Model
- **Algorithm**: Random Forest Classifier (250 estimators)
- **Training Split**: 75% training, 25% testing  
- **Feature Preprocessing**: StandardScaler normalization
- **Window Size**: 40 samples with sliding window approach

### Communication Model
- **Packet Success**: Signal-dependent probabilistic model
- **Mode Selection**: Prediction-based adaptive control
- **Performance Metrics**: Success rate and throughput evaluation

## 📁 Project Structure

```
OPTICS Plus Prototype/
├── optics_plus_prototype.py    # Main implementation
├── requirements.txt            # Python dependencies  
├── readme.md                  # Project documentation
└── results/                   # Generated outputs
    ├── prototype_demo.png     # System demonstration plot
    ├── comparison_bar_chart.png # Performance comparison
    └── confusion_matrix.png   # Classification accuracy
```

## 🔬 Research Applications

This prototype can serve as a foundation for:
- **Academic Research**: Baseline implementation for optical communication studies
- **Algorithm Development**: Testing new prediction and adaptation strategies  
- **System Design**: Prototype for real-world optical communication systems
- **Educational Purposes**: Learning platform for integrated sensing and communication

## 🙏 Acknowledgments

This work is inspired by research in optical wireless communication and integrated sensing. Special acknowledgment to the original OPTICS paper authors for their foundational contributions to activity-aware optical communication systems.

## 📄 License

This project is released under the MIT License. See `LICENSE` file for details.

## 📧 Contact & Contributions

Contributions, suggestions, and research collaborations are welcome! Please feel free to:
- Open issues for bugs or feature requests
- Submit pull requests with improvements  
- Reach out for research collaboration opportunities

---

*Last updated: March 2026*
*Prototype Version: 1.0*

The prototype is designed to answer the following question:

**Can predicted optical link states improve communication reliability under dynamic disturbances?**

## System Pipeline

```text
Synthetic Optical Signal
        ↓
Feature Extraction
        ↓
Machine Learning Classifier
        ↓
Link State Prediction
        ↓
Adaptive Communication Control