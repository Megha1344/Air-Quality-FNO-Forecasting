# 🌬️ Neural Air-Transport: PM2.5 Forecasting using FNO

## 📌 Project Overview
This project was developed for the **AISE Hackathon** to address the critical need for real-time air quality forecasting in India. We bridge the gap between **High-Fidelity Physics** and **Low-Latency Neural Networks** by using **Fourier Neural Operators (FNO)** to predict $PM_{2.5}$ transport across a $140 \times 124$ spatial grid.

Our model achieves "Physics-at-Scale," providing a 16-hour look-ahead window in milliseconds, enabling proactive health advisories and urban governance.

## 🧠 The Architecture: Why FNO?
Standard CNNs are "physics-blind" and only see local pixel patterns. Our model operates in the **Frequency Domain**:
* **Spectral Convolutions:** Uses 2D FFTs to identify global atmospheric "modes."
* **Physics-Consistent:** Learns the fluid dynamics (Advection-Diffusion) of the Indian subcontinent.
* **Weather Injection:** Integrates Zonal Wind ($U$), Meridional Wind ($V$), and Temperature ($T$) for high-accuracy forecasting.



## 🛠️ Tech Stack
* **Language:** Python 3.10+
* **Framework:** PyTorch (Utilizing `torch.fft` for spectral math)
* **Optimization:** AdamW with Cosine Annealing scheduler
* **Environment:** Kaggle GPU (Tesla T4 / P100)

## 🚀 Key Features
- **Global Receptive Field:** Processes the entire map as a continuous system of waves.
- **Autoregressive Stability:** Recursive 16-hour forecasting loop anchored by real-world weather data.
- **Reproducibility:** Fixed seed (42) and deterministic backends for auditable results.
- **Smooth Activation:** Uses **GELU** for better gradient flow in non-linear atmospheric data.

## 📂 Project Structure
```text
├── notebooks/          # Main Kaggle/Jupyter Notebook
├── src/                # FNO Model definition and utility functions
├── submission.csv      # Sample output (996 rows)
├── requirements.txt    # Library dependencies
└── README.md           # Project documentation