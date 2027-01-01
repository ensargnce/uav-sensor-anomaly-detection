# UAV Sensor Anomaly Detection (LSTM-Autoencoder)

I built a deep learning anomaly detection pipeline for unmanned aerial vehicle (UAV) flight sensor data using a **Stacked LSTM Autoencoder**. The model learns how a healthy flight looks from normal sensor logs and flags unexpected deviations—such as an engine failure—without needing labeled failure data during training.

## Dataset

I used the **CMU ALFA (AirLab Failure and Anomaly)** dataset, which contains real flight logs recorded from a fixed-wing Carbon-Z Cub aircraft equipped with a PX4 flight controller.

- At the start of the project, I also tried combining ALFA with the SEAD dataset, but the aircraft types (fixed-wing vs. multirotor) and sensor dynamics were too different and caused domain shift. I continued with ALFA only.
- **11 selected sensor features:** accelerometer (`acc_x`, `acc_y`, `acc_z`), gyroscope (`gyro_x`, `gyro_y`, `gyro_z`), magnetometer (`mag_x`, `mag_y`, `mag_z`), GPS altitude (`gps_alt`), and barometric pressure (`baro_press`).
- Because the sensors log at different frequencies, I aligned them on a shared 1-second timeline (downsampling and inner-joining on timestamp) and standardized them with `StandardScaler`.
- A preprocessed version of the dataset is already included at `data/Processed_ALFA_v2.zip` (0.31 MB) so you can run the training notebook right away.

## How the Model Works

- **Input:** 3D sliding time-series windows of `50` time steps × `11` sensor features.
- **Architecture:** Stacked LSTM Autoencoder (`LSTM(64) -> LSTM(32) -> RepeatVector(50) -> LSTM(32) -> LSTM(64) -> TimeDistributed(Dense(11))`), trained with Adam and MSE loss on **healthy flights only** (`epochs=20`, `batch_size=64`, `validation_split=0.1`).
- **Dynamic Thresholding:** Instead of a fixed threshold that triggers false alarms during sharp maneuvers, I used a rolling threshold: `moving_mean + 3 * moving_std` over a 10-second window.
- **Root Cause Analysis:** When an anomaly is detected, I break down the reconstruction error (MAE) per sensor to see which channels drifted the most.

## Results

### 1. Sensor Correlation Matrix
The correlation heatmap shows physically meaningful relationships between sensors (for example, `acc_z` and `gyro_y` moving inversely during pitch maneuvers).

![Sensor Correlation Matrix](figures/sensor_correlation_matrix.png)

### 2. Engine Failure Detection
When tested on an unseen engine-failure flight (`carbonZ_2018-07-18-15-53-31_1_engine_failure`), the reconstruction error crossed the dynamic threshold **5 times**, capturing both early vibrations and the aerodynamic disturbance after the engine cut out.

![Motor Failure Detection](figures/motor_failure_detection.png)

### 3. Root Cause Analysis
Breaking down the strongest anomaly (at second 58) pointed directly to **`gyro_y` (pitch)**, **`acc_z` (vertical/altitude acceleration)**, and **`gyro_x` (roll)**—which matches what physically happens when a fixed-wing plane loses engine power and pitches nose-down.

![Root Cause Analysis](figures/root_cause_analysis.png)

## Project Structure

```text
uav-sensor-anomaly-detection/
├── data/
│   └── Processed_ALFA_v2.zip           # Preprocessed sensor flights (extract before running)
├── figures/                            # Generated correlation, detection, and root-cause plots
├── models/
│   └── LSTM_Autoencoder_Model.keras    # Saved trained Keras model
├── notebooks/
│   ├── 01_data_preparation_eda.ipynb   # Raw ALFA ingestion, timestamp alignment, and EDA
│   └── 02_lstm_autoencoder_training.ipynb  # LSTM-Autoencoder training, dynamic threshold & RCA
└── requirements.txt
```

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Extract the preprocessed dataset:
   ```bash
   unzip data/Processed_ALFA_v2.zip -d data/
   ```
3. Run the notebooks inside `notebooks/`:
   - To retrain from the preprocessed data, open `notebooks/02_lstm_autoencoder_training.ipynb`.
   - If you also download the raw ALFA CSVs into `data/ALFA/`, you can re-run `notebooks/01_data_preparation_eda.ipynb` to rebuild the processed files from scratch.

## What I Learned

- Turning 2D flight logs into 3D time-series tensors `(samples, time_steps, features)` for LSTM networks.
- How important timestamp alignment and sensor fusion are when working with real multi-rate hardware logs.
- Why unsupervised reconstruction models (like autoencoders) are practical for safety-critical systems where labeled failures are rare.
