# Predictive Maintenance of Automobile Battery and Engine with AI/ML

![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Gradient%20Boosting-blue) ![Arduino](https://img.shields.io/badge/Hardware-Arduino%20UNO-00979D) ![Domain](https://img.shields.io/badge/Domain-Predictive%20Maintenance-orange) ![Research](https://img.shields.io/badge/Research-IIT%20Roorkee-red)

A hardware-integrated machine learning framework for monitoring lead-acid automobile batteries, predicting State of Charge (SOC) and State of Health (SOH), and estimating Remaining Useful Life (RUL) using sensor measurements and battery degradation features.

## Project Overview

Conventional battery maintenance often relies on periodic inspections or reactive replacement after failure. This project explores a data-driven approach that combines battery physics, real-time sensor data acquisition and machine learning to support predictive maintenance.

The documented implementation focuses on the battery subsystem of the broader automobile battery and engine maintenance project.

## Key Features

- Arduino-based voltage, current and temperature data acquisition.
- SOC estimation using Coulomb Counting.
- Charge-discharge cycle identification and Depth of Discharge (DoD) analysis.
- Cycle life estimation using DoD and temperature effects.
- Gradient Boosting-based SOC and SOH prediction.
- Remaining Useful Life estimation using accumulated degradation.
- Model evaluation, degradation visualization and feature importance analysis.

## System Architecture

```mermaid
flowchart TD
    A[Lead-acid battery] --> B[Voltage, current and temperature sensors]
    B --> C[Signal conditioning and Arduino UNO R3]
    C --> D[Data acquisition]
    D --> E[Cleaning, filtering and normalization]
    E --> F[Charge-discharge cycle segmentation]
    F --> G[Feature engineering]
    G --> H[Gradient Boosting model]
    H --> I[SOC prediction]
    H --> J[SOH prediction]
    G --> K[Degradation-based RUL estimation]
    I --> L[Battery health monitoring]
    J --> L
    K --> L
```

## Hardware Components

| Component | Purpose |
| --- | --- |
| Arduino UNO R3 | Analog sensor data acquisition and digitization |
| Voltage sensor / divider circuit | Battery voltage measurement and safe signal scaling |
| Current sensor | Charge and discharge current measurement |
| Temperature sensor | Thermal monitoring |
| DC power supply | Power for the experimental setup |
| LDO regulator | Regulated 5 V supply |
| Multimeter and breadboard | Measurement and circuit prototyping |

Sensor outputs are connected to Arduino analog inputs A0–A2.

## Methodology

### 1. Data Collection and Preprocessing

Collect voltage, current and temperature measurements using the Arduino-based laboratory setup. Clean and filter the measurements, normalize values and segment the data into charge-discharge cycles.

### 2. Feature Engineering

Extract cycle index, Depth of Discharge, cumulative damage and temperature-related features to represent battery operating conditions and degradation behavior.

### 3. Battery Parameter Estimation

| Parameter | Description | Approach |
| --- | --- | --- |
| SOC | Remaining battery charge relative to nominal capacity | Coulomb Counting and ML prediction |
| SOH | Battery health relative to its original condition | Cycle life and degradation modeling with ML prediction |
| DoD | Fraction of battery capacity discharged | SOC variation across cycles |
| RUL | Estimated remaining usable battery life | Remaining damage capacity divided by average damage per cycle |

### 4. Model Development

Gradient Boosting is used for regression-based SOC and SOH prediction. The model learns relationships between battery measurements, engineered features and target values by sequentially combining weak learners to reduce prediction errors.

### 5. Evaluation and Visualization

Predictions are compared with reference values using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE) and the coefficient of determination (R²). The project also analyzes actual-versus-predicted values, DoD distributions, SOH degradation curves and feature importance.

## Model Performance

Reported experimental results from the project poster:

| Evaluation metric | SOC prediction | SOH prediction |
| :--- | ---: | ---: |
| MAE | 0.0148 | 0.000409 |
| RMSE | 0.0682 | 0.000444 |
| R² score | 0.8652 | 0.8186 |
| MAE in percentage points | 1.48 | 0.0409 |

The percentage-point conversion assumes the reported targets are expressed on a 0–1 scale, consistent with the poster. R² measures explained variance, not classification accuracy.

## Key Findings

- The model captures battery degradation behavior across charge-discharge cycles.
- Cycle count and cumulative damage are important predictors of battery health.
- SOC and SOH predictions show low reported absolute errors.
- Sensor-based monitoring can support earlier maintenance decisions and reduce dependence on reactive maintenance.

## Applications

- Automotive lead-acid battery health monitoring
- Predictive maintenance and battery management systems
- Battery degradation and lifecycle analysis
- Fleet maintenance planning
- Industrial battery monitoring

## Technology and Concepts

| Category | Technologies / Concepts |
| --- | --- |
| Machine Learning | Gradient Boosting, regression, feature importance |
| Embedded Systems | Arduino UNO R3, analog sensor interfacing |
| Data Processing | Filtering, normalization, cycle segmentation |
| Battery Modeling | Coulomb Counting, SOC, SOH, DoD, RUL |
| Evaluation | MAE, RMSE, R², prediction and degradation plots |

## Project Poster

The academic poster contains the hardware setup, circuit architecture, methodology, mathematical models and experimental result plots.

## Future Scope

- Extend the framework to engine-specific sensor data and fault prediction.
- Validate the models across additional batteries and operating conditions.
- Evaluate RUL predictions against observed end-of-life data.
- Develop a live dashboard and early-warning system for battery maintenance.

## Contributors

- **Aman Raj** — Electronics and Communication Engineering, IIT Roorkee
- **Amgoth Ganesh** — Electronics and Communication Engineering, IIT Roorkee

**Project Supervisor:** Prof. Karun Rawat, Department of Electronics and Communication Engineering, Indian Institute of Technology Roorkee.

## References

- R. M. Dell and D. A. J. Rand, *Understanding Batteries*, Royal Society of Chemistry, 2001.
- D. Pavlov, *Lead-Acid Batteries: Science and Technology*, Elsevier, 2017.
- C. Julien, A. Mauger, A. Vijh and K. Zaghib, *Lithium Batteries: Science and Technology*, Springer, 2015.

---

Academic project | IIT Roorkee | AI/ML × Embedded Systems × Predictive Maintenance
