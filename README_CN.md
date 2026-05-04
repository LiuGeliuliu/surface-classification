# Surface Classifier

A deep learning project for surface type classification based on multi-sensor time-series data.  
This project uses sensor signals such as IMU data, encoder speed, actual motor speed, and motor current to identify different surface categories.

## Project Overview

The goal of this project is to classify surface types from robot sensor data using deep learning models.  
Three network architectures are implemented and compared:

- **CNN**
- **LSTM**
- **CNN-LSTM**

The project also includes data preprocessing, model training, evaluation, model comparison, ONNX export, OpenVINO conversion, and inference benchmarking.

## Surface Categories

The classification task includes the following surface types:

- `desktop`
- `gray`
- `green`
- `red`
- `white`

## Input Features

Each sample is a multivariate time series composed of 15 sensor features:

- `imu_acc_x`
- `imu_acc_y`
- `imu_acc_z`
- `imu_gyro_x`
- `imu_gyro_y`
- `imu_gyro_z`
- `encoder_rpm_1`
- `encoder_rpm_2`
- `encoder_rpm_3`
- `actual_rpm_1`
- `actual_rpm_2`
- `actual_rpm_3`
- `motor_current_1`
- `motor_current_2`
- `motor_current_3`

Each CSV file represents one sample, and its label is given by `surface_type`.

## Project Structure

```text
surface_classifier/
├── data/                  # Dataset folder
├── src/                   # Source code
├── outputs/               # Training results
├── outputs_compare/       # Model comparison results
├── README_CN.md           # Chinese README
├── requirements           # Dependency list
└── .gitignore
