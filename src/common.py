from __future__ import annotations

# 公共常量定义
SENSOR_COLUMNS = [
    "imu_acc_x", "imu_acc_y", "imu_acc_z",
    "imu_gyro_x", "imu_gyro_y", "imu_gyro_z",
    "encoder_rpm_1", "encoder_rpm_2", "encoder_rpm_3",
    "actual_rpm_1", "actual_rpm_2", "actual_rpm_3",
    "motor_current_1", "motor_current_2", "motor_current_3",
]
LABEL_COLUMN = "surface_type"
TIME_COLUMN = "elapsed_time_s"
