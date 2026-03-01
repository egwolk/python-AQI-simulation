import numpy as np

sensor_data = np.array([
    [ 28.5, 65, 420, 55, 80],
    [ 29.1, 70, 450, 60, 90],
    [ 30.2, 75, 500, 65, 110],
    [ 26.5, 60, 410, 50, 70],
    [ 31, 80, 550, 72, 130],
    [ 25.8, 58, 390, 48, 65],
    [ 28, 66, 430, 57, 82],
    [ 32.5, 85, 600, 75, 150],
    [ 27.2, 62, 400, 52, -999],
    [ 29.5, 72, 480, 63, -999],
], dtype=float)


print("--- Raw Environmental Data ---")
print(sensor_data)
print()

print("Identity Matrix (5x5):")
print(np.eye(5))
print()

print("Zero Vector (5x1) for weights:")
print(np.zeros((5,1)))
print()

print("Ones Vector (5x1) for bias signals:")
print(np.ones((5,1)))
print()

print("Dot Product Result (Feature Matrix x Weights):")
features = sensor_data[:, :4]
target = sensor_data[:, 4]

transposed_features = np.transpose(features)

weights = np.random.rand(4, 1)

print(np.dot(features, weights))
print()

print(f"Original AQI values: {target}")
cleanedAQI = target[target != -999]
print(f"Cleaned AQI values: {cleanedAQI}")
print()

print(f"AQI Mean: {np.mean(cleanedAQI):.2f}")
print(f"AQI Varince: {np.var(cleanedAQI):.2f}")
print(f"AQI Standard Deviation: {np.std(cleanedAQI):.2f}")
print()

print("Simulated AQI Stats:")
sim = np.random.normal(100, 20, 1000)
print(f"Mean: {np.mean(sim):.2f}, "
      f"Variance: {np.var(sim):.2f}, "
      f"Std Dev: {np.std(sim):.2f}")
print()

print(f"Feature Matrix Shape: {np.shape(features)}")
print(f"Target Vector Shape: {np.shape(target)}")
print("Downsampled Feature Matrix (every 2nd row):")
print(features[::2])
print()

print("Cleaned Data (Removed corrupted AQI rows):")
clean_data = sensor_data[np.all(sensor_data != -999, axis=1)]
print(clean_data)
print()

print(f"Average CO2 (ppm) after cleaning: {np.mean(clean_data[:,2])}")
print(f"Average Noise (dB) after cleaning: {np.mean(clean_data[:,3])}")
print()

print(f"Index of Highest AQI: {clean_data[:,4]}")
print(f"Value of Highest AQI: {np.argmax(clean_data[:,4])}")
print(f"Index of Lowest AQI: {np.argmin(clean_data[:,4])}")
print(f"Value of Lowest AQI: {clean_data[np.argmin(clean_data[:,4])]}")
print()

print("Worst Pollution Event Details (Temperature, Humidity, CO2, Noise, AQI):")
print(clean_data[np.argmax(clean_data[:,4])])

