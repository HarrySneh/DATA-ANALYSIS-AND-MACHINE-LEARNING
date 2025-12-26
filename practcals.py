import numpy as np
from sklearn import datasets
from minisom import MiniSom
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
# Load the Iris dataset
iris = datasets.load_iris()
data = iris.data
target = iris.target

# Normalize the data using MinMaxScaler
scaler = MinMaxScaler(feature_range=(0, 1))
data_scaled = scaler.fit_transform(data)
# Configurable parameters
grid_rows = int(input("Enter the number of rows for the SOM grid: "))
grid_cols = int(input("Enter the number of columns for the SOM grid: "))
tau1 = float(input("Enter the decay constant for the Gaussian neighborhood function (tau1): "))
tau2 = float(input("Enter the decay constant for the learning rate (tau2): "))
iterations = int(input("Enter the number of training iterations: "))

# Initialize the SOM with customizable parameters
som = MiniSom(grid_rows, grid_cols, data_scaled.shape[1], sigma=tau1, learning_rate=tau2)

# Train the SOM
som.train_random(data_scaled, iterations)
# Get the coordinates of the best matching units (BMUs) for each data point
mapped_data = np.array([som.winner(d) for d in data_scaled])
# Prepare a colormap for plotting
cmap = plt.get_cmap('tab10')

# Plot the SOM grid colored by target classes
plt.figure(figsize=(10, 10))
plt.pcolor(som.distance_map().T, cmap='bone_r')  # Show U-matrix
plt.colorbar()

# Overlay the mapped data points on the SOM grid
for i, pos in enumerate(mapped_data):
    plt.text(pos[1]+0.5, pos[0]+0.5, str(target[i]), ha='center', va='center',
             bbox=dict(facecolor=cmap(target[i]/3), edgecolor='none'))

plt.axis([0, grid_cols, 0, grid_rows])
plt.title('Configurable Kohonen Self-Organizing Map (SOM) for Iris Dataset')
plt.show()
