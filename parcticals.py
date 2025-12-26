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

# Define the size of the SOM grid (rows x columns)
som_shape = (10, 10)

# Initialize the SOM with shape, input length, and other parameters
som = MiniSom(som_shape[0], som_shape[1], data_scaled.shape[1], sigma=1.0, learning_rate=0.5)

# Train the SOM
som.train_random(data_scaled, 1000)  # Iterates 1000 times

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

plt.axis([0, som_shape[1], 0, som_shape[0]])
plt.title('Kohonen Self-Organizing Map (SOM) for Iris Dataset')
plt.show()
