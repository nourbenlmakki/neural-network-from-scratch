
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. ACTIVATION FUNCTIONS
# ==========================================

# Turn negative numbers into zero
def relu(z):
    return np.maximum(0, z)

# Calculate the derivative of ReLU
def relu_derivative(z):
    return (z > 0).astype(float)


# ==========================================
# 2. CREATE THE TRAINING DATA
# ==========================================

# Each example contains two inputs
training_inputs = np.array([
    [2, 3],
    [1, 2],
    [3, 4],
    [4, 5],
    [5, 6],
    [2, 4],
    [3, 1],
    [1, 1]
], dtype=float)

# The network will learn:
# target = 20 * (input1 + input2)
targets = np.array([
    100, 60, 140, 180,
    220, 120, 80, 40
], dtype=float)


# ==========================================
# 3. CREATE THE NEURAL NETWORK
# ==========================================

# Hidden layer: three neurons, two inputs
weights = np.array([
    [1, 4],
    [3, 2],
    [2, 5]
], dtype=float)

# One bias for each hidden neuron
biases = np.array([-1, 2, 0], dtype=float)

# Output layer: one neuron
weights2 = np.array([2, 1, 3], dtype=float)
bias2 = 2.0

# Control how quickly the network learns
learning_rate = 0.0001

# Number of training rounds
epochs = 5000

# Store the loss for our graph
loss_history = []


# ==========================================
# 4. TRAIN THE NEURAL NETWORK
# ==========================================

for epoch in range(epochs):

    total_loss = 0

    for inputs, target in zip(training_inputs, targets):

        # FORWARD PROPAGATION

        # Calculate the hidden layer outputs
        z = np.dot(weights, inputs) + biases
        layer1_output = relu(z)

        # Calculate the final prediction
        z2 = np.dot(weights2, layer1_output) + bias2
        layer2_output = relu(z2)

        # Calculate error and loss
        error = layer2_output - target
        loss = error ** 2

        total_loss += loss

        # BACKPROPAGATION

        # Calculate the output gradient
        gradient = 2 * error * relu_derivative(z2)

        # Calculate output weight gradients
        weight_gradients = gradient * layer1_output

        # Send the gradient backwards
        hidden_gradient = gradient * weights2

        # Apply the hidden layer ReLU derivative
        hidden_gradient = (
            hidden_gradient * relu_derivative(z)
        )

        # Calculate all six hidden weight gradients
        hidden_weight_gradients = np.outer(
            hidden_gradient, inputs
        )

        # UPDATE WEIGHTS AND BIASES

        # Update output layer
        weights2 = weights2 - learning_rate * weight_gradients
        bias2 = bias2 - learning_rate * gradient

        # Update hidden layer
        weights = weights - learning_rate * hidden_weight_gradients
        biases = biases - learning_rate * hidden_gradient

    # Calculate average loss for this epoch
    average_loss = total_loss / len(training_inputs)

    # Save the loss
    loss_history.append(average_loss)

    # Display progress every 500 epochs
    if (epoch + 1) % 500 == 0:
        print(
            "Epoch:", epoch + 1,
            "Loss:", round(average_loss, 6)
        )


# ==========================================
# 5. DISPLAY THE TRAINED PARAMETERS
# ==========================================

print("\nTraining complete!")

print("\nHidden layer weights:")
print(weights)

print("\nHidden layer biases:")
print(biases)

print("\nOutput layer weights:")
print(weights2)

print("\nOutput layer bias:")
print(bias2)


# ==========================================
# 6. CREATE A PREDICTION FUNCTION
# ==========================================

def predict(inputs):

    z = np.dot(weights, inputs) + biases
    layer1_output = relu(z)

    z2 = np.dot(weights2, layer1_output) + bias2

    return relu(z2)


# ==========================================
# 7. TEST WITH UNSEEN DATA
# ==========================================

test_inputs = np.array([
    [6, 7],
    [2, 2],
    [4, 3],
    [7, 8]
], dtype=float)

test_targets = np.array([
    260, 80, 140, 300
], dtype=float)

print("\nTesting the neural network:")

test_losses = []

for inputs, target in zip(test_inputs, test_targets):

    prediction = predict(inputs)

    test_losses.append((prediction - target) ** 2)

    print(
        "Inputs:", inputs,
        "Prediction:", round(float(prediction), 2),
        "Expected:", target
    )

print("\nTest mean squared error:", np.mean(test_losses))


# ==========================================
# 8. PLOT THE TRAINING LOSS
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(loss_history)

plt.title("Neural Network Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")

plt.grid(True)
plt.tight_layout()

# Save the graph for GitHub
plt.savefig("training_loss.png")

plt.show()
