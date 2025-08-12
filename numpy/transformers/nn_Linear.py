## Code from training course on Transformers
## Working in progress to implement nn.Linear() in numpy


import numpy as np
import torch
from torch import nn


class Linear:
    def __init__(self, in_features, out_features, bias=True):
        """
        Initialize a linear layer.

        Args:
            in_features (int): Number of input features
            out_features (int): Number of output features
            bias (bool): Whether to include bias term
        """
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias

        # Initialize weights with Xavier/Glorot initialization
        # Similar to PyTorch's default initialization
        bound = np.sqrt(6.0 / (in_features+out_features))
        self.weight = np.random.uniform(-bound, bound, (out_features, in_features))

        if bias:
            self.bias = np.random.uniform(-bound, bound, (out_features,))
        else:
            self.bias = None

    def forward(self, x):
        """
        Forward pass of the linear layer.

        Args:
            x (np.ndarray): Input tensor of shape (batch_size, in_features)
                           or (in_features,) for single sample

        Returns:
            np.ndarray: Output tensor of shape (batch_size, out_features)
                       or (out_features,) for single sample
        """
        # Handle both single samples and batches
        if x.ndim == 1:
            x = x.reshape(1, -1)
            single_sample = True
        else:
            single_sample = False

        # Linear transformation: y = xW^T + b
        print(self.weight)
        output = np.dot(x, self.weight.T)

        if self.use_bias:
            output += self.bias

        # Return original shape for single samples
        if single_sample:
            output = output.flatten()

        return output

    def __call__(self, x):
        """Make the layer callable like PyTorch modules."""
        return self.forward(x)

    def parameters(self):
        """Return list of parameters (weights and bias)."""
        params = [self.weight]
        if self.use_bias:
            params.append(self.bias)
        return params

    def zero_grad(self):
        """Reset gradients (placeholder for compatibility)."""
        pass

    def __repr__(self):
        return f"Linear(in_features={self.in_features}, out_features={self.out_features}, bias={self.use_bias})"


# Example usage:
if __name__ == "__main__":
    # Create a linear layer
    np.random.seed(42)  # For reproducibility
    layer = Linear(in_features=3, out_features=2)

    # Batch of samples
    x_batch = np.array([[1.0, 2.0, 3.0],
                        [4.0, 5.0, 6.0]])
    output_batch = layer(x_batch)
    print(f"Batch output shape: {output_batch.shape}")
    print(f"Batch output:\n{output_batch}")

    # Layer info
    print(f"\nLayer: {layer}")
    print(f"Weight shape: {layer.weight.shape}")
    if layer.bias is not None:
        print(f"Bias shape: {layer.bias.shape}")


    # Print parameters\
    torch.manual_seed(42)  # For reproducibility
    tx_batch = torch.Tensor([[1.0, 2.0, 3.0],
                             [4.0, 5.0, 6.0]])
    m = nn.Linear(tx_batch.shape[1], tx_batch.shape[0])
    print(m.weight)
    print(f"\nPyTorch Linear Layer: {m}")
    output = m(tx_batch)
    print(f"PyTorch Batch output shape: {output}")





