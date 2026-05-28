import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast

# Check if CUDA is available
if not torch.cuda.is_available():
    print("CUDA is not available. This example requires a GPU.")
    exit()

# --- Model Definition ---
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(10, 50)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(50, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

# --- Data Preparation ---
# Dummy data
input_data = torch.randn(32, 10).cuda() # Move data to GPU
target_data = torch.randint(0, 2, (32,)).cuda() # Move data to GPU

# --- Model and Optimizer Setup ---
model = SimpleNN().cuda() # Move model to GPU
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# --- Automatic Mixed Precision (AMP) Setup ---
# GradScaler is used to scale gradients, preventing underflow with FP16
scaler = GradScaler()

# --- Training Loop (Single Step) ---
print("Starting training step with AMP...")

# Set model to training mode
model.train()

# Zero the gradients
optimizer.zero_grad()

# Use autocast to automatically cast operations to lower precision (FP16) where appropriate
with autocast():
    # Forward pass
    outputs = model(input_data)
    loss = criterion(outputs, target_data)

# Perform backward pass with gradient scaling
# The scaler scales the loss, then calls backward() on the scaled loss.
# It then unscales the gradients before the optimizer step.
scaler.scale(loss).backward()

# Update weights
# The scaler checks if gradients are finite and unscales them before optimizer.step()
scaler.step(optimizer)

# Update the scale for the next iteration
scaler.update()

print(f"Training step completed. Loss: {loss.item():.4f}")
print("AMP successfully applied.")

# --- Verification (Optional) ---
# You can inspect the data types used by the model's parameters to see the effect of AMP
# Note: Not all parameters might be FP16, as AMP intelligently chooses based on operation
print("\nModel parameter data types after AMP step:")
for name, param in model.named_parameters():
    print(f"  {name}: {param.dtype}")
