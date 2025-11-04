import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import time
import os
from datetime import datetime
from IPython.display import clear_output

# Set random seed for reproducibility
torch.manual_seed(42)

# Create timestamp for this run
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
run_folder = f'generated_samples/run_{timestamp}'

# Create directories for saving outputs
os.makedirs('training_plots', exist_ok=True)
os.makedirs(run_folder, exist_ok=True)

# Device configuration
print(f"\n{'='*50}")
print("CUDA Availability Check:")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("CUDA is not available. This could be because:")
    print("1. PyTorch was installed without CUDA support")
    print("2. No NVIDIA GPU is detected")
    print("3. NVIDIA drivers are not properly installed")
    print("4. CUDA toolkit is not installed")
print(f"{'='*50}\n")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Training on: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"{'='*50}\n")

# Hyperparameters
latent_dim = 100
image_size = 28 * 28
hidden_dim = 256
batch_size = 100
num_epochs = 100
learning_rate = 0.0003

# Generator Network
class Generator(nn.Module):
    def __init__(self, latent_dim, hidden_dim, image_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, image_size),
            nn.Tanh()
        )
    
    def forward(self, x):
        return self.net(x)

# Discriminator Network
class Discriminator(nn.Module):
    def __init__(self, image_size, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(image_size, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.net(x)

# Initialize networks
generator = Generator(latent_dim, hidden_dim, image_size).to(device)
discriminator = Discriminator(image_size, hidden_dim).to(device)

# Loss function and optimizers
criterion = nn.BCELoss()
g_optimizer = optim.Adam(generator.parameters(), lr=learning_rate)
d_optimizer = optim.Adam(discriminator.parameters(), lr=learning_rate)

# Load MNIST dataset
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=transform, download=True)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# Function to generate and display samples
def generate_and_display_samples(generator, epoch, num_samples=16):
    generator.eval()
    with torch.no_grad():
        z = torch.randn(num_samples, latent_dim).to(device)
        samples = generator(z)
        samples = samples.view(num_samples, 1, 28, 28)
        samples = samples.cpu().numpy()
        samples = (samples + 1) / 2  # Denormalize
        
        # Create a single figure with all samples
        plt.figure(figsize=(12, 12))
        for i in range(num_samples):
            plt.subplot(4, 4, i+1)
            plt.imshow(samples[i][0], cmap='gray')
            plt.axis('off')
            plt.title(f'Sample {i+1}', fontsize=8)
        plt.suptitle(f'Generated Samples - Epoch {epoch+1}', fontsize=16, y=0.95)
        plt.tight_layout()
        
        # Save the single grid plot in the timestamped folder
        plt.savefig(f'{run_folder}/epoch_{epoch+1:03d}_all_samples.png', dpi=300, bbox_inches='tight')
        plt.close()

# Lists to store loss values for plotting
g_losses = []
d_losses = []

# Training loop
for epoch in range(num_epochs):
    start_time = time.time()
    g_loss_epoch = 0
    d_loss_epoch = 0
    
    for i, (real_images, _) in enumerate(train_loader):
        batch_size = real_images.size(0)
        real_images = real_images.view(batch_size, -1).to(device)
        
        # Labels
        real_labels = torch.ones(batch_size, 1).to(device)
        fake_labels = torch.zeros(batch_size, 1).to(device)
        
        # Train Discriminator
        d_optimizer.zero_grad()
        
        # Real images
        real_outputs = discriminator(real_images)
        d_loss_real = criterion(real_outputs, real_labels)
        
        # Fake images
        z = torch.randn(batch_size, latent_dim).to(device)
        fake_images = generator(z)
        fake_outputs = discriminator(fake_images.detach())
        d_loss_fake = criterion(fake_outputs, fake_labels)
        
        # Total discriminator loss
        d_loss = d_loss_real + d_loss_fake
        d_loss.backward()
        d_optimizer.step()
        
        # Train Generator
        g_optimizer.zero_grad()
        
        z = torch.randn(batch_size, latent_dim).to(device)
        fake_images = generator(z)
        outputs = discriminator(fake_images)
        g_loss = criterion(outputs, real_labels)
        
        g_loss.backward()
        g_optimizer.step()
        
        # Accumulate losses
        g_loss_epoch += g_loss.item()
        d_loss_epoch += d_loss.item()
        
        if (i+1) % 200 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], '
                  f'D Loss: {d_loss.item():.4f}, G Loss: {g_loss.item():.4f}')
    
    # Calculate average losses for the epoch
    avg_g_loss = g_loss_epoch / len(train_loader)
    avg_d_loss = d_loss_epoch / len(train_loader)
    g_losses.append(avg_g_loss)
    d_losses.append(avg_d_loss)
    
    # Generate and save samples
    generate_and_display_samples(generator, epoch)
    
    # Print epoch summary
    epoch_time = time.time() - start_time
    print(f'Epoch {epoch+1} completed in {epoch_time:.2f} seconds')
    print(f'Average Generator Loss: {avg_g_loss:.4f}')
    print(f'Average Discriminator Loss: {avg_d_loss:.4f}')
    print('-' * 50)

# Plot the training losses
plt.figure(figsize=(10, 5))
plt.plot(g_losses, label='Generator Loss')
plt.plot(d_losses, label='Discriminator Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Losses')
plt.legend()
# Save training plot with timestamp in filename for comparison
plt.savefig(f'training_plots/training_losses_{timestamp}.png')
plt.close()

print(f"\nTraining completed!")
print(f"Generated samples are saved in: {run_folder}")
print(f"Training plot is saved in: training_plots/training_losses_{timestamp}.png")
print(f"You can compare this run's results with previous runs in the training_plots folder.")
