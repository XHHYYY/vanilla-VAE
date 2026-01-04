import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import argparse
import os

global beta
global rate
global distortion

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Hyperparameters
BATCH_SIZE = 128
EPOCHS = 20
LEARNING_RATE = 1e-3
LATENT_DIM = 20
HIDDEN_DIM = 400
INPUT_DIM = 784  # 28x28

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


class VAE(nn.Module):
    """Vanilla Variational Autoencoder"""

    def __init__(self, input_dim=784, hidden_dim=400, latent_dim=20):
        super(VAE, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # Encoder layers
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2_mu = nn.Linear(hidden_dim, latent_dim)      # Mean of latent distribution
        self.fc2_logvar = nn.Linear(hidden_dim, latent_dim)  # Log variance of latent distribution

        # Decoder layers
        self.fc3 = nn.Linear(latent_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

    def encode(self, x):
        """
        Encode input to latent distribution parameters.
        Returns mean and log variance.
        """
        h = F.relu(self.fc1(x))
        mu = self.fc2_mu(h)
        logvar = self.fc2_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        # calculate z based on mu and logvar
        sigma = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(sigma)
        z = mu + sigma * epsilon
        return z

    def decode(self, z):
        """
        Decode latent vector to reconstruction.
        Returns probability for each pixel (using sigmoid).
        """
        # calculate pixel-wise probabilities (reconstruction)
        h = F.relu(self.fc3(z))
        reconstruction = torch.sigmoid(self.fc4(h))
        return reconstruction

    def forward(self, x):
        """
        Full forward pass: encode -> reparameterize -> decode
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z)
        return reconstruction, mu, logvar

    def sample(self, num_samples, device):
        """
        Generate new samples by sampling from the prior N(0, I)
        """
        z = torch.randn(num_samples, self.latent_dim).to(device)
        samples = self.decode(z)
        return samples


def loss_function(reconstruction, x, mu, logvar):
    """
    VAE Loss = Reconstruction Loss + KL Divergence

    Reconstruction Loss: MSE
    KL Divergence: Analytical KL between N(mu, sigma) and N(0, I)
    """
    sigma2 = torch.exp(logvar)
    mse_lossfn = nn.MSELoss(reduction='sum')
    MSE = mse_lossfn(reconstruction, x)
    KLD = 0.5 * torch.sum(mu.pow(2) + sigma2 - logvar - 1)
    return beta*KLD + MSE, MSE, KLD



def get_data_loaders(batch_size):
    """Load MNIST dataset"""
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    train_dataset = datasets.MNIST(
        root='./data',
        train=True,
        transform=transform,
        download=True
    )

    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        transform=transform,
        download=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    return train_loader, test_loader


def train_epoch(model, train_loader, optimizer, device):
    """Train for one epoch"""
    model.train()
    train_loss = 0
    train_mse = 0
    train_kld = 0

    for batch_idx, (data, _) in enumerate(train_loader):
        # Flatten images and move to device
        data = data.view(-1, INPUT_DIM).to(device)

        optimizer.zero_grad()

        # Forward pass
        reconstruction, mu, logvar = model(data)

        # Compute loss
        loss, mse, kld = loss_function(reconstruction, data, mu, logvar)

        # Backward pass
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        train_mse += mse.item()
        train_kld += kld.item()

    n_samples = len(train_loader.dataset)
    return train_loss / n_samples, train_mse / n_samples, train_kld / n_samples


def test_epoch(model, test_loader, device):
    """Evaluate on test set"""
    model.eval()
    test_loss = 0
    test_mse = 0
    test_kld = 0

    with torch.no_grad():
        for data, _ in test_loader:
            data = data.view(-1, INPUT_DIM).to(device)
            reconstruction, mu, logvar = model(data)
            loss, mse, kld = loss_function(reconstruction, data, mu, logvar)
            test_loss += loss.item()
            test_mse += mse.item()
            test_kld += kld.item()

    n_samples = len(test_loader.dataset)
    return test_loss / n_samples, test_mse / n_samples, test_kld / n_samples


def load_model(model_path, device):
    """Load trained model from checkpoint"""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Initialize model
    model = VAE(
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM
    ).to(device)
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Load training history if available
    train_losses = checkpoint.get('train_losses', [])
    test_losses = checkpoint.get('test_losses', [])
    
    print(f"Model loaded from '{model_path}'")
    return model, train_losses, test_losses


def train_model(model, train_loader, test_loader, optimizer, device):
    """Train the model and return training history"""
    # Training history
    train_losses = []
    test_losses = []
    train_mses = []
    train_klds = []

    # Training loop
    print("\nStarting training...")
    for epoch in range(1, EPOCHS + 1):
        # Train
        train_loss, train_mse, train_kld = train_epoch(model, train_loader, optimizer, device)

        # Test
        test_loss, test_mse, test_kld = test_epoch(model, test_loader, device)

        # Store history
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_mses.append(train_mse)
        train_klds.append(train_kld)

        # Print progress
        print(f"Epoch {epoch:3d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} (MSE: {train_mse:.4f}, KLD: {train_kld:.4f}) | "
              f"Test Loss: {test_loss:.4f}")

    print("\nTraining complete!")
    
    return train_losses, test_losses, train_mses, train_klds



def plot_RD_curve(csv_path='RD.csv', output_path='imgs/RD/RD_curve.png'):
    """
    Plot Rate-Distortion curve from CSV data.
    
    Args:
        csv_path: Path to CSV file containing MSE and KLD data
        output_path: Path to save the plotted figure
    """
    # Read data from CSV file
    import pandas as pd
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    # Load data
    df = pd.read_csv(csv_path)
    
    # Extract MSE (distortion) and KLD (rate)
    mse_values = df['MSE'].values
    kld_values = df['KLD'].values
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Plot Rate-Distortion curve
    plt.figure(figsize=(10, 8))
    plt.plot(mse_values, kld_values, 'b-o', linewidth=2, markersize=8, label='R(D) Curve')
    
    # Add labels and title
    plt.xlabel('Distortion (MSE)', fontsize=14, fontweight='bold')
    plt.ylabel('Rate (KLD) [bits]', fontsize=14, fontweight='bold')
    plt.title('Rate-Distortion Curve for VAE', fontsize=16, fontweight='bold')
    
    # Add grid and legend
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(fontsize=12)
    
    # Adjust tick parameters
    plt.tick_params(axis='both', which='major', labelsize=12)
    
    # Set axis limits to show the curve better
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    
    # Save figure
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"R(D) curve saved to '{output_path}'")
    
    # Display the plot
    plt.show()
    
    # Print statistics
    print("\n" + "=" * 60)
    print("Rate-Distortion Statistics")
    print("=" * 60)
    print(f"Rate (KLD) range: [{kld_values.min():.4f}, {kld_values.max():.4f}]")
    print(f"Distortion (MSE) range: [{mse_values.min():.4f}, {mse_values.max():.4f}]")
    print(f"Number of data points: {len(kld_values)}")
    print("=" * 60)
def main():
        
    print("=" * 60)
    print("Vanilla VAE on MNIST")
    print("=" * 60)
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Latent Dimension: {LATENT_DIM}")
    print(f"Hidden Dimension: {HIDDEN_DIM}")
    print("=" * 60)

    # Load data
    train_loader, test_loader = get_data_loaders(BATCH_SIZE)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    # Initialize or load model
    print("\n=== TRAINING MODE ===")
    # Initialize model
    model = VAE(
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        latent_dim=LATENT_DIM
    ).to(device)

    print(f"\nModel architecture:\n{model}")
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # R D initialization
    global beta
    global rate
    global distortion
    rate = []
    distortion = []
    beta_list = [1e-4, 1e-3, 1e-2, 1e-1, 1, 1e1, 1e2, 1e3, 1e4]
    for beta in beta_list:
        print(f"\nTraining with beta = {beta}...")
        # Train model
        train_losses, test_losses, train_mses, train_klds = train_model(
            model, train_loader, test_loader, optimizer, device
        )
        rate.append(train_klds[-1])
        distortion.append(train_mses[-1])
    
    # Save rate and distortion to CSV file
    import csv
    with open('RD.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['MSE', 'KLD'])
        for mse, kld in zip(distortion, rate):
            writer.writerow([f'{mse:.4f}', f'{kld:.4f}'])
    print("\nRD data saved to 'RD.csv'")
    
    # Plot R(D) curve
    plot_RD_curve('RD.csv', 'imgs/RD/RD_curve.png')

if __name__ == "__main__":
    main()
    # plot_RD_curve()
