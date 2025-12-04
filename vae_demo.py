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

    Reconstruction Loss: Binary Cross Entropy (treating pixels as Bernoulli)
    KL Divergence: Analytical KL between N(mu, sigma) and N(0, I)
    """
    sigma2 = torch.exp(logvar)
    BCE = F.binary_cross_entropy(reconstruction, x, reduction='sum')
    if not IS_WASSERSTEIN:
        KLD = 0.5 * torch.sum(mu.pow(2) + sigma2 - logvar - 1)
        return BCE + KLD, BCE, KLD
    else:
        Wasserstein2 = torch.sqrt(torch.sum((mu.pow(2) + (torch.sqrt(sigma2) - 1).pow(2))))
        return BCE + Wasserstein2, BCE, Wasserstein2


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
    train_bce = 0
    train_kld = 0

    for batch_idx, (data, _) in enumerate(train_loader):
        # Flatten images and move to device
        data = data.view(-1, INPUT_DIM).to(device)

        optimizer.zero_grad()

        # Forward pass
        reconstruction, mu, logvar = model(data)

        # Compute loss
        loss, bce, kld = loss_function(reconstruction, data, mu, logvar)

        # Backward pass
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        train_bce += bce.item()
        train_kld += kld.item()

    n_samples = len(train_loader.dataset)
    return train_loss / n_samples, train_bce / n_samples, train_kld / n_samples


def test_epoch(model, test_loader, device):
    """Evaluate on test set"""
    model.eval()
    test_loss = 0
    test_bce = 0
    test_kld = 0

    with torch.no_grad():
        for data, _ in test_loader:
            data = data.view(-1, INPUT_DIM).to(device)
            reconstruction, mu, logvar = model(data)
            loss, bce, kld = loss_function(reconstruction, data, mu, logvar)
            test_loss += loss.item()
            test_bce += bce.item()
            test_kld += kld.item()

    n_samples = len(test_loader.dataset)
    return test_loss / n_samples, test_bce / n_samples, test_kld / n_samples


def visualize_reconstruction(img_path, model, test_loader, device, n_images=10):
    """Visualize original images and their reconstructions"""
    model.eval()

    # Get a batch of test images
    data, _ = next(iter(test_loader))
    data = data[:n_images]

    with torch.no_grad():
        data_flat = data.view(-1, INPUT_DIM).to(device)
        reconstruction, _, _ = model(data_flat)
        reconstruction = reconstruction.view(-1, 1, 28, 28).cpu()

    # Plot
    fig, axes = plt.subplots(2, n_images, figsize=(15, 3))

    for i in range(n_images):
        # Original
        axes[0, i].imshow(data[i].squeeze(), cmap='gray')
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Original', fontsize=12)

        # Reconstruction
        axes[1, i].imshow(reconstruction[i].squeeze(), cmap='gray')
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Reconstructed', fontsize=12)

    plt.tight_layout()
    plt.savefig(img_path+'reconstruction.png', dpi=150, bbox_inches='tight')
    plt.show()


def generate_samples(img_path, model, device, n_samples=20):
    """Generate new samples from the model"""
    model.eval()

    with torch.no_grad():
        samples = model.sample(n_samples, device)
        samples = samples.view(-1, 1, 28, 28).cpu()

    # Plot in a grid
    n_rows = 4
    n_cols = 5
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10, 8))

    for i, ax in enumerate(axes.flat):
        if i < n_samples:
            ax.imshow(samples[i].squeeze(), cmap='gray')
        ax.axis('off')

    plt.suptitle('Generated Samples from VAE', fontsize=14)
    plt.tight_layout()
    plt.savefig(img_path+'generated_samples.png', dpi=150, bbox_inches='tight')
    plt.show()


def visualize_latent_space(img_path, model, test_loader, device):
    """Visualize the 2D latent space (only works well with latent_dim=2)"""
    model.eval()

    latents = []
    labels = []

    with torch.no_grad():
        for data, label in test_loader:
            data = data.view(-1, INPUT_DIM).to(device)
            mu, _ = model.encode(data)
            latents.append(mu.cpu().numpy())
            labels.append(label.numpy())

    latents = np.concatenate(latents, axis=0)
    labels = np.concatenate(labels, axis=0)

    # If latent dim > 2, use first two dimensions
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(latents[:, 0], latents[:, 1], c=labels, cmap='tab10', alpha=0.5, s=5)
    plt.colorbar(scatter, label='Digit')
    plt.xlabel('Latent Dimension 1')
    plt.ylabel('Latent Dimension 2')
    plt.title('Latent Space Visualization (First 2 Dimensions)')
    plt.savefig(img_path+'latent_space.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_training_curves(img_path, train_losses, test_losses, train_bces, train_klds):
    """Plot training curves"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Total loss
    axes[0].plot(train_losses, label='Train')
    axes[0].plot(test_losses, label='Test')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Total Loss (BCE + KLD)')
    axes[0].legend()
    axes[0].grid(True)

    # BCE
    axes[1].plot(train_bces, label='Train BCE')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('BCE Loss')
    axes[1].set_title('Reconstruction Loss (BCE)')
    axes[1].legend()
    axes[1].grid(True)

    # KLD
    axes[2].plot(train_klds, label='Train KLD')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('KL Divergence')
    axes[2].set_title('KL Divergence')
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig(img_path+'training_curves.png', dpi=150, bbox_inches='tight')
    plt.show()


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
    train_bces = []
    train_klds = []

    # Training loop
    print("\nStarting training...")
    for epoch in range(1, EPOCHS + 1):
        # Train
        train_loss, train_bce, train_kld = train_epoch(model, train_loader, optimizer, device)

        # Test
        test_loss, test_bce, test_kld = test_epoch(model, test_loader, device)

        # Store history
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_bces.append(train_bce)
        train_klds.append(train_kld)

        # Print progress
        print(f"Epoch {epoch:3d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} (BCE: {train_bce:.4f}, KLD: {train_kld:.4f}) | "
              f"Test Loss: {test_loss:.4f}")

    print("\nTraining complete!")
    
    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_losses': train_losses,
        'test_losses': test_losses,
        'train_bces': train_bces,
        'train_klds': train_klds,
    }, 'vae_mnist.pth')
    print("Model saved to 'vae_mnist.pth'")
    
    return train_losses, test_losses, train_bces, train_klds


def find_digit_images(model, test_loader, digit1, digit2, device):
    """Find specific digit images from test dataset"""
    model.eval()
    found_digit1 = None
    found_digit2 = None
    z1_list = []
    z2_list = []
    
    with torch.no_grad():
        for data, labels in test_loader:
            data = data.view(-1, INPUT_DIM).to(device)
            
            # Get latent vectors for all images in batch
            mu, logvar = model.encode(data)
            z = model.reparameterize(mu, logvar)
            
            # Find images of the specified digits
            for i in range(len(labels)):
                label = labels[i].item()
                if label == digit1 and found_digit1 is None:
                    found_digit1 = data[i:i+1]
                    z1_list.append(mu[i:i+1])
                elif label == digit2 and found_digit2 is None:
                    found_digit2 = data[i:i+1]
                    z2_list.append(mu[i:i+1])
                
                # Break if we found both digits
                if found_digit1 is not None and found_digit2 is not None:
                    break
            
            if found_digit1 is not None and found_digit2 is not None:
                break
    
    if found_digit1 is None or found_digit2 is None:
        raise ValueError(f"Could not find both digits {digit1} and {digit2} in test dataset")
    
    return found_digit1, found_digit2, z1_list[0], z2_list[0]


def interpolate_latent_space(z1, z2, num_steps=10):
    """Perform linear interpolation between two latent vectors"""
    # Create interpolation weights
    alphas = torch.linspace(0, 1, num_steps)
    
    # Perform interpolation
    interpolated_z = []
    for alpha in alphas:
        z_interp = (1 - alpha) * z1 + alpha * z2
        interpolated_z.append(z_interp)
    
    return torch.cat(interpolated_z, dim=0), alphas


def visualize_interpolation(img_path, model, test_loader, device, digit1=3, digit2=9, num_steps=10):
    """Visualize interpolation between two digits in latent space"""
    print(f"\nGenerating interpolation between digit {digit1} and digit {digit2}...")
    
    model.eval()
    
    # Find images of the specified digits
    img1, img2, z1, z2 = find_digit_images(model, test_loader, digit1, digit2, device)
    
    # Perform interpolation
    interpolated_z, alphas = interpolate_latent_space(z1, z2, num_steps)
    
    # Decode interpolated latent vectors
    with torch.no_grad():
        interpolated_images = model.decode(interpolated_z)
    
    # Convert to numpy for plotting
    interpolated_images = interpolated_images.view(-1, 1, 28, 28).cpu()
    
    # Create the plot
    fig, axes = plt.subplots(1, num_steps, figsize=(20, 6))

    # Plot interpolated images
    for i in range(num_steps):
        axes[i].imshow(interpolated_images[i].squeeze(), cmap='gray')
        axes[i].axis('off')
        axes[i].set_title(f'α={alphas[i]:.2f}', fontsize=20)

    plt.suptitle(f'Latent Space Interpolation: {digit1} → {digit2}', fontsize=25, y=0.98)
    plt.tight_layout()
    
    # Save the plot
    filename = f'{img_path}interpolation_{digit1}_to_{digit2}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"Interpolation visualization saved to '{filename}'")


def generate_visualizations(model, test_loader, device, train_losses=None, test_losses=None, train_bces=None, train_klds=None):
    """Generate all visualizations"""
    print("\nGenerating visualizations...")
    
    # Create imgs directory if it doesn't exist
    os.makedirs('imgs', exist_ok=True)
    os.makedirs('imgs/KLD', exist_ok=True)
    os.makedirs('imgs/W_distance', exist_ok=True)
    
    if not IS_WASSERSTEIN:
        img_path = 'imgs/KLD/'
    else:
        img_path = 'imgs/W_distance/'
    
    # Plot training curves if training history is available
    if train_losses and test_losses and train_bces and train_klds:
        plot_training_curves(img_path, train_losses, test_losses, train_bces, train_klds)
    
    # Visualize reconstructions
    visualize_reconstruction(img_path, model, test_loader, device)
    
    # Generate new samples
    generate_samples(img_path, model, device)
    
    # Visualize latent space
    visualize_latent_space(img_path, model, test_loader, device)
    
    visualize_interpolation(img_path, model, test_loader, device, 1, 6, 10)
    
    print("\nAll visualizations saved to 'imgs/' directory!")


def main():
    """Main function with training/loading option"""
    parser = argparse.ArgumentParser(description='VAE on MNIST')
    parser.add_argument('--train', action='store_true', 
                       help='Train model from scratch')
    parser.add_argument('--model-path', type=str, default='vae_mnist.pth',
                       help='Path to saved model file')
    parser.add_argument('--no-viz', action='store_true',
                       help='Skip visualization generation')
    parser.add_argument('--w_distance', action='store_true',
                       help='choose Wasserstein-2 distance instead of KL Divergence')
    
    args = parser.parse_args()
    global IS_WASSERSTEIN
    if args.w_distance:
        IS_WASSERSTEIN = True
    else:
        IS_WASSERSTEIN = False
        
    print("=" * 60)
    print("Vanilla VAE on MNIST")
    print("=" * 60)
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Latent Dimension: {LATENT_DIM}")
    print(f"Hidden Dimension: {HIDDEN_DIM}")
    print(f"Model Path: {args.model_path}")
    print("=" * 60)

    # Load data
    train_loader, test_loader = get_data_loaders(BATCH_SIZE)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    # Initialize or load model
    if args.train:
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
        
        # Train model
        train_losses, test_losses, train_bces, train_klds = train_model(
            model, train_loader, test_loader, optimizer, device
        )
        
    else:
        print("\n=== INFERENCE MODE ===")
        try:
            # Load trained model
            model, train_losses, test_losses = load_model(args.model_path, device)
            
            # Try to load additional training history if available
            try:
                checkpoint = torch.load(args.model_path, map_location=device)
                train_bces = checkpoint.get('train_bces', [])
                train_klds = checkpoint.get('train_klds', [])
            except:
                train_bces = []
                train_klds = []
                
        except FileNotFoundError:
            print(f"No trained model found at '{args.model_path}'")
            print("Please train the model first using: python vae_demo.py --train")
            return


    # Generate visualizations
    if not args.no_viz:
        generate_visualizations(
            model, test_loader, device, 
            train_losses, test_losses, train_bces, train_klds
        )
    else:
        print("\nVisualization generation skipped (--no-viz flag used)")


if __name__ == "__main__":
    main()

