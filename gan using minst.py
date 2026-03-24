!pip install torch torchvision matplotlib

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

latent_dim = 100
batch_size = 64
num_epochs = 30
learning_rate = 0.0002

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

mnist_data = torchvision.datasets.MNIST(
    root='./data',
    train=True,
    transform=transform,
    download=True
)

data_loader = torch.utils.data.DataLoader(
    mnist_data,
    batch_size=batch_size,
    shuffle=True
)

class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 784),
            nn.Tanh()
        )

    def forward(self, z):
        output = self.net(z)
        return output.view(-1, 1, 28, 28)

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

generator = Generator().to(device)
discriminator = Discriminator().to(device)

criterion = nn.BCELoss()
g_optimizer = optim.Adam(generator.parameters(), lr=learning_rate)
d_optimizer = optim.Adam(discriminator.parameters(), lr=learning_rate)

for epoch in range(num_epochs):
    for batch_idx, (real_images, _) in enumerate(data_loader):

        real_images = real_images.to(device)
        current_batch_size = real_images.size(0)

        real_labels = torch.ones(current_batch_size, 1).to(device)
        fake_labels = torch.zeros(current_batch_size, 1).to(device)

        noise = torch.randn(current_batch_size, latent_dim).to(device)
        fake_images = generator(noise)

        d_real = discriminator(real_images)
        d_fake = discriminator(fake_images.detach())

        loss_real = criterion(d_real, real_labels)
        loss_fake = criterion(d_fake, fake_labels)

        d_loss = loss_real + loss_fake

        d_optimizer.zero_grad()
        d_loss.backward()
        d_optimizer.step()

        output = discriminator(fake_images)
        g_loss = criterion(output, real_labels)

        g_optimizer.zero_grad()
        g_loss.backward()
        g_optimizer.step()

        if batch_idx % 100 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}] | Batch {batch_idx} | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")

    if (epoch + 1) % 5 == 0:
        with torch.no_grad():
            test_noise = torch.randn(16, latent_dim).to(device)
            generated_samples = generator(test_noise).cpu()
            generated_samples = (generated_samples + 1) / 2

            fig, axes = plt.subplots(4, 4, figsize=(6,6))
            for i in range(16):
                axes[i//4, i%4].imshow(generated_samples[i].squeeze(), cmap='gray')
                axes[i//4, i%4].axis('off')
            plt.show()

print("✅ Training complete!")