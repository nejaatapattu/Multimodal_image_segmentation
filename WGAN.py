import argparse
import os
import random
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.optim as optim
import torch.utils.data
import torchvision.datasets as dset
import torchvision.transforms as transforms
import torchvision.utils as vutils
import numpy as np

# Set random seed for reproducibility
manualSeed = 999
print("Random Seed: ", manualSeed)
random.seed(manualSeed)
torch.manual_seed(manualSeed)

# Root directory for dataset
dataroot = "data/KITTI-360/data_2d_raw/2013_05_28_drive_0000_sync/image_00/"

# Number of workers for dataloader
workers = 1
# Batch size during training
batch_size = 8
# Data size
image_size = (376, 1408)

# Number of image chanels
nc = 3
# Dimension of latent noise
nz = 64
# Number of generator features
ngf = 64
# Number of discriminator features
ndf = 64

# Training parameters
num_epochs = 50
lr = 1e-4
beta1 = 0.0
beta2 = 0.9
lambda_gp = 10
n_critic = 5

# custom weights initialization called on ``netG`` and ``netD``
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

# Generator code

class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        self.main = nn.Sequential(
            nn.ConvTranspose2d(nz, ngf*16, (6,22), 1, 0, bias=False),
            nn.BatchNorm2d(ngf*16),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf*16, ngf*8, 4, 2, 1),
            nn.BatchNorm2d(ngf*8),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf*8, ngf*4, 4, 2, 1),
            nn.BatchNorm2d(ngf*4),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf*4, ngf*2, 4, 2, 1),
            nn.BatchNorm2d(ngf*2),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf*2, ngf, 4, 2, 1),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf, ngf//2, 4, 2, 1),
            nn.BatchNorm2d(ngf//2),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf//2, nc, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, z):
        out = self.main(z)
        return out[:, :, :376, :]
    
# Discriminator code

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.main = nn.Sequential(
            nn.Conv2d(nc, ndf, 4, 2, 1),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(ndf, ndf*2, 4, 2, 1),
            nn.InstanceNorm2d(ndf*2, affine=True),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(ndf*2, ndf*4, 4, 2, 1),
            nn.InstanceNorm2d(ndf*4, affine=True),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(ndf*4, ndf*8, 4, 2, 1),
            nn.InstanceNorm2d(ndf*8, affine=True),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(ndf*8, ndf*16, 4, 2, 1),
            nn.InstanceNorm2d(ndf*16, affine=True),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(ndf*16, 1, (6,22), 1, 0)
        )

    def forward(self, x):
        return self.main(x).view(-1)

# Gradient penalty function

def gradient_penalty(critic, real, fake, device):
    b_size = real.size(0)

    epsilon = torch.rand(b_size, 1, 1, 1, device=device)
    interpolated = epsilon * real + (1 - epsilon) * fake
    interpolated.requires_grad_(True)

    mixed_scores = critic(interpolated)

    gradients = torch.autograd.grad(
        inputs=interpolated,
        outputs=mixed_scores,
        grad_outputs=torch.ones_like(mixed_scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradients = gradients.view(b_size, -1)
    gp = ((gradients.norm(2, dim=1) - 1) ** 2).mean()

    return gp

if __name__ == '__main__':
    
    # Directory arguments

    parser = argparse.ArgumentParser(description="A simple script using argparse to demonstrate variable retrieval.")
    
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Checkpoint dir (default: checkpoints).")
    parser.add_argument("--samples_dir", type=str, default="samples", help="Samples dir (default: checkpoints).")
    parser.add_argument("--model_filepath", type=str, default="", help="Model  filepath (default: \"\").")

    args = parser.parse_args()
    
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.samples_dir, exist_ok=True)

    # Create dataset and dataloader

    dataset = dset.ImageFolder(
        root=dataroot,
        transform=transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize((0.5,)*3, (0.5,)*3),
        ])
    )

    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size,
        shuffle=True, num_workers=workers
    )

    # Decide which device we want to run on
    device = torch.device("cuda:0" if (torch.cuda.is_available()) else "cpu")
    print(f"Running on device: {device}")

    # Create generator, discriminator, and optimizers

    netG = Generator().to(device)
    netD = Discriminator().to(device)

    netG.apply(weights_init)
    netD.apply(weights_init)

    optG = torch.optim.Adam(netG.parameters(), lr=lr, betas=(beta1, beta2))
    optC = torch.optim.Adam(netD.parameters(), lr=lr, betas=(beta1, beta2))

    # Fixed noise to track progress

    fixed_noise = torch.randn(64, nz, 1, 1, device=device)

    img_list = []
    G_losses = []
    D_losses = []
    iters = 0

    starting_epochs = 0

    if args.model_filepath:
        checkpoint = torch.load(args.model_filepath, weights_only=False)
        print("Loaded previous model")
        netG.load_state_dict(checkpoint['netG_state_dict'])
        netD.load_state_dict(checkpoint['netD_state_dict'])
        optG.load_state_dict(checkpoint['optG_state_dict'])
        optC.load_state_dict(checkpoint['optC_state_dict'])
        starting_epochs = checkpoint['epoch']
        print("Loaded previous model")

    print("Starting Training Loop...")
    
    # For each epoch
    for epoch in range(starting_epochs, num_epochs):
        for i, data in enumerate(dataloader):

            real = data[0].to(device)
            b_size = real.size(0)

            # Train Critic
            for _ in range(n_critic):
                noise = torch.randn(b_size, nz, 1, 1, device=device)
                fake = netG(noise)

                critic_real = netD(real).mean()
                critic_fake = netD(fake.detach()).mean()

                gp = gradient_penalty(netD, real, fake, device)

                lossC = -(critic_real - critic_fake) + lambda_gp * gp

                optC.zero_grad()
                lossC.backward()
                optC.step()

            # Train Generator
            noise = torch.randn(b_size, nz, 1, 1, device=device)
            fake = netG(noise)

            lossG = -netD(fake).mean()

            optG.zero_grad()
            lossG.backward()
            optG.step()

            # Print epoch progress
            if i % 50 == 0:
                print(f"[{epoch}/{num_epochs}] "
                    f"LossC: {lossC:.4f}, LossG: {lossG:.4f}")
            
            # Generate sample
            if i % 200 == 0:
                with torch.no_grad():
                    fake_fixed = netG(fixed_noise).detach().cpu()

                grid = vutils.make_grid(fake_fixed, padding=2, normalize=True)
                vutils.save_image(grid, f"{args.samples_dir}/fixed_samples_epoch{epoch}_iter{i}.png")
        
        # Save progress every 5 epochs

        if (epoch + 1) % 5 == 0:
            checkpoint = {
                "epoch": epoch,
                "netG_state_dict": netG.state_dict(),
                "netD_state_dict": netD.state_dict(),
                "optG_state_dict": optG.state_dict(),
                "optC_state_dict": optC.state_dict(),
            }

            torch.save(checkpoint, f"{args.checkpoint_dir}/wgan_gp_epoch_{epoch+1}.pth")    