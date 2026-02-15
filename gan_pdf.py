

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler



df = pd.read_csv("data.csv", encoding="latin1")



# change column name if different
x = df['no2'].dropna().values




r = 102303605

a_r = 0.5 * (r % 7)
b_r = 0.3 * (r % 5 + 1)

print("a_r =", a_r)
print("b_r =", b_r)


# Step 4: Transform x → z

z = x + a_r * np.sin(b_r * x)


# Step 5: Normalize

scaler = MinMaxScaler()
z_scaled = scaler.fit_transform(z.reshape(-1,1))

real_data = torch.FloatTensor(z_scaled)


# Step 6: Create Generator

class Generator(nn.Module):

    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(1,16),
            nn.ReLU(),

            nn.Linear(16,16),
            nn.ReLU(),

            nn.Linear(16,1)
        )

    def forward(self,x):
        return self.model(x)




class Discriminator(nn.Module):

    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(1,16),
            nn.ReLU(),

            nn.Linear(16,16),
            nn.ReLU(),

            nn.Linear(16,1),
            nn.Sigmoid()
        )

    def forward(self,x):
        return self.model(x)


# Step 8: Initialize

G = Generator()
D = Discriminator()

criterion = nn.BCELoss()

optimizer_G = torch.optim.Adam(G.parameters(), lr=0.001)
optimizer_D = torch.optim.Adam(D.parameters(), lr=0.001)




epochs = 3000
batch_size = 64

for epoch in range(epochs):

    idx = np.random.randint(0, real_data.shape[0], batch_size)
    real = real_data[idx]

    noise = torch.randn(batch_size,1)
    fake = G(noise)

    D_real = D(real)
    D_fake = D(fake)

    loss_real = criterion(D_real, torch.ones_like(D_real))
    loss_fake = criterion(D_fake, torch.zeros_like(D_fake))

    loss_D = loss_real + loss_fake

    optimizer_D.zero_grad()
    loss_D.backward()
    optimizer_D.step()


    noise = torch.randn(batch_size,1)
    fake = G(noise)

    D_fake = D(fake)

    loss_G = criterion(D_fake, torch.ones_like(D_fake))

    optimizer_G.zero_grad()
    loss_G.backward()
    optimizer_G.step()


    if epoch % 500 == 0:
        print(f"Epoch {epoch} Loss D: {loss_D.item()} Loss G: {loss_G.item()}")


# Step 10: Generate samples

noise = torch.randn(5000,1)

generated = G(noise).detach().numpy()

generated = scaler.inverse_transform(generated)
# save generated samples
generated_df = pd.DataFrame(generated, columns=["generated_z"])
generated_df.to_csv("generated_samples.csv", index=False)

# save histogram
plt.figure()
plt.hist(generated, bins=50, density=True)
plt.savefig("pdf_histogram.png")
plt.show()

# save KDE
plt.figure()
sns.kdeplot(generated.flatten())
plt.savefig("pdf_kde.png")
plt.show()


# Save results in results.txt

with open("results.txt", "w") as f:
    f.write("GAN PDF Assignment Results\n")
    f.write("--------------------------\n")

    f.write(f"Roll number = {r}\n")
    f.write(f"a_r = {a_r}\n")
    f.write(f"b_r = {b_r}\n")

    f.write("\nTraining Details:\n")
    f.write(f"Epochs = {epochs}\n")
    f.write(f"Batch size = {batch_size}\n")

    f.write("\nData Details:\n")
    f.write(f"Number of real samples = {len(z)}\n")
    f.write(f"Number of generated samples = {len(generated)}\n")

    f.write("\nOutput Files:\n")
    f.write("Histogram saved as pdf_histogram.png\n")
    f.write("KDE plot saved as pdf_kde.png\n")
    f.write("Generated samples saved as generated_samples.csv\n")

print("Results saved successfully in results.txt")

