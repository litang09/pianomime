import network
from dataset import read_dataset
import torch
import torch.nn as nn
import numpy as np
from tqdm.auto import tqdm
import time
import sys

device = torch.device('cuda')

if __name__ == '__main__':
    dataset_path = "dataset_h0_midi_mini.zarr"

    device = torch.device('cuda')
    # create dataloader, each sample is (obs (88, 1), sdf (88,))
    train_loader, test_loader = read_dataset(dataset_path=dataset_path, train_split=0.2)

    # create network object, decoder outputs the SDF at all 88 key positions
    ae = network.Autoencoder(
        latent_dim=16,
    ).to(device)

    # Path to a checkpoint trained by train_sdf_ae.py (dense SDF version)
    ckpt_path = "vae/ckpts/checkpoint_AE-dense.ckpt"
    state_dict = torch.load(ckpt_path, map_location='cuda')
    ae.load_state_dict(state_dict)

    num_epochs = 20

    # Standard ADAM optimizer
    optimizer = torch.optim.AdamW(
        params=ae.parameters(),
        lr=1e-3, weight_decay=1e-6)

    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)

    min_loss = 1000000
    with tqdm(range(num_epochs), desc='Epoch') as tglobal:
        for epoch_idx in tglobal:
            if epoch_idx % 1 == 0:
                # Test
                with torch.no_grad():
                    test_loss = list()
                    for x, sdf in test_loader:
                        x = x.to(device)
                        sdf = sdf.to(device)
                        z, sdf_hat = ae.forward_without_sampling(x)
                        loss = nn.functional.mse_loss(sdf_hat, sdf)
                        test_loss.append(loss.item())
                    print("Test loss:", np.mean(test_loss))

    print("Done!")
