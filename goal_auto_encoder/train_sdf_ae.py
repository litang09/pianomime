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
    dataset_path = sys.argv[1]

    device = torch.device('cuda')
    # create dataloader, each sample is (obs (88, 1), sdf (88,))
    train_loader, test_loader = read_dataset(dataset_path=dataset_path, train_split=0.8, batch_size=1024)

    # create network object, decoder outputs the SDF at all 88 key positions
    ae = network.Autoencoder(
        latent_dim=16,
    ).to(device)

    num_epochs = 3000

    # Standard ADAM optimizer
    # Note that EMA parametesr are not optimized
    optimizer = torch.optim.AdamW(
        params=ae.parameters(),
        lr=1e-3, weight_decay=1e-6)

    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)

    run_name = f"AE-{dataset_path.split('.')[0]}-{time.time()}"

    min_loss = 1000000
    with tqdm(range(num_epochs), desc='Epoch') as tglobal:
        # epoch loop
        for epoch_idx in tglobal:
            epoch_loss = list()
            # batch loop
            with tqdm(train_loader, desc='Batch', leave=False) as tepoch:
                for x, sdf in tepoch:
                    # device transfer
                    x = x.to(device)
                    sdf = sdf.to(device)
                    z, sdf_hat = ae(x)

                    # dense SDF regression over all 88 query positions
                    loss = nn.functional.mse_loss(sdf_hat, sdf)
                    loss += ae.encoder.reg * 1e-3

                    # optimize
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()

                    # logging
                    loss_cpu = loss.item()
                    epoch_loss.append(loss_cpu)
                    tepoch.set_postfix(loss=loss_cpu)
            tglobal.set_postfix(loss=np.mean(epoch_loss))
            lr_scheduler.step()
            # Test every epoch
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
                if np.mean(test_loss) < min_loss:
                    min_loss = np.mean(test_loss)
                    model_state_dict = ae.state_dict()

                    # Specify the path to save the model's weights
                    model_weights_path = 'vae/ckpts/checkpoint_{}.ckpt'.format(run_name)

                    # Save the model's weights to the specified path
                    torch.save(model_state_dict, model_weights_path)
                    print("Saved checkpoint at epoch {}".format(epoch_idx))


    print("Done!")
