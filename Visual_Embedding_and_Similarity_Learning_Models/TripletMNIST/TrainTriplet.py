import torch
import numpy as np

def train(train_loader, val_loader, model, loss_fn, optimizer, scheduler, n_epochs, cuda, log_interval):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    for epoch in range(0, n_epochs):
        model.train()
        losses = []
        total_loss = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()

            x1 = data[0].to(device)
            x2 = data[1].to(device)
            x3 = data[2].to(device)

            outputs = model(x1, x2, x3)
            loss = loss_fn(outputs[0], outputs[1], outputs[2])

            losses.append(loss.item())
            total_loss += loss.item()

            loss.backward()
            optimizer.step()

            if batch_idx % log_interval == 0:
                message = 'Train: [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                    batch_idx * len(x1),
                    len(train_loader.dataset),
                    100. * batch_idx / len(train_loader),
                    np.mean(losses)
                )
                print(message)
                losses = []

        total_loss /= (batch_idx + 1)
        scheduler.step()

        message = 'Epoch: {}/{}. Train set: Average loss: {:.4f}'.format(
            epoch + 1, n_epochs, total_loss
        )

        val_loss = test_epoch(val_loader, model, loss_fn)
        val_loss /= len(val_loader)

        message += '\nEpoch: {}/{}. Validation set: Average loss: {:.4f}'.format(
            epoch + 1, n_epochs, val_loss
        )
        print(message)

def test_epoch(val_loader, model, loss_fn):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with torch.no_grad():
        model.eval()
        val_loss = 0

        for batch_idx, (data, target) in enumerate(val_loader):
            x1 = data[0].to(device)
            x2 = data[1].to(device)
            x3 = data[2].to(device)

            outputs = model(x1, x2, x3)
            loss_outputs = loss_fn(outputs[0], outputs[1], outputs[2])
            val_loss += loss_outputs.item()

    return val_loss