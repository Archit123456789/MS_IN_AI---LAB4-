'''

import torch

def train_model(model, X_train, y_train, epochs=200, learning_rate=0.001):

    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=learning_rate
    )

    losses = []

    for epoch in range(epochs):

        predictions = model(X_train)

        loss = criterion(predictions, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return losses, model
        
'''