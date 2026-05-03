import torch
from torch_geometric.loader import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from data_processor import get_esol_dataset
from model import SolubilityGNN
from torch.optim.lr_scheduler import ReduceLROnPlateau

def train(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.edge_attr, data.batch)
        loss = criterion(out.view(-1), data.y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset)

def test(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    preds = []
    targets = []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.edge_attr, data.batch)
            loss = criterion(out.view(-1), data.y.view(-1))
            total_loss += loss.item() * data.num_graphs
            preds.extend(out.view(-1).cpu().numpy())
            targets.extend(data.y.view(-1).cpu().numpy())
    return total_loss / len(loader.dataset), preds, targets

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    train_data, valid_data, test_data = get_esol_dataset()
    
    batch_size = 64
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    if len(train_data) > 0:
        num_node_features = train_data[0].num_node_features
        edge_dim = train_data[0].edge_attr.size(1)
    else:
        num_node_features = 12
        edge_dim = 6
        
    print(f"Number of node features: {num_node_features}, Edge features: {edge_dim}")

    model = SolubilityGNN(num_node_features=num_node_features, hidden_channels=128, edge_dim=edge_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=20, min_lr=0.00001)
    criterion = torch.nn.MSELoss()

    epochs = 300
    print("Starting training...")
    for epoch in range(1, epochs + 1):
        loss = train(model, train_loader, optimizer, criterion, device)
        val_loss, _, _ = test(model, valid_loader, criterion, device)
        scheduler.step(val_loss)
        
        if epoch % 10 == 0 or epoch == 1:
            print(f'Epoch: {epoch:03d}, Train Loss: {loss:.4f}, Val Loss: {val_loss:.4f}, LR: {optimizer.param_groups[0]["lr"]:.6f}')

    print("Training finished. Evaluating on test set...")
    test_loss, test_preds, test_targets = test(model, test_loader, criterion, device)
    print(f'Test MSE Loss: {test_loss:.4f}')

    model_path = 'solubility_gnn.pt'
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

    plt.figure(figsize=(8, 6))
    plt.scatter(test_targets, test_preds, alpha=0.5, color='blue')
    
    min_val = min(min(test_targets), min(test_preds))
    max_val = max(max(test_targets), max(test_preds))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    plt.xlabel('Experimental Solubility (log solubility)')
    plt.ylabel('Predicted Solubility')
    plt.title('Parity Plot - ESOL Dataset (AttentiveFP)')
    plt.grid(True)
    plt.savefig('parity_plot.png')
    print("Parity plot saved to parity_plot.png")

if __name__ == '__main__':
    main()
