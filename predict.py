import torch
import argparse
from torch_geometric.data import Batch
from model import SolubilityGNN
from data_processor import smiles_to_graph

def predict_solubility(smiles, model_path='solubility_gnn.pt'):
    data = smiles_to_graph(smiles)
    if data is None:
        print(f"Error: Could not parse SMILES string '{smiles}'.")
        return None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_node_features = data.num_node_features
    edge_dim = data.edge_attr.size(1)
    model = SolubilityGNN(num_node_features=num_node_features, hidden_channels=128, edge_dim=edge_dim)
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except FileNotFoundError:
        print(f"Error: Model file '{model_path}' not found. Please run train.py first.")
        return None

    model.to(device)
    model.eval()

    batch = Batch.from_data_list([data]).to(device)

    with torch.no_grad():
        prediction = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        
    return prediction.item()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict molecular solubility from SMILES string.')
    parser.add_argument('smiles', type=str, nargs='?', help='SMILES string of the molecule')
    args = parser.parse_args()

    if args.smiles:
        smiles = args.smiles
        solubility = predict_solubility(smiles)
        if solubility is not None:
            print(f"SMILES: {smiles}")
            print(f"Predicted Solubility (log solubility): {solubility:.4f}")
    else:
        print("Interactive Mode. Type 'quit' or 'exit' to stop.")
        while True:
            smiles = input("Enter SMILES string: ").strip()
            if smiles.lower() in ['quit', 'exit']:
                break
            if not smiles:
                continue
            
            solubility = predict_solubility(smiles)
            if solubility is not None:
                print(f"Predicted Solubility (log solubility): {solubility:.4f}\n")
