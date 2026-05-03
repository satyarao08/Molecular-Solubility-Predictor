import torch
from torch_geometric.data import Data
from rdkit import Chem
import numpy as np
import pandas as pd
import os
import urllib.request

def atom_features(atom):

    return [
        atom.GetAtomicNum(),
        atom.GetDegree(),
        atom.GetFormalCharge(),
        int(atom.GetIsAromatic()),
        atom.GetNumRadicalElectrons(),
        atom.GetImplicitValence(),
        atom.GetExplicitValence(),
        atom.GetMass(),
        int(atom.IsInRing()),
        int(atom.GetHybridization() == Chem.rdchem.HybridizationType.SP),
        int(atom.GetHybridization() == Chem.rdchem.HybridizationType.SP2),
        int(atom.GetHybridization() == Chem.rdchem.HybridizationType.SP3),
    ]

def bond_features(bond):
    bt = bond.GetBondType()
    return [
        int(bt == Chem.rdchem.BondType.SINGLE),
        int(bt == Chem.rdchem.BondType.DOUBLE),
        int(bt == Chem.rdchem.BondType.TRIPLE),
        int(bt == Chem.rdchem.BondType.AROMATIC),
        int(bond.GetIsConjugated()),
        int(bond.IsInRing())
    ]

def smiles_to_graph(smiles, target=None):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    x = []
    for atom in mol.GetAtoms():
        x.append(atom_features(atom))
    x = torch.tensor(x, dtype=torch.float)

    edge_indices = []
    edge_attrs = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        b_feat = bond_features(bond)
        
        edge_indices += [[i, j], [j, i]]
        edge_attrs += [b_feat, b_feat]
    
    if len(edge_indices) > 0:
        edge_index = torch.tensor(edge_indices).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 6), dtype=torch.float)

    if target is not None:
        y = torch.tensor([target], dtype=torch.float)
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, smiles=smiles)
    else:
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, smiles=smiles)

def get_esol_dataset():
    csv_file = 'delaney-processed.csv'
    url = 'https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv'
    
    if not os.path.exists(csv_file):
        print(f"Downloading ESOL dataset from {url}...")
        urllib.request.urlretrieve(url, csv_file)
        
    print("Loading ESOL dataset...")
    df = pd.read_csv(csv_file)
    
    pyg_data_list = []
    
    print("Processing data into graphs...")
    for idx, row in df.iterrows():
        smiles = row['smiles']
        target = row['measured log solubility in mols per litre']
        data = smiles_to_graph(smiles, target)
        if data is not None:
            pyg_data_list.append(data)
            
    np.random.seed(123)
    indices = np.random.permutation(len(pyg_data_list))
    
    train_end = int(0.8 * len(pyg_data_list))
    valid_end = int(0.9 * len(pyg_data_list))
    
    train_list = [pyg_data_list[i] for i in indices[:train_end]]
    valid_list = [pyg_data_list[i] for i in indices[train_end:valid_end]]
    test_list = [pyg_data_list[i] for i in indices[valid_end:]]
    
    return train_list, valid_list, test_list

if __name__ == '__main__':
    train, valid, test = get_esol_dataset()
    print(f"Loaded {len(train)} training, {len(valid)} validation, {len(test)} test samples.")
    if len(train) > 0:
        print("Sample data:", train[0])
