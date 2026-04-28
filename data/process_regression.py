import os
import torch
import pandas as pd
from data.utils import get_encode
from sklearn.model_selection import train_test_split
import numpy as np
from data.utils import scaffold_randomized_spliting


def load_dataset_random(name, seed=0):
    # Load processed dataset 
    data = pd.read_csv(f'./data/raw_data/QSAR/refined_datasets/regression/refined_{name}.csv')
    all_smiles = data['smiles'].to_numpy()
    list_labels = data['measured'].to_numpy()
   
    X_, X_test = train_test_split(np.arange(len(all_smiles)), test_size=0.1, random_state=seed)
    X_train, X_val = train_test_split(X_, test_size=0.1, random_state=seed)
    idx_train = X_train
    idx_val = X_val
    idx_test = X_test

    
    X_train = get_encode(all_smiles[idx_train], list_labels[idx_train])
    X_val = get_encode(all_smiles[idx_val], list_labels[idx_val])
    X_test = get_encode(all_smiles[idx_test], list_labels[idx_test])
    
    trn  = X_train
    val  = X_val
    test = X_test

    print("Num_of_sample train_set={}, val_set={}, test_set={}".format(len(trn), len(val), len(test)))
    return trn, val, test

def load_dataset_scaffold(name='hiv', seed=0):

    data = pd.read_csv(f'./data/raw_data/QSAR/refined_datasets/regression/refined_{name}.csv')
    all_smiles = data['smiles'].to_numpy()
    list_labels = data['measured'].to_numpy()
   
    idx_train, idx_val, idx_test = scaffold_randomized_spliting(all_smiles, random_seed=seed)

    X_train = get_encode(all_smiles[idx_train], list_labels[idx_train])
    X_val = get_encode(all_smiles[idx_val], list_labels[idx_val])
    X_test = get_encode(all_smiles[idx_test], list_labels[idx_test])
   
    trn  = X_train
    val  = X_val
    test = X_test

    print("Num_of_sample train_set={}, val_set={}, test_set={}".format(len(trn), len(val), len(test)))
    return trn, val, test
