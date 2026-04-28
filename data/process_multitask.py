from data.utils import get_encode_multi
from sklearn.model_selection import train_test_split
import numpy as np
from data.utils import scaffold_randomized_spliting


def load_dataset_random(name, seed=0):
    fs_name = name.replace('Tox_21', 'Tox21')
    all_smiles  = np.load(
        f'./data/raw_data/QSAR/refined_datasets/multitask/refined_{fs_name}_smiles.npy',
        allow_pickle=True,
    )
    list_labels = np.load(
        f'./data/raw_data/QSAR/refined_datasets/multitask/refined_{fs_name}_labels.npy',
        allow_pickle=True,
    )
    ratio = 0.1
    if name == 'refined_MUV':
        ratio = 0.2
    X_, X_test = train_test_split(np.arange(len(all_smiles)), test_size=ratio, random_state=seed)
    X_train, X_val = train_test_split(X_, test_size=ratio, random_state=seed)
    idx_train = X_train
    idx_val = X_val
    idx_test = X_test

    X_train = get_encode_multi(all_smiles[idx_train], list_labels[idx_train])
    X_val = get_encode_multi(all_smiles[idx_val], list_labels[idx_val])
    X_test = get_encode_multi(all_smiles[idx_test], list_labels[idx_test])


    trn  = X_train
    val  = X_val
    test = X_test

    print("Num_of_sample train_set={}, val_set={}, test_set={}".format(len(trn), len(val), len(test)))
    return trn, val, test

def load_dataset_scaffold(name='hiv', seed=0):

    fs_name = name.replace('Tox_21', 'Tox21')
    all_smiles  = np.load(
        f'./data/raw_data/QSAR/refined_datasets/multitask/refined_{fs_name}_smiles.npy',
        allow_pickle=True,
    )
    list_labels = np.load(
        f'./data/raw_data/QSAR/refined_datasets/multitask/refined_{fs_name}_labels.npy',
        allow_pickle=True,
    )


    trn_id, val_id, test_id = scaffold_randomized_spliting(all_smiles, random_seed=seed)

    X_train = get_encode_multi(all_smiles[trn_id], list_labels[trn_id])
    X_val = get_encode_multi(all_smiles[val_id], list_labels[val_id])
    X_test = get_encode_multi(all_smiles[test_id], list_labels[test_id])


    trn  = X_train
    val  = X_val
    test = X_test

    print("Num_of_sample train_set={}, val_set={}, test_set={}".format(len(trn), len(val), len(test)))
    return trn, val, test
