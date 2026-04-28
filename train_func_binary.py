# Import Python libraries
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.autograd import Variable
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from torch import Tensor
import time
import pickle
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score
from sklearn import metrics
from sklearn import metrics
from sklearn.metrics import matthews_corrcoef, accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.metrics import roc_auc_score, average_precision_score, cohen_kappa_score, balanced_accuracy_score

##########################################################################################                 
###                  DEFINE TRAINING, VALIDATION, AND TEST FUNCTION                    ###           
##########################################################################################
# Training Function
def train_funct(epoch, model, optimizer, criterion, train_loader, tasks=None):
    model.train()
    train_loss = 0
    start_time = time.time()
    for batch_idx, batch in enumerate(train_loader):
        data       = batch.to(device)
        labels     = batch.y.to(device).float() # Chứa label của 12 task
        outputs = model(data)[0]
        #------------------- 
        optimizer.zero_grad()
        #------------------- 

        avg_loss = criterion(outputs.view_as(labels), labels)  

        avg_loss.backward()
        train_loss += avg_loss.item() #(loss.item is the average loss of training batch)
        optimizer.step() 

    #------------------- 
    print('====> Epoch: {}, training time {},  Average Train Loss: {:.4f}'.format(epoch, time.time() - start_time, train_loss / len(train_loader)))
    train_loss = (train_loss / len(train_loader.dataset) )

    return train_loss

##########################################################################################
# Validation Function
def validate(epoch, model, criterion, val_loader, tasks=None):
    model.eval()
    validation_loss = 0
   
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            data       = batch.to(device)
            labels     = batch.y.to(device).float() # Chứa label của 12 task
            outputs = model(data)[0].view_as(labels)
            avg_loss = criterion(outputs, labels)  
            validation_loss += avg_loss.item() #(loss.item is the average loss of training batch)
        
    print('====> Epoch: {} Average Validation Loss: {:.4f}'.format(epoch, validation_loss / len(val_loader)))
    validation_loss = (validation_loss / len(val_loader.dataset) )
    # perform = get_performace(y_label_list, y_pred_list, tasks)

    return validation_loss
    
# ##########################################################################################
# Test Function
def test(current_iter, model, criterion, test_loader, tasks=None):
    model.eval()
    test_loss = 0
    pred = []
    labels_ = []
    smiles = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):

            data       = batch.to(device)
            labels     = batch.y.to(device).float() # Chứa label của 12 task
           
            outputs = model(data)[0].view_as(labels)
            smiles.append(batch.smiles)
            labels_.append(labels.detach().cpu().numpy())
            pred.append(outputs.detach().cpu().numpy())
            avg_loss = criterion(outputs, labels) 
            test_loss += avg_loss.item()
    pred = np.concatenate(pred, axis=0).tolist()
    labels_ = np.concatenate(labels_, axis=0).tolist()
    # if test:
    #     np.save(f'{path_save}/probs.npy', pred)
    #     np.save(f'{path_save}/labels.npy', labels_)

    test_loss = (test_loss / len(test_loader.dataset) )
    
    print("Performance of model at epoch {} on test dataset:  {}".format(current_iter, test_loss))
    return test_loss, pred, labels_

