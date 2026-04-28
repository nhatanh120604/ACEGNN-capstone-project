# Import Python libraries
import torch
import numpy as np
import time
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score
from sklearn import metrics
from sklearn import metrics
from sklearn.metrics import matthews_corrcoef, accuracy_score, confusion_matrix
from sklearn.metrics import roc_auc_score, cohen_kappa_score, balanced_accuracy_score

def get_loss_task(criterion, num_classes_tasks, probs, labels, device):
    total_loss = 0
    for t_id in range(num_classes_tasks):
        y_pred = probs[t_id] # output of each task
        y_label = labels[:, t_id].reshape(-1) # keep 1D even when batch size is 1
        valid_mask = (y_label == 0) | (y_label == 1)
        if valid_mask.sum().item() == 0:
            continue

        y_pred = y_pred[valid_mask]
        y_label = y_label[valid_mask]

        loss = criterion(y_pred.view(-1).squeeze(), y_label.squeeze())
        total_loss += loss
    total_loss = total_loss/num_classes_tasks
    return total_loss

def get_prob_task(num_classes_tasks, probs, labels, device):
    prob_list = []
    label_list = []
    for t_id in range(num_classes_tasks):
        y_pred = probs[t_id] # output of each task
        y_label = labels[:, t_id].reshape(-1) # keep 1D even when batch size is 1
        valid_mask = (y_label == 0) | (y_label == 1)
        if valid_mask.sum().item() == 0:
            continue

        y_pred = y_pred[valid_mask]
        y_label = y_label[valid_mask]
        # print(sum(y_label.detach().cpu().view_as(y_label).numpy().tolist()))
        prob_list.append(y_pred.detach().cpu().view_as(y_label).numpy().tolist())
        label_list.append(y_label.detach().cpu().numpy().tolist())
    return prob_list, label_list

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
        outputs = model(data)
        #-------------------
        optimizer.zero_grad()
        #-------------------

        avg_loss = get_loss_task(criterion, len(tasks), outputs, labels, device)

        avg_loss.backward()
        train_loss += avg_loss.item() #(loss.item is the average loss of training batch)
        optimizer.step()

    #-------------------
    print('====> Epoch: {}, training time {},  Average Train Loss: {:.4f}'.format(epoch, time.time() - start_time, train_loss / len(train_loader)))
    train_loss = (train_loss / len(train_loader.dataset) )

    return train_loss

##########################################################################################
# Validation Function
def validate(epoch, model, criterion, val_loader, tasks):
    model.eval()
    validation_loss = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            data       = batch.to(device)
            labels     = batch.y.to(device).float() # Chứa label của 12 task
            outputs = model(data)

            avg_loss = get_loss_task(criterion, len(tasks), outputs, labels, device)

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
    preds = [[]for i in range(len(tasks))]
    labels_ = [[]for i in range(len(tasks))]

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):

            data       = batch.to(device)
            labels     = batch.y.to(device).float() # Chứa label của 12 task

            outputs = model(data)
            pred_list, label_list = get_prob_task(len(tasks), outputs, labels, device) # Chưa predict của 5 task

            avg_loss =  get_loss_task(criterion, len(tasks), outputs, labels, device)
            test_loss += avg_loss.item()
            for i in range(len(tasks)):
                if len(label_list[i]) != 0:
                    preds[i] = preds[i] + pred_list[i]
                    labels_[i] = labels_[i] + label_list[i]

    test_loss = (test_loss / len(test_loader.dataset) )
    # perform = get_performace(labels_, preds, tasks)
    # if test:
    #     np.save(f'{path_save}/probs.npy', preds)
    #     np.save(f'{path_save}/labels.npy', labels_)

    print("Performance of model at epoch {} on test dataset:  {}".format(current_iter, test_loss))
    return test_loss, preds, labels_

