import csv
import os
import torch.utils.data as data
from pathlib import Path
from tqdm import tqdm
import torch 
from torchmetrics.classification import MulticlassConfusionMatrix
import re
from torchvision import transforms
from torch.utils.data import DataLoader
from torch import optim
import torch.nn as nn
from torchmetrics.classification import MulticlassF1Score, MulticlassPrecision, MulticlassRecall
import matplotlib.pyplot as plt
import seaborn as sns
print(torch.cuda.is_available())
import numpy as np
class LSTMDataset(data.Dataset):
    def __init__ (self, path, window_size, mean, std):
        self.path = path
        self.mean = mean
        self.std = std
        self.window_size = window_size
        self.X = []
        self.y = []
        for f in os.listdir(self.path):
            fname = f.lower()
            if 'normal' in fname:   class_id = 0
            elif 'dos' in fname:    class_id = 1
            elif 'fuzzy' in fname:  class_id = 2
            elif 'gear' in fname:   class_id = 3
            elif 'rpm' in fname:    class_id = 4
            else:                   class_id = 0
            filepath = os.path.join(self.path, f)
            with open (filepath, mode = 'r', newline='') as f:
                rows = list(csv.reader(f))
            X = []
            y = []
            for row in rows:
                can_id = int(row[1],16) 
                dlc    = int(row[2])
                data   = [int(x, 16) for x in row[3:11]]
                dt     = float(row[12])
                X.append([ can_id, dlc, *data, dt])
                y.append(class_id) 

            for i in range(len(X) - window_size + 1):
                self.X.append(X[i:i + window_size ])
                self.y.append(y[i+window_size-1])
        self.lenght = len(self.X)
        self.files  = []
    def __len__(self):
        return self.lenght
    
    def __getitem__(self, i):
        x = torch.tensor(self.X[i], dtype = torch.float32)
        if self.mean is not None:               
            x = (x - self.mean) / (self.std + 1e-8)
        y = torch.tensor(self.y[i], dtype=torch.long)
        return x,y

from test import compute_stats

mean, std = compute_stats('splited_data/train')

test_ds = LSTMDataset('splited_data/test',30, mean=mean, std=std)


loader  = DataLoader(test_ds, batch_size=512, pin_memory=True)

class_counts = np.bincount(test_ds.y) 

from LSTM_model import LSTM_model
num_classes = 5
device = 'cuda'


test_f1_metric = MulticlassF1Score(num_classes=num_classes, average='macro').to(device)
test_recall = MulticlassRecall(num_classes=num_classes, average='macro').to(device)
test_precision = MulticlassPrecision(num_classes=num_classes, average='macro').to(device)


cm_metric = MulticlassConfusionMatrix(num_classes=5).to(device)

epochs = 5
model = LSTM_model().to(device)
loss_function = nn.CrossEntropyLoss()

ckpt = torch.load("2_with_dropout.pt", map_location=device)
model.load_state_dict(ckpt["state_dict"])
model.eval()


val_total,   val_loss_sum   = 0, 0.0
test_f1_metric.reset()
test_recall.reset()
test_precision.reset()
train_total = 0
train_loss_sum = 0.0
test_tqdm = tqdm(loader, leave=True)
with torch.no_grad(): 
    for x_train, y_train in test_tqdm:
        batch_size = y_train.size(0)
    
        x_train = x_train.to(device, non_blocking=True)
        y_train = y_train.to(device, non_blocking=True)
    
        predict = model(x_train)
        loss = loss_function(predict, y_train)

        predicted_class = predict.argmax(dim =1)
        train_total += batch_size

        test_f1_metric.update(predicted_class, y_train)
        test_recall.update(predicted_class, y_train)
        test_precision.update(predicted_class, y_train)

        cm_metric.update(predicted_class, y_train)

        train_loss_sum += loss.item() * batch_size
        train_loss_mean = train_loss_sum / train_total 
        test_tqdm.set_description(f"Lossmean = {train_loss_mean:.3f}")
    
    current_recall = test_recall.compute().item()
    current_f1 = test_f1_metric.compute().item()
    current_precision_test = test_precision.compute().item()
    cm = cm_metric.compute().cpu().numpy()
    cm_metric.reset()
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'DoS', 'Fuzzy', 'Gear', 'RPM'],
                yticklabels=['Normal', 'DoS', 'Fuzzy', 'Gear', 'RPM'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.show()
    
    print(f'f1_test = {current_f1:.3f} recall_test = {current_recall:.3f}, precision_train = {current_precision_test:.3f}\n ')

