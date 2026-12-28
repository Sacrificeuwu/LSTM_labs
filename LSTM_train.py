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
from torch_focalloss import MultiClassFocalLoss
print(torch.cuda.is_available())
import numpy as np
# class LSTMDataset(data.Dataset):
#     def __init__ (self, path, window_size, mean, std):
#         self.path = path
#         self.mean = mean
#         self.std = std
#         self.window_size = window_size
#         self.X = []
#         self.y = []
#         for f in os.listdir(self.path):
#             fname = f.lower()
#             if 'normal' in fname:   class_id = 0
#             elif 'dos' in fname:    class_id = 1
#             elif 'fuzzy' in fname:  class_id = 2
#             elif 'gear' in fname:   class_id = 3
#             elif 'rpm' in fname:    class_id = 4
#             else:                   class_id = 0
#             filepath = os.path.join(self.path, f)
#             with open (filepath, mode = 'r', newline='') as f:
#                 rows = list(csv.reader(f))
#             X = []
#             y = []
#             for row in rows:
#                 can_id = int(row[1], 16) 
#                 dlc    = int(row[2])
#                 data   = [int(x, 16) for x in row[3:11]]
#                 dt     = float(row[12])
#                 X.append([can_id,  dlc, *data, dt])
#                 y.append(class_id) 

#             for i in range(len(X) - window_size + 1):
#                 self.X.append(X[i:i + window_size ])
#                 self.y.append(y[i+window_size-1])
#         self.lenght = len(self.X)
#         self.files  = []
#     def __len__(self):
#         return self.lenght
    
#     def __getitem__(self, i):
#         x = torch.tensor(self.X[i], dtype = torch.float32)
#         if self.mean is not None:               
#             x = (x - self.mean) / (self.std + 1e-8)
#         y = torch.tensor(self.y[i], dtype=torch.long)
#         return x,y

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
                can_id = int(row[1], 16) 
                dlc    = int(row[2])
                data   = [int(x, 16) for x in row[3:11]]
                dt     = float(row[12])
                X.append([can_id,  dlc, *data, dt])
                y.append(class_id) 

            for i in range(len(X) - window_size + 1):
                self.X.append(X[i:i + window_size ])
                self.y.append(y[i+window_size-1])
        self.X = torch.tensor(self.X, dtype=torch.float32)
        self.y = torch.tensor(self.y, dtype=torch.long)
        if mean is not None:
            self.X = (self.X - mean) / (std + 1e-8)
            
        self.lenght = len(self.X)
        self.files  = []
    def __len__(self):
        return self.lenght
    
    def __getitem__(self, i):
        return self.X[i], self.y[i]


from test import compute_stats

mean, std = compute_stats('splited_data/train')

train_ds = LSTMDataset('splited_data/train', 15, mean=mean, std=std)
val_ds = LSTMDataset('splited_data/val',15, mean=mean, std=std)


loader  = DataLoader(train_ds, batch_size=512, shuffle=True, pin_memory=True)
loader_val  = DataLoader(val_ds, batch_size=512, shuffle=False, pin_memory=True)


from LSTM_model import LSTM_model
num_classes = 5
device = 'cuda'

class_weights = torch.tensor([1.0, 0.5, 0.5, 1.0, 1.0]).to(device) 

train_f1_metric = MulticlassF1Score(num_classes=num_classes, average='macro').to(device)
val_f1_metric   = MulticlassF1Score(num_classes=num_classes, average='macro').to(device)
train_recall = MulticlassRecall(num_classes=num_classes, average='macro').to(device)
val_recall   = MulticlassRecall(num_classes=num_classes, average='macro').to(device)
train_precision = MulticlassPrecision(num_classes=num_classes, average='macro').to(device)
val_precision   = MulticlassPrecision(num_classes=num_classes, average='macro').to(device)

cm_metric = MulticlassConfusionMatrix(num_classes=5).to(device)

epochs = 30
model = LSTM_model().to(device)
optimizer = optim.AdamW(params=model.parameters(), lr=1e-3, weight_decay=1e-2)
# loss_function = MultiClassFocalLoss(
#     gamma=2.0, 
#     weight=class_weights.to(device), 
#     reduction='mean'
# )

from loss_function import MyFocalLoss

loss_function = MyFocalLoss(
    gamma=2.0, 
    weight=class_weights.to(device), 
    label_smoothing=0.1
)

loss_function = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.3)


# ckpt = torch.load("checkpoint.pt", map_location=device)
# model.load_state_dict(ckpt["state_dict"])
# optimizer.load_state_dict(ckpt["optimizer_state"])
# scheduler.load_state_dict(ckpt["scheduler_state"])
# start_epoch = ckpt["epoch"]

best_val_loss = float('inf')
patience = 3
epochs_no_improve = 0
min_delta = 1e-4
for i in range (epochs):
    val_total,   val_loss_sum   = 0, 0.0
    train_f1_metric.reset()
    val_f1_metric.reset()
    train_precision.reset()
    train_recall.reset()
    val_precision.reset()
    val_recall.reset()
    train_total = 0
    train_loss_sum = 0.0
    train_tqdm = tqdm(loader, leave=True)
    model.train()
    for x_train, y_train in train_tqdm:
        batch_size = y_train.size(0)
    
        x_train = x_train.to(device, non_blocking=True)
        y_train = y_train.to(device, non_blocking=True)
    
        predict = model(x_train)
        loss = loss_function(predict, y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        predicted_class = predict.argmax(dim =1)
        train_total += batch_size

        train_f1_metric.update(predicted_class, y_train)
        train_recall.update(predicted_class, y_train)
        train_precision.update(predicted_class, y_train)


        train_loss_sum += loss.item() * batch_size
        train_loss_mean = train_loss_sum / train_total 
        train_tqdm.set_description(f"Epoch [{i+1}/{epochs}]. Lossmean = {train_loss_mean:.3f}, lr={optimizer.param_groups[0]['lr']:.2e}")
    model.eval()
    val_tqdm = tqdm(loader_val, leave=True)
    val_preds = []
    val_targets = []
    with torch.no_grad():
        for x_val, y_val in val_tqdm:
            batch_size = y_val.size(0)
            x_val = x_val.to(device, non_blocking=True)
            y_val = y_val.to(device, non_blocking=True)
            
            predict = model(x_val)
            loss = loss_function(predict, y_val)
            predicted_class = predict.argmax(dim =1)

            val_total += batch_size
            
            val_f1_metric.update(predicted_class, y_val)
            val_recall.update(predicted_class, y_val)
            val_precision.update(predicted_class, y_val)
            cm_metric.update(predicted_class, y_val)

            val_loss_sum += loss.item() * batch_size
            val_loss_mean = val_loss_sum / val_total 
            val_tqdm.set_description(f"Epoch [{i+1}/{epochs}]. Lossmean = {val_loss_mean:.3f},  lr={optimizer.param_groups[0]['lr']:.2e}")
    current_recall = train_recall.compute().item()
    current_f1 = train_f1_metric.compute().item()
    current_f1_val = val_f1_metric.compute().item()
    cm = cm_metric.compute().cpu().numpy()
    cm_metric.reset()
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'DoS', 'Fuzzy', 'Gear', 'RPM'],
                yticklabels=['Normal', 'DoS', 'Fuzzy', 'Gear', 'RPM'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.show()
    current_recall_val = val_recall.compute().item()
    current_precision = train_precision.compute().item()
    current_precision_val = val_precision.compute().item()
    print(f'f1_train = {current_f1:.3f} recall_train = {current_recall:.3f}, precision_train = {current_precision:.3f}\n f1_val = {current_f1_val:.3f} recall_val = {current_recall_val:.3f}, precision_val = {current_precision_val:.3f} ')
    if val_loss_mean < best_val_loss - min_delta:
        best_val_loss = val_loss_mean
        epochs_no_improve = 0
        torch.save({
            "state_dict": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epochs,
        }, "best.pt")
    else:
        epochs_no_improve += 1
        print(f"Val loss не улучшился {epochs_no_improve}/{patience} эпох.")

        if epochs_no_improve >= patience:
            print(f"Early stopping на эпохе {i+1}. Best val loss = {best_val_loss:.4f}")
            break
