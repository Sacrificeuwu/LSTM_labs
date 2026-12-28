import torch
import torch.nn as nn

# class cell(nn.Module):
#     def __init__(self, input_size, hidden_size):
#         super().__init__()
#         mean = torch.tensor(0.0)
#         std = torch.tensor(1.0)
#         self.Wf1 = nn.Parameter(torch.empty(hidden_size, hidden_size))
#         self.Wi1 = nn.Parameter(torch.empty(hidden_size, hidden_size))
#         self.Wc1 = nn.Parameter(torch.empty(hidden_size, hidden_size))
#         self.Wo1 = nn.Parameter(torch.empty(hidden_size, hidden_size))

#         self.Wf2 = nn.Parameter(torch.empty(input_size, hidden_size))
#         self.Wi2 = nn.Parameter(torch.empty(input_size, hidden_size))
#         self.Wc2 = nn.Parameter(torch.empty(input_size, hidden_size))
#         self.Wo2 = nn.Parameter(torch.empty(input_size, hidden_size))

#         self.bf = nn.Parameter(torch.ones(hidden_size))
#         self.bi = nn.Parameter(torch.zeros(hidden_size))
#         self.bc = nn.Parameter(torch.zeros(hidden_size))
#         self.bo = nn.Parameter(torch.zeros(hidden_size))

#         self.init_parameters()
#     def init_parameters(self):
#         for W in (self.Wf1, self.Wi1, self.Wc1, self.Wo1,
#                   self.Wf2, self.Wi2, self.Wc2, self.Wo2):
#             nn.init.xavier_uniform_(W)

#     def forward(self, new_x, long_memory, short_memory):
#         to_forget = torch.sigmoid(short_memory @self.Wf1 + new_x @self.Wf2 + self.bf)
#         to_remember = torch.sigmoid(short_memory@self.Wi1 + new_x@ self.Wi2 + self.bi)
#         data_remember = torch.tanh(short_memory @self.Wc1 + new_x@   self.Wc2 + self.bc)
#         new_long_memory = to_forget*long_memory +  to_remember * data_remember
#         info = torch.sigmoid(short_memory @ self.Wo1 + new_x@ self.Wo2 + self.bo)
#         ht = info * torch.tanh(new_long_memory)
#         return ht,new_long_memory


class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(0.5) 
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        last_hidden = self.dropout(last_hidden) 
        return self.fc(last_hidden)
def LSTM_model():
    return LSTM(11, 16, 5)