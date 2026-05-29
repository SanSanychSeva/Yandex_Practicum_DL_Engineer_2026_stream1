'''
Module:
  "module_AdvMNIST_class_def.py"
Description:
  Advanced MNIST MLP with BatchNorm and Dropout, as well as Xavier-initialization of weights.
  Few implementations of the same architecture, but with different flexibility in defining the layers.
'''

import torch.nn as nn
import torch.nn.init as init

#----------------------------------------------#
class AdvancedMNISTMLP(nn.Module):
    def __init__(self, init_weights='xavier'):
        super().__init__()
        # инициируем слои
        self.linear1 = nn.Linear(784, 256)
        self.bn1     = nn.BatchNorm1d(256)
        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.linear2 = nn.Linear(256, 128)
        self.linear3 = nn.Linear(128, 10)


        # инициализация весов в конструкторе
        if init_weights == 'xavier':
            for layer in (self.linear1, self.linear2, self.linear3):
                init.xavier_uniform_(layer.weight)
                layer.bias.data.zero_()


    def forward(self, x):
        x = x.view(x.size(0), -1) # Разворачиваем изображение (batch,1,28,28) → (batch,784)
        x = self.linear1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.linear3(x)
        return x

#-------------------------------------------------------------#
class AdvancedMNISTMLPSeq(nn.Module):
    def __init__(self, init_weights='xavier'):
        super().__init__()
        # инициируем сеть в виде последовательности слоев
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

        # инициализация весов в конструкторе
        if init_weights == 'xavier':
            for m in self.net:
                if isinstance(m, nn.Linear):
                    init.xavier_uniform_(m.weight)
                    m.bias.data.zero_()

    def forward(self, x):
        return self.net(x)
    
#-------------------------------------------------------------#
class AdvancedMNISTMLPList(nn.Module):
    def __init__(self, hidden_sizes=(256, 128), dropout_p=0.5, init_weights='xavier', batchnorm=True):
        super().__init__()
        # входной слой:
        in_dim = 784
        self.flatten = nn.Flatten()
        
        # динамически создаем слои на основе переданных размеров скрытых слоев
        layers = []
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            if batchnorm:
                layers.append(nn.BatchNorm1d(h))         # опционально
            layers.append(nn.ReLU())
            if dropout_p > 0.0 and h != hidden_sizes[-1]: # добавляем Dropout только между скрытыми слоями
                layers.append(nn.Dropout(dropout_p))
            in_dim = h
        self.hidden = nn.ModuleList(layers)  # вызов конструктора скрытых слоев

        # выходной слой:
        self.output = nn.Linear(in_dim, 10)

        # инициализация весов в конструкторе
        if init_weights == 'xavier':
            for m in self.hidden:
                if isinstance(m, nn.Linear):
                    init.xavier_uniform_(m.weight)
                    m.bias.data.zero_()
            init.xavier_uniform_(self.output.weight)
            self.output.bias.data.zero_()

    # прямой проход через сеть
    def forward(self, x):
        x = self.flatten(x)
        #x = self.hidden(x)           # будет ли работать альтернатива послойному циклу ниже? нет!
        for layer in self.hidden:
            x = layer(x)
        x = self.output(x)
        return x
