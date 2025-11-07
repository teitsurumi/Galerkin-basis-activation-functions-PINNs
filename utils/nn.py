import torch
from torch import nn
from utils.activation import SineActivation, SineActivationT, SineActivationT3
from utils.activation import dampOscillate, dampOscillateT
from utils.activation import TanhT, PolynomialActivationV2, ChebyshevActivation, FourierActivation
import re
from utils.data_structure import gradients

class FNN(nn.Module):
    def __init__(self, layers, activation="relu"):
        super(FNN, self).__init__()
        self.activation_name = activation
        self.layers = layers
        self.__simple_activation_name = ["relu", "sigmoid", "tanh", "sin", "dosc", "dosct"]
        self.__complex_activation_name = ["sint", "sintfull", "tanht", "cheby", "poly", "fourier"]
        if self.activation_name == "relu":
            self.activation = nn.ReLU()
        elif self.activation_name == "sigmoid":
            self.activation = nn.Sigmoid()
        elif self.activation_name == "tanh":
            self.activation = nn.Tanh()
        elif self.activation_name == "sin":
            self.activation = SineActivation(T=2)  # 2
        elif self.activation_name == "dosc":
            self.activation = dampOscillate(1, 0.5, 1)
        elif self.activation_name == "dosct":
            self.activation = dampOscillateT()
        elif self.activation_name.startswith("sint"):
            match = re.search(r'\d+', self.activation_name)
            if match:
                period = int(match.group(0))
            else:
                period = 1
            self.activation = lambda hidden_size: SineActivationT(T=period)
        elif self.activation_name.startswith("sintfull"):
            match = re.search(r'\d+', self.activation_name)
            if match:
                period = int(match.group(0))
            else:
                period = 1
            self.activation = lambda hidden_size: SineActivationT3(T=period)
        elif self.activation_name == "tanht":
            self.activation = lambda hidden_size: TanhT()
        elif self.activation_name.startswith("cheby"):
            match = re.search(r'\d+', self.activation_name)
            if match:
                n_degree = int(match.group(0))
            else:
                n_degree = 1
            self.activation = lambda hidden_size: ChebyshevActivation(hidden_size, n_degree)
        elif self.activation_name.startswith("poly"):
            match = re.search(r'\d+', self.activation_name)
            if match:
                n_degree = int(match.group(0))
            else:
                n_degree = 1
            self.activation = lambda hidden_size: PolynomialActivationV2(hidden_size, n_degree)
        elif self.activation_name.startswith("fourier"):
            match = re.search(r'\d+', self.activation_name)
            if match:
                gridsize = int(match.group(0))
            else:
                gridsize = 1
            self.activation = lambda inputdim: FourierActivation(inputdim, gridsize, addbias=True, smooth_initialization=True)
        else: print("activation function error")
        self.nn = self.__network()

    def __network(self):
        print(f"current activation: {self.activation_name}", f"activation_simple: {self.__simple_activation_name}", f"activation_coplex: {self.__complex_activation_name}")
        if self.activation_name in self.__simple_activation_name:
            net = nn.Sequential()
            net.add_module('Linear_layer_1', nn.Linear(self.layers[0], self.layers[1]))
            net.add_module('{}_layer_1'.format(self.activation_name), self.activation)
            for num in range(2, len(self.layers)-1):
                net.add_module('Linear_layer_{}'.format(num), nn.Linear(self.layers[num-1], self.layers[num]))
                net.add_module('{}_layer_{}'.format(self.activation_name, num), self.activation)
            net.add_module('Linear_layer_final', nn.Linear(self.layers[-2], self.layers[-1]))
        else:
            net = nn.Sequential()
            net.add_module('Linear_layer_1', nn.Linear(self.layers[0], self.layers[1]))
            net.add_module('{}_layer_1'.format(self.activation_name), self.activation(self.layers[1]))
            for num in range(2, len(self.layers)-1):
                net.add_module('Linear_layer_{}'.format(num), nn.Linear(self.layers[num-1], self.layers[num]))
                net.add_module('{}_layer_{}'.format(self.activation_name, num), self.activation(self.layers[num]))
            net.add_module('Linear_layer_final', nn.Linear(self.layers[-2], self.layers[-1]))
        return net

    def v_pred(self, x):
        v = self.nn(x)
        return v
    
    def dv2_pred(self, x):
        v = self.v_pred(x)
        dv1 = gradients(v, x)[0]
        dv2 = gradients(dv1, x)[0]
        return dv2
    
    def forward(self, x):
        v = self.v_pred(x)
        dv1 = gradients(v, x)[0]
        dv2 = gradients(dv1, x)[0]
        dv3 = gradients(dv2, x)[0]
        dv4 = gradients(dv3, x)[0]
        return dv4