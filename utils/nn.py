import torch
from torch import nn
from utils.activation import SineActivation, SineActivationT, SineActivationT3, DynSine
from utils.activation import AdaptiveTanh, DyT, FourierActivation
from utils.activation import PolynomialActivationV2, ChebyshevActivation
from utils.data_structure import gradients
from typing import List, Union, Dict, TypeAlias

CONFIG_TYPE: TypeAlias = Dict[int, Dict[str, Union[int, float, str]]]

class SimpleNN(nn.Module):
    """Neural network with a collection of (adaptive) activation functions used in PINNs.
    
    Args:
        config (CONFIG_TYPE = Dict[int, Dict[str, int | float | str]]): NN configuration
    
    `config` consists of:
        - "n": Neurons
        - "a": Activation function
        - "p": Corresponding parameter of the activation function
    
    Activation functions & params
    ---
    ***Note***: Complex activation functions require `"p"` params.
    - Simple activation functions: `"relu"`, `"sigmoid"`, `"tanh"`
    - Complex activation functions:
        - `"sin"`: `"p"` = `T`, period
        - `"sinada"`: `"p"` = `T`, period
        - `"sinadafull"`: `"p"` = `T`, period
        - `"dynsine"`: `"p"` = `init_alpha`, Related to initial ω
        - `"tanhada"`: `"p"` = `scale_factor`
        - `"dyt"`: `"p"` = `init_alpha`
        - `"poly"` | `"taylor"`: `"p"` = `n_degree`, polynomial order
        - `"cheby"`: `"p"` = `n_degree`, polynomial order
        - `"fourier"`: `"p"` = `gridsize`, minimum period
    
    Example
    ---
    
    ```
    config = {
        1: {"n": 1},
        2: {"n": 16, "a": "taylor", "p": 20},
        3: {"n": 2},
    }
    
    config = {
        1: {"n": 1,  "a": "dyt", "p": 1.2},
        4: {"n": 1,  "a": "sigmoid"},
        2: {"n": 16, "a": "fourier", "p": 20},
        3: {"n": 16, "a": "relu"},
    }
    
    nn = SimpleNN(config)
    ```
    """
    def __init__(
        self,
        config: CONFIG_TYPE
    ):
        super(SimpleNN, self).__init__()
        self.config = config
        self.__simple_activation_name = ["relu", "sigmoid", "tanh"]
        self.__complex_activation_name = ["sin", "sinada", "sinadafull", "dynsine", "tanhada", "dyt", "cheby", "poly", "taylor", "fourier"]
        
        modules = []
        
        for config_idx in sorted(self.config.keys())[:-1]:
            if "a" in self.config[config_idx].keys():
                modules.append(self.get_activation(self.config[config_idx], input_dim=self.config[config_idx]["n"]))
            modules.append(nn.Linear(self.config[config_idx]["n"], self.config[config_idx+1]["n"]))
        
        config_idx += 1
        if "a" in self.config[config_idx]:
            modules.append(self.get_activation(self.config[config_idx], input_dim=self.config[config_idx]["n"]))
        
        self.net = nn.Sequential(*modules)
        
    def get_activation(self, activation_config, input_dim=None):
        if "a" in activation_config:
            activation_name = activation_config["a"]
        if "p" in activation_config:
            param = activation_config["p"]
        match activation_name:
            case "relu": return nn.ReLU()
            case "sigmoid": return nn.Sigmoid()
            case "tanh": return nn.Tanh()
            case "sin":
                return SineActivation(T=param)
            case "sinada":
                return SineActivationT(T=param)
            case "sinadafull":
                return SineActivationT3(T=param)
            case "dynsine":
                return DynSine(init_alpha=param, input_dim=input_dim)
            case "tanhada":
                return AdaptiveTanh(scale_factor=param)
            case "dyt":
                return DyT(init_alpha=param, input_dim=input_dim)
            case "poly" | "taylor":
                return PolynomialActivationV2(n_degree=param, input_dim=input_dim)
            case "cheby":
                return ChebyshevActivation(n_degree=param, input_dim=input_dim)
            case "fourier":
                return FourierActivation(grid_size=param, input_dim=input_dim, addbias=True, smooth_initialization=True)
            case _:
                raise ValueError(f'No matched activation function "{activation_name}"!')

    def forward(self, x):
        return self.net(x)

    def print_params(self, num_only=False, if_return=False):
        all_params = [p for p in self.net.parameters()]
        trainable_params = [p for p in self.net.parameters() if p.requires_grad]
        param_num = sum(p.numel() for p in all_params)
        trainable_num = sum(p.numel() for p in trainable_params)
        
        if not num_only:
            print(all_params)
            print(trainable_params)
        print("\n" + "-"*50)
        print("Parameter count:" + "\n" + f"Total parameters: {param_num};  Trainable parameters: {trainable_num}" + "\n")
        
        if if_return:
            return all_params, trainable_params, param_num, trainable_num