import torch
from torch import nn
import numpy as np

class TanhT(nn.Module):
    """trainable tanh"""
    def __init__(self):
        super(TanhT, self).__init__()
        self.coefficients = nn.Parameter(torch.randn(2))  # Random initialization
        self.register_parameter("activation coeff", self.coefficients)
    
    def forward(self, x):
        return self.coefficients[0] * torch.tanh(2 * x)

class SineActivation(nn.Module):
    """`sin`"""
    def __init__(self, T):
        super(SineActivation, self).__init__()
        self.omega = 2*torch.pi / T
    
    def forward(self, x):
        return torch.sin(self.omega * x)

class SineActivationT(nn.Module):
    """`sin`"""
    def __init__(self, T):
        super(SineActivationT, self).__init__()
        self.coefficients = nn.Parameter(torch.randn(1))  # Random initialization
        self.register_parameter("activation coeff", self.coefficients)
        self.omega = 2*torch.pi / T
    
    def forward(self, x):
        return self.coefficients[0] * torch.sin(self.omega * x)

class SineActivationT3(nn.Module):
    """`sin`"""
    def __init__(self, T):
        super(SineActivationT3, self).__init__()
        self.coefficients = nn.Parameter(torch.randn(3))  # Random initialization
        self.register_parameter("activation coeff", self.coefficients)
        self.omega = 2*torch.pi / T
    
    def forward(self, x):
        return self.coefficients[0] * torch.sin(self.coefficients[1] * x + self.coefficients[2])

class dampOscillate(nn.Module):
    """omega > beta"""
    def __init__(self, x0, beta, omega):
        super(dampOscillate, self).__init__()
        self.x0 = torch.tensor(x0, dtype=torch.float32)
        self.beta = torch.tensor(beta, dtype=torch.float32)
        self.omega = torch.tensor(omega, dtype=torch.float32)
        self.param1 = self.x0
        self.param2 = -self.beta
        self.param3 = torch.sqrt(self.omega**2 - self.beta**2)

    def forward(self, x):
        return self.param1 * torch.exp(-self.beta * x) * torch.sin(self.param3 * x)

class dampOscillateT(nn.Module):
    def __init__(self):
        super(dampOscillateT, self).__init__()
        self.params = nn.Parameter(torch.randn(3))
        self.register_parameter("activation coeff", self.params)

    def forward(self, x):
        return self.params[0] * torch.exp(-self.params[1] * x) * torch.sin(self.params[2] * x)


class PolynomialActivationV1(nn.Module):
    def __init__(self, n_degree):
        """
        Initialize the activation function with the specified number of coefficients, 
        which will be trainable.
        
        Parameters:
        n_degree (int): The number of coefficients for the polynomial (c_0 to c_{N}).
        
        T: Trainable params
        """
        super(PolynomialActivationV1, self).__init__()
        # Initialize coefficients as trainable parameters
        self.coefficients = nn.Parameter(torch.randn(n_degree+1))  # Random initialization
        self.register_parameter("activation coeff", self.coefficients)
    
    def forward(self, x):
        # Generate polynomial values for x >= 0
        poly_output = torch.zeros_like(x)
        for n in range(self.coefficients.size(0)):
            poly_output += self.coefficients[n] * (x ** n)
        
        # # Apply piecewise function: return poly_output for x >= 0, else return 0
        # return torch.where(x >= 0, poly_output, torch.tensor(0.0, device=x.device))
        return poly_output

class PolynomialActivationV2(nn.Module):
    def __init__(self, input_size, n_degree):
        super(PolynomialActivationV2, self).__init__()
        self.d = input_size
        self.n = n_degree + 1
        self.coefficients = nn.Parameter(torch.zeros(1, self.d, self.n))  # Random initialization
    
    def forward(self, x):
        poly = torch.stack([x**n for n in range(self.n)], dim=-1)
        poly_output = (poly * self.coefficients).sum(dim=-1)
        return poly_output


# Chebyshev 激活
class ChebyshevActivation(nn.Module):
    def __init__(self, input_size, n_degree):
        super().__init__()
        self.d = input_size
        self.n = n_degree + 1
        self.weight = nn.Parameter(
            torch.zeros(1, self.d, self.n)
        )
        self._axes = None

    def forward(self, X):
        B = self.operate(X, [], self.n)
        e = len(B.shape) - len(self.weight.shape)
        w = self.weight.view(1, self.d, *([1]*e), self.n)
        L = (w * B).sum(dim=-1)
        assert L.size() == X.size()
        return L

    def operate(self, X, H, stop):
        if len(H) < stop:
            if len(H) == 0:
                H.extend([torch.ones_like(X), X])
            else:
                H.append(H[-1]*2*X-H[-2])
            return self.operate(X, H, stop)
        else:
            return torch.stack(H, dim=-1)


class FourierActivation(nn.Module):
    def __init__(self, inputdim, gridsize, addbias=False, smooth_initialization=False):
        super(FourierActivation, self).__init__()
        self.gridsize= gridsize
        self.inputdim = inputdim
        self.addbias = addbias
        grid_norm_factor = (torch.arange(gridsize) + 1)**2 if smooth_initialization else np.sqrt(gridsize)
        self.fouriercoeffs = torch.nn.Parameter(
            torch.randn(2,inputdim,gridsize) / (np.sqrt(inputdim) * grid_norm_factor)
        )  # a_n, b_n
        if self.addbias:
            self.bias = torch.nn.Parameter(torch.zeros(1,inputdim))

    # 不考虑 batch 的情况下，输入为 (samples, inputdim)
    def forward(self, x):
        shape_throughout = x.shape
        k = torch.reshape(torch.arange(1, self.gridsize+1, device=x.device), (1, 1, self.gridsize))
        x_reshaped = torch.reshape(x, (shape_throughout[0],shape_throughout[1],1))
        c = torch.cos(k * x_reshaped)
        s = torch.sin(k * x_reshaped)
        y =  torch.sum(c * self.fouriercoeffs[0:1], dim=-1)
        y += torch.sum(s * self.fouriercoeffs[1:2], dim=-1)
        if(self.addbias):
            y += self.bias
        return y