import torch
import numpy as np
from scipy.special import roots_jacobi, eval_jacobi



def gradients(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), allow_unused=True, create_graph=True)

def get_param_num(model):
    return sum(p.numel() for p in model.parameters())

def r2_score(val_real, val_pred):
    val_mean = np.mean(val_real)
    val_base = np.sum(np.square(val_real - val_mean))
    val_res  = np.sum(np.square(val_real - val_pred))
    r2 = 1 - val_res / val_base
    return r2

def abs_r2_score(val_real, val_pred):
    abs_val_real = np.abs(val_real)
    abs_val_pred = np.abs(val_pred)
    val_mean = np.mean(abs_val_real)
    val_base = np.sum(np.square(abs_val_real - val_mean))
    val_res  = np.sum(np.square(abs_val_real - abs_val_pred))
    r2 = 1 - val_res / val_base
    return r2

def to_numpy(input):
    if isinstance(input, torch.Tensor):
        return input.detach().cpu().numpy()
    elif isinstance(input, np.ndarray):
        return input
    else:
        raise TypeError('Unknown type of input, expected torch.Tensor or ' \
                        'np.ndarray, but got {}'.format(type(input)))

def to_tensor(input, dtype=torch.float32, requires_grad=False, device=None):
    if device is None:
        return torch.tensor(input, dtype=dtype, requires_grad=requires_grad)
    else:
        return torch.tensor(input, dtype=dtype, requires_grad=requires_grad).to(device)

def Jacobi(n, a, b, x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    result = eval_jacobi(n, a, b, x)
    if isinstance(x, torch.Tensor):
        result = torch.tensor(result, dtype=x.dtype, device=x.device)
    return result

def DJacobi(n, a, b, x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    result = (n + a + b + 1) / 2 * (eval_jacobi(n - 1, a + 1, b + 1, x) - eval_jacobi(n - 1, a - 1, b - 1, x))
    if isinstance(x, torch.Tensor):
        result = torch.tensor(result, dtype=x.dtype, device=x.device)
    return result

def GaussJacobiWeights(Q: int, a, b):
    [X, W] = roots_jacobi(Q, a, b)
    return (X, W)

def Testfcn_Galerkin(n, sample):
    """x^n basis functions"""
    test = sample**n
    return test

def Testfcn_PetrovGalerkin(n, sample):
    """Compact support sample array on [-1, 1]

    The n-th & (n+1)-th term of the Legendre set.
    """
    test  = Jacobi(n+1, 0, 0, sample) - Jacobi(n-1, 0, 0, sample)
    return test

def genrate_testfcn(sample_num, testfcn_num):
    x_quad, wx_quad = GaussJacobiWeights(sample_num, 0, 0)
    testfcn = np.asarray([Testfcn_PetrovGalerkin(n, x_quad)  for n in range(1, testfcn_num+1)])
    x_quad = (x_quad + 1) / 2  # (-1, 1) -> (0, 1)
    return x_quad.reshape((-1, 1)), wx_quad.reshape((-1, 1)), testfcn
