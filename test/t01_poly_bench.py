import torch
from torch import nn
import triton
import triton.language as tl

import time

import sys
from pathlib import Path
parent_dir = Path(__file__).resolve().parent.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

from utils.activation import PolynomialActivationV1, PolynomialActivationV2



# Triton 内核：高效计算多项式幂次
@triton.jit
def compute_powers_kernel(
    x_ptr, out_ptr, 
    batch_size, d, n_degree,
    stride_x, stride_out
):
    # 每个线程处理一个 (batch, d) 元素
    pid_batch = tl.program_id(0)
    pid_d = tl.program_id(1)
    
    # 读取输入值 x
    x_val = tl.load(x_ptr + pid_batch * stride_x + pid_d)
    
    # 初始化幂次结果（0次幂 = 1.0）
    tl.store(out_ptr + pid_batch * stride_out + pid_d * n_degree, 1.0)
    
    # 递推计算 x^1, x^2, ..., x^n_degree
    for i in range(1, n_degree + 1):
        prev = tl.load(out_ptr + pid_batch * stride_out + pid_d * n_degree + i - 1)
        current = prev * x_val
        tl.store(out_ptr + pid_batch * stride_out + pid_d * n_degree + i, current)

# Triton 高阶函数：封装内核调用
def triton_compute_powers(x, n_degree):
    batch_size, d = x.shape
    n = n_degree + 1  # 次数 + 1 (0次幂)
    out = torch.empty(batch_size, d, n, device=x.device, dtype=x.dtype)
    
    # 计算张量步长（用于 Triton 内核）
    stride_x = x.stride(0) if x.stride(0) > x.stride(1) else x.stride(1)
    stride_out = out.stride(0) if out.stride(0) > out.stride(1) else out.stride(1)
    
    # 启动 Triton 内核
    grid = lambda meta: (batch_size, d)
    compute_powers_kernel[grid](
        x, out, batch_size, d, n_degree, stride_x, stride_out
    )
    return out

class PolynomialActivationV3(nn.Module):
    def __init__(self, input_size, n_degree):
        super(PolynomialActivationV3, self).__init__()
        self.d = input_size
        self.n = n_degree + 1  # 包含 0 次幂
        self.coefficients = nn.Parameter(torch.zeros(1, self.d, self.n))
    
    def forward(self, x):
        # 使用 Triton 内核高效计算幂次
        poly = triton_compute_powers(x, self.n - 1)  # n_degree = self.n - 1
        # 与系数点积并求和
        return (poly * self.coefficients).sum(dim=-1)


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

#####################################################################################
print("loop 1")
model = PolynomialActivationV2(input_size=32, n_degree=5)
x = torch.randn(1024, 32)  # (batch, input_size)
t1 = time.time()
output = model(x)  # (batch, )
t2 = time.time()
print(f"PolynomialActivationV2 (CPU): {t2-t1} s")


model = PolynomialActivationV2(input_size=32, n_degree=5).to(device)
x = torch.randn(1024, 32).to(device)  # (batch, input_size)
t1 = time.time()
output = model(x)  # (batch, )
t2 = time.time()
print(f"PolynomialActivationV2 (GPU): {t2-t1} s")


model = PolynomialActivationV3(input_size=32, n_degree=5).to(device)
x = torch.randn(1024, 32).to(device)  # (batch, input_size)
t1 = time.time()
output = model(x)  # (batch, )
t2 = time.time()
print(f"PolynomialActivationV3 (GPU): {t2-t1} s")


#####################################################################################
print("\nloop 1000")
model = PolynomialActivationV2(input_size=32, n_degree=5)
x = torch.randn(1024, 32)  # (batch, input_size)
t1 = time.time()
for i in range(1000):
    output = model(x)  # (batch, )
t2 = time.time()
print(f"PolynomialActivationV2 (CPU): {t2-t1} s")


model = PolynomialActivationV2(input_size=32, n_degree=5).to(device)
x = torch.randn(1024, 32).to(device)  # (batch, input_size)
t1 = time.time()
for i in range(1000):
    output = model(x)  # (batch, )
t2 = time.time()
print(f"PolynomialActivationV2 (GPU): {t2-t1} s")


model = PolynomialActivationV3(input_size=32, n_degree=5).to(device)
x = torch.randn(1024, 32).to(device)  # (batch, input_size)
t1 = time.time()
for i in range(1000):
    output = model(x)  # (batch, )
t2 = time.time()
print(f"PolynomialActivationV3 (GPU): {t2-t1} s")


#####################################################################################
print("\nloop 10000")
model = PolynomialActivationV2(input_size=32, n_degree=5)
x = torch.randn(1024, 32)  # (batch, input_size)
t1 = time.time()
for i in range(10000):
    output = model(x)  # (batch, )
t2 = time.time()
print(f"PolynomialActivationV2 (CPU): {t2-t1} s")


model = PolynomialActivationV2(input_size=32, n_degree=5).to(device)
x = torch.randn(1024, 32).to(device)  # (batch, input_size)
t1 = time.time()
for i in range(10000):
    output = model(x)  # (batch, )
t2 = time.time()
print(f"PolynomialActivationV2 (GPU): {t2-t1} s")


model = PolynomialActivationV3(input_size=32, n_degree=5).to(device)
x = torch.randn(1024, 32).to(device)  # (batch, input_size)
t1 = time.time()
for i in range(10000):
    output = model(x)  # (batch, )
t2 = time.time()
print(f"PolynomialActivationV3 (GPU): {t2-t1} s")




"""
loop 1
PolynomialActivationV2 (CPU): 0.003139019012451172 s
PolynomialActivationV2 (GPU): 0.044914960861206055 s
PolynomialActivationV3 (GPU): 0.3299837112426758 s

loop 1000
PolynomialActivationV2 (CPU): 0.7796316146850586 s
PolynomialActivationV2 (GPU): 0.12175631523132324 s
PolynomialActivationV3 (GPU): 0.09793972969055176 s

loop 10000
PolynomialActivationV2 (CPU): 7.595098495483398 s
PolynomialActivationV2 (GPU): 1.1577231884002686 s
PolynomialActivationV3 (GPU): 0.9719736576080322 s
"""