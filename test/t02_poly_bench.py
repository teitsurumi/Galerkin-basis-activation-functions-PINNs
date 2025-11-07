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



# @triton.autotune(
#     configs=[
#         triton.Config({'BLOCK_SIZE': 32}, num_warps=2),
#         triton.Config({'BLOCK_SIZE': 64}, num_warps=4),
#         triton.Config({'BLOCK_SIZE': 128}, num_warps=8),
#     ],
#     key=['d', 'n_degree']
# )
@triton.jit
def compute_powers_kernel(
    x_ptr, out_ptr,
    batch_size, d, n_degree,
    stride_batch, stride_d,  # 精确步长
    stride_out_batch, stride_out_d, stride_out_n
):
    pid_batch = tl.program_id(0)
    pid_d = tl.program_id(1)
    
    # 精确计算偏移
    x_offset = pid_batch * stride_batch + pid_d * stride_d
    x_val = tl.load(x_ptr + x_offset)
    
    # 基础输出偏移
    out_base = pid_batch * stride_out_batch + pid_d * stride_out_d
    
    # 寄存器累积结果
    power = 1.0
    tl.store(out_ptr + out_base, power)  # 0次幂
    
    for i in range(1, n_degree+1):
        power *= x_val  # 寄存器计算
        tl.store(out_ptr + out_base + i * stride_out_n, power)

# Triton 高阶函数：封装内核调用
def triton_compute_powers(x, n_degree):
    # 1. 设备检查
    if not x.is_cuda:
        raise ValueError("Input tensor must be on GPU for Triton kernel")
    
    # 2. 确保张量连续（Triton 要求）
    x = x.contiguous()
    batch_size, d = x.shape
    n = n_degree + 1  # 包含 0 次幂
    
    # 3. 在相同设备上创建连续输出张量
    out = torch.empty(batch_size, d, n, device=x.device, dtype=x.dtype).contiguous()
    
    # 4. 获取精确步长
    # x 的步长: [batch_size, d]
    x_stride_batch = x.stride(0)  # 通常 = d
    x_stride_d = x.stride(1)      # 通常 = 1
    
    # out 的步长: [batch_size, d, n]
    out_stride_batch = out.stride(0)  # 通常 = d * n
    out_stride_d = out.stride(1)      # 通常 = n
    out_stride_n = out.stride(2)      # 通常 = 1
    
    # 5. 配置网格（每个线程处理一个 (batch, d) 元素）
    grid = lambda meta: (batch_size, d)
    
    # 6. 启动内核 - 传入所有步长参数
    compute_powers_kernel[grid](
        x, out,
        batch_size, d, n_degree,
        x_stride_batch, x_stride_d,
        out_stride_batch, out_stride_d, out_stride_n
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
_ = triton_compute_powers(torch.randn(1, 1).cuda(), 5)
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
_ = triton_compute_powers(torch.randn(1, 1).cuda(), 5)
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
_ = triton_compute_powers(torch.randn(1, 1).cuda(), 5)
t1 = time.time()
for i in range(10000):
    output = model(x)  # (batch, )
t2 = time.time()
print(f"PolynomialActivationV3 (GPU): {t2-t1} s")