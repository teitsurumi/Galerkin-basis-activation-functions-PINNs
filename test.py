from utils.nn import SimpleNN
import torch
from torch import nn

config = {
    1: {"n": 1},
    2: {"n": 16, "a": "taylor", "p": 20},
    3: {"n": 2},
}
model = SimpleNN(config)
print(model)
model.print_params()
print(model(torch.linspace(-1, 1, 11).reshape((-1, 1))))

config = {
    1: {"n": 1,  "a": "dyt", "p": 1.2},
    4: {"n": 1,  "a": "sigmoid"},
    2: {"n": 16, "a": "fourier", "p": 20},
    3: {"n": 16, "a": "relu"},
}
model = SimpleNN(config)
print(model)
model.print_params()
print(model(torch.linspace(-1, 1, 11).reshape((-1, 1))))



###########################################################
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)
f = lambda x: torch.sin(2 * torch.pi * x) + torch.tanh(x)
x = torch.linspace(-1, 1, 11).reshape((-1, 1)).to(device)
y = f(x).to(device)

config = {
    1: {"n": 1},
    2: {"n": 16, "a": "fourier", "p": 13},
    3: {"n": 1},
}
model = SimpleNN(config).to(device)
model.print_params(num_only=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.6)
for i in range(160):
    optimizer.zero_grad()
    y_pred = model(x)
    loss = torch.mean(torch.square(y_pred - y))
    loss.backward()
    optimizer.step()
    # scheduler.step()

import matplotlib.pyplot as plt
from utils.data_structure import to_numpy
x_test = torch.linspace(-1, 1, 101).reshape((-1, 1)).to(device)
y_test = to_numpy(f(x_test)).flatten()
y_pred = to_numpy(model(x_test)).flatten()
x_test = to_numpy(x_test).flatten()
plt.scatter(x_test, y_test)
plt.plot(x_test, y_pred)
plt.show()



config = {
    1: {"n": 1},
    2: {"n": 16, "a": "tanh"},
    3: {"n": 16, "a": "tanh"},
    4: {"n": 16, "a": "tanh"},
    5: {"n": 1},
}
model = SimpleNN(config).to(device)
model.print_params(num_only=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.8)
for i in range(1000):
    optimizer.zero_grad()
    y_pred = model(x)
    loss = torch.mean(torch.square(y_pred - y))
    loss.backward()
    optimizer.step()
    scheduler.step()

import matplotlib.pyplot as plt
from utils.data_structure import to_numpy
x_test = torch.linspace(-1, 1, 101).reshape((-1, 1)).to(device)
y_test = to_numpy(f(x_test)).flatten()
y_pred = to_numpy(model(x_test)).flatten()
x_test = to_numpy(x_test).flatten()
plt.scatter(x_test, y_test)
plt.plot(x_test, y_pred)
plt.show()