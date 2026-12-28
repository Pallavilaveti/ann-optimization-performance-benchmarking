import torch
from torch import nn

def build(c):
    layers=[]; prev=784
    acts={'relu':nn.ReLU,'sigmoid':nn.Sigmoid,'tanh':nn.Tanh,'leaky_relu':nn.LeakyReLU}
    for h in c['hidden']:
        linear=nn.Linear(prev,h)
        if c['init']=='he': nn.init.kaiming_normal_(linear.weight,nonlinearity='relu')
        elif c['init']=='xavier': nn.init.xavier_uniform_(linear.weight)
        else: nn.init.normal_(linear.weight,std=.05)
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        if c['bn']: layers.append(nn.BatchNorm1d(h))
        layers.append(acts[c['activation']]())
        if c['dropout']: layers.append(nn.Dropout(c['dropout']))
        prev=h
    layers.append(nn.Linear(prev,10))
    return nn.Sequential(*layers)

def optimizer(model,c):
    kw=dict(lr=c['lr'],weight_decay=c['l2'])
    if c['optimizer']=='sgd': return torch.optim.SGD(model.parameters(),**kw)
    if c['optimizer']=='momentum': return torch.optim.SGD(model.parameters(),momentum=.9,**kw)
    if c['optimizer']=='rmsprop': return torch.optim.RMSprop(model.parameters(),**kw)
    if c['optimizer']=='adam': return torch.optim.Adam(model.parameters(),**kw)
    raise ValueError(c['optimizer'])
