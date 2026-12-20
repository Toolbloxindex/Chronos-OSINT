"""Chronos. Second optical experiment for very short recordings.

This file is self-contained. It generates every training example at runtime.
The units of the hidden trajectory are millihertz. There are no calendar
labels, file inputs, recordings, device IDs or requests to other services.
"""
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(512654)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_float32_matmul_precision('high')
TAU = math.tau
R = 16
DEPTH = (1, 2, 4, 8, 16, 32, 16, 8, 4, 2, 1)
WIDTH = 96
BASE = Path('/content') if Path('/content').is_dir() else Path('.')


def blur(y, sigma, order=0):
    k = int(round(3*sigma))
    r = torch.arange(-k,k+1,device=device).float()
    w = torch.exp(-.5*(r/sigma)**2)
    w = w/w.sum()
    if order:
        w = w*r*10/(sigma*sigma)
    a = y.transpose(1,2).reshape(-1,1,y.shape[1])
    a = F.conv1d(F.pad(a,(k,k),mode='replicate'),w[None,None,:])
    return a.reshape(y.shape[0],y.shape[2],-1).transpose(1,2)


def rms(x):
    return x.square().mean((1,2),keepdim=True).clamp_min(1.e-12).sqrt()


def inputs(x):
    # Remove static texture. Row and global variations are distinct signals.
    x = x-x.mean(1,keepdim=True)
    total = x.mean(2,keepdim=True)
    x = x-total
    y = blur(x,1)
    v = blur(x,1.3,1)
    s = blur(x,3.8,1)
    w = blur(x,7.5)
    a,b = rms(y),rms(v)
    # Broadcast the frame-wide variation to two groups of eight inputs.
    d = blur(total,1.3,1)
    global_signal = torch.cat((blur(total,1)/a,d/b),2).repeat_interleave(R//2,2)
    return torch.cat((y/a,v/b,s/b,(y-w)*3/b,v/a,global_signal),2).clamp(-5,5)


def simulation(B,L):
    def uniform(lo,hi):
        return torch.rand(B,1,1,device=device)*(hi-lo)+lo
    def normal(T,D):
        return torch.randn(B,T,D,device=device)
    def spatial(d):
        return F.interpolate(normal(1,d),size=R,mode='linear',align_corners=True)
    def choose(p,a,b):
        return torch.where(uniform(0,1)<p,a,b)
    # A mix of wandering load, oscillatory modes, steps and coloured noise.
    # A longer synthesis interval avoids wraparound at the clip ends.
    t = torch.arange(L,device=device)[None,:,None]*.1
    M = 2*L+100
    hz = torch.fft.rfftfreq(M,.1,device=device)[None,:,None]
    power = uniform(.08,.44)+uniform(.08,.46)/(1+hz**2)
    power = power+uniform(1.7,4.4)/(uniform(.1,.45)+(hz/uniform(.10,.18))**uniform(2.,3.8))
    power = power+uniform(.1,.7)*torch.exp(-((hz-uniform(.33,.86))/.14)**2)
    freq = torch.fft.irfft(torch.fft.rfft(normal(M,1),dim=1)*power,dim=1)[:,:L]*math.sqrt(5)
    freq = freq-freq.mean(1,keepdim=True)
    freq = freq*uniform(.42,1.7)
    freq += normal(1,1)*uniform(4.,38.)
    freq += uniform(.02,1.8)*torch.sin(TAU*(uniform(.17,1.1)*t+uniform(0,1)))
    freq += choose(.26,uniform(-10,10)*torch.tanh((t-uniform(0,.1*L))*uniform(.1,2)),0.)
    freq = freq.clamp(-135,135)
    phase = (torch.cumsum(freq,dim=1)-.5*freq)*.0002
    # Clock, rolling readout and spatially varying lamp intensity.
    phase += normal(L,1)*10**uniform(-5.3,-3.15)
    phase += blur(normal(L,1),3)*10**uniform(-5.,-2.25)
    r = (torch.arange(R,device=device)[None,None,:]+.5)/R-.5
    k = choose(.68,uniform(.34,1.45),uniform(.38,3.40))
    p = TAU*(phase+k*r)+uniform(-math.pi,math.pi)
    p = p+uniform(.0,.06)*spatial(5)
    c2 = choose(.16,uniform(.35,2.4),uniform(0,.22))
    c3 = uniform(.0,.09)
    tone = torch.sin(p)
    tone += c2*torch.sin(2*p+uniform(-math.pi,math.pi))
    tone += c3*torch.sin(3*p+uniform(-math.pi,math.pi))
    tone += uniform(0,.05)*torch.sin(4*p+uniform(-math.pi,math.pi))
    tone += uniform(0,.15)*torch.sin(.5*p+uniform(-math.pi,math.pi))
    scene = (1+spatial(5)*uniform(.01,.22)+normal(1,R)*uniform(0,.06)).clip(.15,2.)
    ac = uniform(.008,.22)
    x = (1+ac*tone*scene).clip(.15,2.)
    x = choose(.45,torch.log(x)/ac,(x-1)/ac)
    # Exposure changes, camera motion, partial rejection of common modes.
    x = x-x.mean(2,keepdim=True)*uniform(-.12,1.25)
    x *= 1+uniform(0,.15)*blur(normal(L,1),9)
    x += blur(normal(L,1),3)*10**uniform(-3,-.25)
    x += blur(normal(L,1),3)*10**uniform(-4,-1.7)*spatial(6)
    x += blur(normal(L,1),10)*10**uniform(-4,-.78)*spatial(7)
    x += blur(normal(L,1),2.)*10**uniform(-4,-1.95)*spatial(4)
    # Correlated quantization and compression, with occasional irregularities.
    sigma = 10**uniform(-3.55,-1.43)
    x += normal(L,R)*sigma
    x += blur(normal(L,R),2)*sigma*.66
    x += choose(.12,(normal(L,1).abs()>2.5)*normal(L,R)*sigma*6,0.)
    return inputs(x),freq/20


class Unit(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.a = nn.Conv1d(width,width,3,padding=dilation,dilation=dilation)
        self.b = nn.Conv1d(width,width,1)
    def forward(self,x):
        return x+self.b(F.silu(self.a(x)))*.5


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry = nn.Conv1d(R*6,WIDTH,1)
        self.units = nn.ModuleList(Unit(WIDTH,d) for d in DEPTH)
        self.exit = nn.Conv1d(WIDTH,R*2,1)
    def forward(self,z):
        x = self.entry(z.transpose(1,2))
        for layer in self.units:
            x = layer(x)
        coeff = blur(self.exit(x).transpose(1,2).float(),2.0)
        return (coeff*z[:,:,R:3*R]).mean(2,keepdim=True)


def robust(x):
    return (x.square()+.00004).sqrt().mean()


def centered(x):
    return x-x.mean(1,keepdim=True)


def objective(p,y):
    # Supervise both local changes and the absolute offset from nominal.
    u = blur(p,2.)[:,6:-6]
    v = blur(y,2.45)[:,6:-6]
    s = (rms(centered(v))+.055).detach()
    loss = robust(u-v)+robust(centered(u-v)/s)
    for n,weight in [(2,.50),(6,.38),(16,.25)]:
        a = u[:,n:]-u[:,:-n]
        b = v[:,n:]-v[:,:-n]
        scale = rms(b).detach()+.006*n**.55
        loss = loss+weight*(robust((a-b)/scale)+.33*robust(a/(rms(a)+.002)-b/(rms(b)+.002)))
    return loss+.16*robust(p-blur(y,1.35))


def report(pred,y):
    a = blur(pred,2.)[:,6:-6]
    b = blur(y,2.45)[:,6:-6]
    def corr(p,q):
        p,q = centered(p),centered(q)
        return ((p*q).mean((1,2))/(rms(p)*rms(q)).flatten()).median()
    return np.round([float(corr(a,b)),float(corr(a[:,2:]-a[:,:-2],b[:,2:]-b[:,:-2])),
                     float(rms(a-b).median()*20)],5)


def save(net):
    arrays = {k:v.detach().float().cpu().numpy() for k,v in net.state_dict().items()}
    np.savez_compressed(BASE/'bands.npz',**arrays,dilations=np.array(DEPTH,dtype=np.int32))


def train(steps=14000):
    print('GPU',torch.cuda.get_device_name(0) if device=='cuda' else device,flush=True)
    net = Model().to(device)
    print(sum(p.numel() for p in net.parameters()),'parameters',flush=True)
    opt = torch.optim.AdamW(net.parameters(),lr=1.e-3,weight_decay=.002)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0012,total_steps=steps,pct_start=.065)
    features,target = simulation(384,120)
    start = mark = time.monotonic()
    for i in range(steps):
        length = (80,100,150,240,100,150,200,300,120,100,150,240)[i%12]
        x,y = simulation(96,length)
        pred = net(x)
        loss = objective(pred,y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i in (0,25,100) or (i+1)%500==0 or time.monotonic()-mark>35 or i==steps-1:
            with torch.no_grad():
                statistics = report(net(features),target)
            print(i+1,round(time.monotonic()-start,1),'sec, loss',round(loss.item(),5),
                  'median correlation / changes / rmse mHz',statistics,flush=True)
            mark = time.monotonic()
            if i>=100:save(net)
            if mark-start>1000:break
    save(net)
    np.savez(BASE/'bands_check.npz',features=features[:4].cpu().numpy(),
             output=net(features[:4]).detach().cpu().numpy())
    print('Saved weights and synthetic self-test.',flush=True)


if __name__=='__main__':
    train()
