"""Chronos aperture experiment. No dataset, credentials or uploads required.

Generate random synthetic rolling-shutter profiles entirely on the GPU.
Train a temporal filter to turn row-motion vectors into frequency changes.
It has no input for date, device identity, media metadata, or location.
Export only numerical arrays, for small NumPy inference on a CPU.
"""
from pathlib import Path
import math
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(24680)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device',torch.cuda.get_device_name(0) if device=='cuda' else device,flush=True)
torch.set_float32_matmul_precision('high')
TAU=math.tau
R=16
DEPTH=(1,2,4,8,16,32,16,8,4,2,1)
HIDDEN=64

def blur(y,sigma,order=0):
    # y B x T x D, temporal sampling at 10 Hz
    k=int(round(sigma*3))
    r=torch.arange(-k,k+1,device=device).float()
    g=torch.exp(-.5*(r/sigma)**2)
    g=g/g.sum()
    if order: g=g*r*10/(sigma*sigma)
    a=y.transpose(1,2).reshape(-1,1,y.shape[1])
    a=F.conv1d(F.pad(a,(k,k),mode='replicate'),g[None,None,:])
    return a.reshape(y.shape[0],y.shape[2],-1).transpose(1,2)

def rms(x):
    return x.square().mean((1,2),keepdim=True).sqrt().clamp_min(1.e-6)

def inputs(x):
    x=x-x.mean(1,keepdim=True)
    x=x-x.mean(2,keepdim=True)
    y=blur(x,1.3)
    v=blur(x,1.9,1)
    a=rms(y)
    b=rms(v)
    # Three views, identical across cameras. The final feature retains
    # scale over time even when the light completes only a small arc.
    return torch.cat((y/a,v/b, (y-blur(x,7))/b*3, v/a),dim=2).clamp(-5,5)

def synth(B,L,pure=False):
    def uniform(lo,hi):
        return torch.rand(B,1,1,device=device)*(hi-lo)+lo
    def normal(T,D):
        return torch.randn(B,T,D,device=device)
    def spatial(d):
        return F.interpolate(normal(1,d),size=R,mode='linear',align_corners=True)
    # Offset, integrated load changes, local oscillations and clock drift.
    t=torch.arange(L,device=device)[None,:,None]*.1
    w=normal(L,1)
    z=torch.cumsum(w,dim=1)*.31623
    z=z-z.mean(1,keepdim=True)
    f=z*uniform(.0009,.006)+normal(1,1)*uniform(.006,.036)
    f+=uniform(.0001,.0018)*torch.sin(TAU*(uniform(.1,.8)*t+uniform(0,1)))
    f+=uniform(.0001,.002)*blur(normal(L,1),2.3)
    f+=uniform(.0005,.010)*torch.sin(TAU*(uniform(.008,.1)*t+uniform(0,1)))
    f=f.clamp(-.125,.125)
    y=blur(f,2.1)*50
    # The scene may contain one or several types of lamps, an imperfect
    # camera response, jitter, and both pulse and half-wave components.
    p=(f.cumsum(1)-.5*f)*.2
    p+=normal(L,1)*10**uniform(-5.3,-3.0)
    r=(torch.arange(R,device=device)[None,None,:]+.5)/R-.5
    k=uniform(.36,3.55)
    k=torch.where(uniform(0,1)<.5,uniform(.36,1.5),k)
    ph=TAU*(p+k*r)+uniform(-math.pi,math.pi)
    distort=uniform(.0,.08)*spatial(4)
    ph=ph+distort
    c2=uniform(.0,.23)
    c2=torch.where(uniform(0,1)<.13,uniform(.3,1.9),c2)
    c3=uniform(.0,.085)
    c4=uniform(.0,.035)
    c0=uniform(0,.1)
    tone=torch.sin(ph)
    tone+=c2*torch.sin(2*ph+uniform(-math.pi,math.pi))
    tone+=c3*torch.sin(3*ph+uniform(-math.pi,math.pi))
    tone+=c4*torch.sin(4*ph+uniform(-math.pi,math.pi))
    tone+=c0*torch.sin(.5*ph+uniform(-math.pi,math.pi))
    scene=(1+spatial(5)*uniform(.015,.24)+normal(1,R)*uniform(.0,.06)).clip(.15,2.)
    ac=uniform(.008,.24)
    light=(1+ac*tone*scene).clip(.12,2.)
    x=torch.log(light)/ac
    # Autoexposure, residual motion, white and slowly varying compression noise.
    x*=1+uniform(0,.035)*blur(normal(L,1),10)*5
    x+=blur(normal(L,1),2.)*uniform(0,.008)*spatial(5)
    x+=blur(normal(L,1),10)*uniform(0,.05)*spatial(6)
    sigma=10**uniform(-3.2,-1.15)
    x+=normal(L,R)*sigma
    x+=blur(normal(L,R),2.)*sigma*.6
    x=x-x.mean(2,keepdim=True)
    return inputs(x),y

class Unit(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.a=nn.Conv1d(width,width,3,padding=dilation,dilation=dilation)
        self.b=nn.Conv1d(width,width,1)
    def forward(self,x):
        return x+self.b(F.silu(self.a(x)))*.5

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry=nn.Conv1d(R*4,HIDDEN,1)
        self.units=nn.ModuleList(Unit(HIDDEN,d) for d in DEPTH)
        self.exit=nn.Conv1d(HIDDEN,R,1)
    def forward(self,z):
        x=self.entry(z.transpose(1,2))
        for layer in self.units:
            x=layer(x)
        coeff=self.exit(x).transpose(1,2).float()
        coeff=blur(coeff,2.7)
        # Direction and gain adapt over time. Magnitude follows the measured
        # row changes, so an unmoving, unlit frame cannot yield a date trace.
        return (coeff*z[:,:,R:2*R]).mean(2,keepdim=True)

def objective(p,y):
    # In addition to absolute frequency, preserve the detail which
    # distinguishes a true short match from coincidental smooth drift.
    p=blur(p,1.9)[:,7:-7]
    y=y[:,7:-7]
    e=p-y
    def smooth_l1(x,k=.05):return (x.square()+k*k).sqrt().mean()
    sc=rms(y-y.mean(1,keepdim=True))+.12
    loss=smooth_l1(e)
    loss=loss+smooth_l1((e-e.mean(1,keepdim=True))/sc)
    loss=loss+smooth_l1((e[:,6:]-e[:,:-6])*4)
    return loss

def report(pred,y):
    a=blur(pred,1.9)[:,7:-7]
    b=y[:,7:-7]
    def corr(p,q):
        p=p-p.mean(1,keepdim=True)
        q=q-q.mean(1,keepdim=True)
        return torch.mean(p*q,(1,2))/(rms(p)*rms(q)).flatten()
    return [float(v) for v in (corr(a,b).median(),corr(a[:,6:]-a[:,:-6],b[:,6:]-b[:,:-6]).median(),rms(a-b).median()*20)]

def save(net,path):
    values={k:v.detach().float().cpu().numpy() for k,v in net.state_dict().items()}
    np.savez_compressed(path,**values,dilations=np.array(DEPTH,dtype=np.int32))

def train(steps=8800):
    net=Model().to(device)
    print(sum(p.numel() for p in net.parameters()),'parameters',flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=1.e-3,weight_decay=.002)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0014,total_steps=steps,pct_start=.07)
    val,target=synth(384,150)
    start=time.monotonic()
    t0=start
    for i in range(steps):
        length=(150,180,240,120,300,150,240,150)[i%8]
        x,y=synth(96,length)
        pred=net(x)
        loss=objective(pred,y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),.5)
        opt.step()
        sch.step()
        if i in (0,25,100) or (i+1)%400==0 or time.monotonic()-t0>40 or i==steps-1:
            with torch.no_grad():stat=report(net(val),target)
            print(i+1,round(time.monotonic()-start,1),'sec, loss',round(loss.item(),5),
                  'median rho / change rho / rmse mHz',np.round(stat,4),flush=True)
            t0=time.monotonic()
            if i>=100:save(net,'chronos_flicker.npz')
            if t0-start>1200:break
    save(net,'chronos_flicker.npz')
    np.savez('chronos_check.npz',features=val[:3].cpu().numpy(),
             output=net(val[:3]).detach().cpu().numpy())
    print('Saved weights and synthetic self-test.',flush=True)

if __name__=='__main__':train()
