"""Train on simulated optical correlations. Export numeric weights and a parity case.

Run directly from experiments/, or concatenate mobile_sim.py before this file
to run on an isolated cloud worker. The script needs no recordings or calendar.
"""
import copy
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

if 'simulate_mobile' not in globals():
    from mobile_sim import simulate_mobile, MOBILE_LAGS, MOBILE_INPUTS

BASE = Path('/content') if Path('/content').is_dir() else Path('.')
SEED = 71493610
WIDTH = 96
DILATIONS = (1, 2, 4, 8, 16, 32, 16, 8, 4, 2, 1)
TICKS = 512
BANK = 32768
BATCH = 64
STEPS = 12600
STEM = 'motion'
PHASE = os.environ.get('CHRONOS_MULTIPHASE') == '1'
if PHASE:
    if 'fixtures' not in globals():
        from three_phase import PHASE_INPUTS, fixtures
    MOBILE_INPUTS = PHASE_INPUTS
    SEED = 88372021
    WIDTH = 128
    DILATIONS = (1, 2, 4, 8, 16, 32, 32, 16, 8, 4, 2, 1)
    BANK = 40960
    STEPS = 24480
    STEM = 'multiphase'


def generate(batch,ticks,device):
    return simulate_mobile(batch,ticks,device,fixtures if PHASE else None)


class Block(nn.Module):
    def __init__(self,width,d):
        super().__init__()
        self.filter = nn.Conv1d(width,width,3,padding=d,dilation=d)
        self.mix = nn.Conv1d(width,width,1)
    def forward(self,x):
        return x+.50*self.mix(F.silu(self.filter(x)))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Conv1d(MOBILE_INPUTS,WIDTH,1)
        self.blocks = nn.Sequential(*[Block(WIDTH,d) for d in DILATIONS])
        self.read = nn.Conv1d(WIDTH,3,1)
    def forward(self,x):
        return self.read(self.blocks(F.silu(self.start(x)))).float()


def objective(pred,target):
    # The first two outputs are in units of 40 mHz. The last output
    # estimates log uncertainty in units of 8 mHz. Bound the influence
    # of very difficult examples with a Student-like likelihood.
    e=40.*pred[:,:2]-target
    log=pred[:,2:3].clamp(-3.3,2.)
    scale=8.*log.exp()
    wr=(1./scale.detach()).square()
    bias=(wr*e).sum(2,keepdim=True)/wr.sum(2,keepdim=True)
    err=e-.77*bias
    nll=(log+1.6*torch.log1p((err/scale).square()/2.)).mean()
    def robust(a):
        return torch.log1p(a.square()).mean()
    a=robust(err/4.)
    b=robust(e.diff(dim=2)/.42)
    c=robust(e.diff(n=2,dim=2)/.16)
    d=robust(bias/9.)
    return .52*nll+.35*a+.70*b+.18*c+.16*d


def stats(pred,target):
    y=target[:,0]
    q=40.*pred[:,0]
    e=q-y
    a=e.std(1)
    d=e.diff(dim=1).std(1)*4.
    c=F.cosine_similarity(q-q.mean(1,keepdim=True),y-y.mean(1,keepdim=True),dim=1)
    return np.round(torch.stack((a.median(),d.median(),c.median(),(a<5.).float().mean(),
                                  (c>.90).float().mean())).cpu().numpy(),4).tolist()


def learn(steps=STEPS,bank=BANK,batch=BATCH):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    amp=device=='cuda'
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    start=time.monotonic()
    elapsed=lambda:round(time.monotonic()-start,1)
    print('Synthetic mobile training',torch.cuda.get_device_name() if amp else device,
          torch.__version__,flush=True)
    model=Model().to(device)
    teacher=copy.deepcopy(model).eval().requires_grad_(False)
    print(sum(k.numel() for k in model.parameters()),'parameters',flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=9.e-4,weight_decay=.004)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0013,total_steps=steps,
                pct_start=.07,div_factor=8.,final_div_factor=8.)
    scaler=torch.amp.GradScaler('cuda',enabled=amp,init_scale=512.)
    xv,yv=[],[]
    with torch.no_grad():
        for i in range(6):
            a,b,z=generate(64,TICKS,device)
            xv.append(a)
            yv.append(b)
        xv,yv=torch.cat(xv),torch.cat(yv)
        test=z[0].clone()
        verify=xv[-64].clone()
        del a,b,z
        x=torch.empty((bank,MOBILE_INPUTS,TICKS),dtype=torch.float16,device=device)
        y=torch.empty((bank,2,TICKS),device=device)
    print('Held out',len(yv),'simulations',elapsed(),flush=True)
    best=1.e6
    size=0
    cursor=0
    for step in range(steps):
        refill=PHASE and size==bank and step%18==0 and step<steps*.94
        if refill or size<bank and (size<1024 or step%9==0):
            count=64 if refill else 1024 if size==0 else min(128,bank-size)
            with torch.no_grad():
                for j in range(0,count,64):
                    p=cursor if refill else size+j
                    a,b,z=generate(min(64,count-j),TICKS,device)
                    x[p:p+len(a)]=a
                    y[p:p+len(b)]=b
                del a,b,z
            if refill:
                cursor=(cursor+count)%bank
            else:
                size+=count
        idx=torch.randint(0,size,(batch,),device=device)
        length=(TICKS,256,384,128)[step%4] if step%8!=7 else 80
        begin=(step*29)%(TICKS-length+1)
        section=slice(begin,begin+length)
        inp=x[idx,:,section].float()
        lab=y[idx,:,section]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device,dtype=torch.float16,enabled=amp):
            pred=model(inp)
        loss=objective(pred,lab)
        if step%120==0 or step==steps-1:
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            print('Step',step,'bank',size,'loss',round(loss.item(),5),'time',elapsed(),flush=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),.85)
        scaler.step(opt)
        scaler.update()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(teacher.parameters()),list(model.parameters()),
                                 max(.015,1./(1.+step)))
        if step%360==0 or step==steps-1:
            with torch.inference_mode():
                out=torch.cat([teacher(a) for a in xv.split(64)])
                val=float(objective(out,yv))
                print('Validation',step,round(val,5),'err/velocity/corr/under5/over90',
                      stats(out,yv),'time',elapsed(),flush=True)
                if val<best:
                    best=val
                    weights={k:v.detach().cpu().numpy() for k,v in teacher.state_dict().items()}
                    np.savez(BASE/(STEM+'.npz'),**weights)
                    np.savez(BASE/(STEM+'_check.npz'),z=test.cpu().numpy(),
                             x=verify.cpu().numpy(),out=out[-64].cpu().numpy())
    print('Finished simulated training',round(best,6),'time',elapsed(),flush=True)


if __name__ == '__main__':
    learn()
