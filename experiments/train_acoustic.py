"""Acoustic residual experiment. No media or recorded signals enter training.

Concatenate app/audio_features.py, experiments/audio_sim.py and this file for
an isolated runtime. Both modules can also be imported normally. Time runs
at 2 Hz inside the network, with 10 Hz complex observations before it.
"""
import math
import os
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage as ndi

if 'synthesize' not in globals():
    from audio_sim import synthesize,fit_path
    from audio_features import acoustic_features,N_LINES

BASE = Path('/content') if Path('/content').is_dir() else Path('.')
SEED = 8361802
WIDTH = 64
ENCODER = 24
RATES = (1, 2, 4)
DEPTH = (1, 2, 4, 8, 16, 8, 4, 2, 1)
LENGTH = 480
STEPS = 7800
BANK = 10240
BATCH = 48


def generate_trial(seed):
    rng = np.random.default_rng(seed)
    y,v,s,h,initial = synthesize(rng,LENGTH)
    q = fit_path(v,s,h,initial)
    lines,aux,base = acoustic_features(v,s,h,q)
    def target(sigma):
        fine = ndi.gaussian_filter1d(y,sigma,mode='nearest')
        return fine[2::5]-base
    targets = np.c_[target(16.),target(9.5)].astype('f')
    return lines,aux,targets


def batch_from(index,count,workers=2):
    # This function generates only simulated phasors in memory.
    def one(j):
        return generate_trial(SEED+j)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [np.stack(parts,axis=0) for parts in zip(*pool.map(one,range(index,index+count)))]


if __name__ == '__main__':
    import torch
    from torch import nn
    import torch.nn.functional as F
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision('high')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    threadpool_limits(limits=1)
    print('Acoustic simulation. Accelerator',device,flush=True)
    if device=='cuda':print(torch.cuda.get_device_name(),flush=True)

    class Residual(nn.Module):
        def __init__(self,width,dilation):
            super().__init__()
            self.filter = nn.Conv1d(width,width,3,padding=dilation,dilation=dilation)
            self.mix = nn.Conv1d(width,width,1)
        def forward(self,x):
            return x+.55*self.mix(F.silu(self.filter(x)))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.start = nn.Conv1d(14,ENCODER,1)
            self.encoder = nn.Sequential(*[Residual(ENCODER,d) for d in RATES])
            self.line = nn.Conv1d(ENCODER,19,1)
            self.fuse = nn.Conv1d(58,WIDTH,1)
            self.temporal = nn.Sequential(*[Residual(WIDTH,d) for d in DEPTH])
            self.read = nn.Conv1d(WIDTH,3,1)
        def forward(self,lines,aux):
            b,t,k,f=lines.shape
            x = lines.permute(0,2,3,1).reshape(b*k,f,t)
            y = self.line(self.encoder(F.silu(self.start(x))))
            a = y.reshape(b,k,19,t).permute(0,3,1,2)
            weights = torch.softmax(a[:,:,:,:3],dim=2)
            encoded = (weights.transpose(2,3) @ a[:,:,:,3:]).reshape(b,t,48)
            z = torch.cat((encoded,aux),dim=2).transpose(1,2)
            return self.read(self.temporal(F.silu(self.fuse(z)))).transpose(1,2).float()

    def compare(result,y):
        error=result[:,:,:2]-y
        loss=error.mean(1,keepdim=True)
        centered=error-loss
        dev=(y-y.mean(1,keepdim=True)).square().mean(1,keepdim=True).sqrt().clamp(.6,3.)
        def robust(x):
            return torch.log1p(x.square()).mean()
        main=robust(centered/dev)
        shape=robust(centered.diff(dim=1)*3./dev.sqrt())
        bend=robust(centered.diff(n=2,dim=1)*4./dev.sqrt())
        # Quality is auxiliary only. It never directly authorizes a match.
        score=(.15+centered[:,:,0].detach().abs()).log()
        quality=robust(score-result[:,:,2])
        return main+shape*.85+bend*.28+.08*robust(loss/dev)+.04*quality

    def stats(x,y):
        raw=y-y.mean(1,keepdim=True)
        r=x[:,:,:2]-y
        r-=r.mean(1,keepdim=True)
        return torch.stack([x.std(1).median(0).values for x in
                            [raw,r,raw.diff(dim=1),r.diff(dim=1)]]).detach().cpu().numpy()

    def tensors(data):
        return [torch.from_numpy(a).to(device) for a in data]

    def learn():
        start=time.monotonic()
        model=Model().to(device)
        count=sum(p.numel() for p in model.parameters())
        print('Parameters',count,flush=True)
        opt=torch.optim.AdamW(model.parameters(),lr=.0014,weight_decay=.012)
        scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0014,total_steps=STEPS,pct_start=.08,
                                                       div_factor=8.,final_div_factor=15.)
        validation=tensors(batch_from(200000,192))
        print('Validation data ready',round(time.monotonic()-start,1),flush=True)
        buffers=[torch.empty((BANK,*v.shape[1:]),dtype=v.dtype,device=device) for v in validation]
        best=1.e6
        amp=device=='cuda'
        scaler=torch.amp.GradScaler('cuda',enabled=amp,init_scale=512.)
        with ThreadPoolExecutor(max_workers=1) as generator:
            pending=generator.submit(batch_from,0,320)
            size=0
            next_update=0
            for i in range(STEPS):
                if pending is not None and (i>=next_update or (i%30==0 and pending.done())):
                    batch=tensors(pending.result())
                    for b,d in zip(buffers,batch):
                        b[size:size+len(d)].copy_(d)
                    size+=len(batch[0])
                    pending=(generator.submit(batch_from,size,min(320,BANK-size))
                             if size<BANK else None)
                    next_update=(0 if size<960 else max(i+30,int(STEPS*size/BANK*.80)))
                    print('Examples',size,'step',i,'time',round(time.monotonic()-start,1),flush=True)
                j=torch.randint(0,size,(BATCH,),device=device)
                lines,aux,y=[v[j] for v in buffers]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device,dtype=torch.float16,enabled=amp):
                    out=model(lines,aux)
                loss=compare(out,y)
                if i%100==0 or i==STEPS-1:
                    if not torch.isfinite(loss):
                        raise RuntimeError('Non-finite training loss.')
                    print('Train',i,'loss',round(loss.item(),5),'elapsed',round(time.monotonic()-start,1),
                          flush=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(opt)
                scaler.update()
                scheduler.step()
                if i%300==0 or i==STEPS-1:
                    with torch.inference_mode():
                        pred=model(*validation[:2])
                        val=float(compare(pred,validation[2]))
                        print('Validation',i,round(val,5),
                              'raw and fitted, then changes',
                              np.round(stats(pred,validation[2]),4).tolist(),flush=True)
                        if val<best:
                            best=val
                            weights={k:v.detach().cpu().numpy() for k,v in model.state_dict().items()}
                            np.savez(BASE/'acoustic.npz',**weights)
                            np.savez(BASE/'acoustic_check.npz',
                                     lines=validation[0][0].cpu().numpy(),
                                     aux=validation[1][0].cpu().numpy(),
                                     result=pred[0].cpu().numpy())
        print('Completed acoustic simulation. Best validation loss',best,flush=True)

    learn()
