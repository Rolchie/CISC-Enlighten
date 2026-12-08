import torch
from torch import nn
import torch.nn.functional as F

def conv(a,b,k=3,s=1): return nn.Conv2d(a,b,k,s,k//2)
def block(a,b): return nn.Sequential(conv(a,b),nn.GroupNorm(8,b),nn.SiLU(),conv(b,b),nn.GroupNorm(8,b),nn.SiLU())
def gamma(x): return 2*((x+1)/2).clamp(0,1).sqrt()-1
class Generator(nn.Module):
    def __init__(self):
        super().__init__(); self.e1=block(3,32); self.e2=block(32,64); self.e3=block(64,128); self.b=block(128,128)
        self.d3=block(256,128); self.d2=block(192,64); self.d1=block(96,32); self.out=conv(32,3)
    def forward(self,x):
        a=self.e1(x); b=self.e2(F.avg_pool2d(a,2)); c=self.e3(F.avg_pool2d(b,2)); d=self.b(F.avg_pool2d(c,2))
        def up(z,t): return torch.cat([F.interpolate(z,size=t.shape[-2:],mode='bilinear',align_corners=False),t],1)
        d=self.d3(up(d,c)); d=self.d2(up(d,b)); d=self.d1(up(d,a))
        return (gamma(x)+self.out(d).tanh()).clamp(-1,1)
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(6,32,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(32,64,4,2,1),nn.GroupNorm(8,64),nn.LeakyReLU(.2),nn.Conv2d(64,128,4,2,1),nn.GroupNorm(8,128),nn.LeakyReLU(.2),nn.Conv2d(128,1,4,1,1))
    def forward(self,x,y): return self.net(torch.cat([x,y],1))
def build(): return Generator()
def predict(model,x,seed=42): return model(x)
