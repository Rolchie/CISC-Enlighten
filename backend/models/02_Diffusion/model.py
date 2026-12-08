import torch
from torch import nn
import torch.nn.functional as F


def conv(a,b,k=3,s=1):

    return nn.Conv2d(a,b,k,s,k//2)


def luminance(x):

    return (
        0.299*x[:,0:1]
        +0.587*x[:,1:2]
        +0.114*x[:,2:3]
    )


def apply_gamma_map(x,gamma_map):

    # x: RGB image in [0,1].
    # gamma_map: physical gamma values in [0.15,0.85].

    x = x.float().clamp(0,1)

    gamma_map = gamma_map.float().clamp(
        0.15,0.85
    )

    if gamma_map.shape[-2:] != x.shape[-2:]:

        gamma_map = F.interpolate(
            gamma_map,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

    base = x.pow(0.5)

    lum = luminance(base)

    ratio = torch.exp(
        (gamma_map/0.5-1)
        *torch.log(lum.clamp_min(1e-4))
    )

    maximum_ratio = (
        1.0/base.amax(
            dim=1,
            keepdim=True
        ).clamp_min(1e-6)
    )

    ratio = torch.minimum(
        ratio,
        maximum_ratio
    )

    return (base*ratio).clamp(0,1)


def exposure_error(pred,target):

    a = luminance(pred)
    b = luminance(target)

    return torch.stack([

        (
            F.adaptive_avg_pool2d(a,(s,s))
            -F.adaptive_avg_pool2d(b,(s,s))
        ).abs().mean(dim=(1,2,3))

        for s in [8,16,32]

    ]).mean(dim=0)


def map_regularization(gamma_map):

    vertical = (
        gamma_map[...,1:,:]
        -gamma_map[...,:-1,:]
    ).abs().mean(dim=(1,2,3))

    horizontal = (
        gamma_map[...,1:]
        -gamma_map[...,:-1]
    ).abs().mean(dim=(1,2,3))

    smoothness = vertical+horizontal

    mean = gamma_map.mean(
        dim=(-2,-1),
        keepdim=True
    )

    deviation = (
        gamma_map-mean
    ).square().mean(dim=(1,2,3))

    return smoothness,deviation


class TimeBlock(nn.Module):

    def __init__(self,a,b):

        super().__init__()

        self.first = conv(a,b)

        self.time = nn.Linear(64,b)

        self.norm = nn.GroupNorm(8,b)

        self.last = conv(b,b)


    def forward(self,x,t):

        z = self.first(x)

        z = z+self.time(t)[:,:,None,None]

        z = F.silu(self.norm(z))

        return self.last(z)


class SpatialGammaDDPM(nn.Module):

    def __init__(self):

        super().__init__()

        self.te = nn.Sequential(
            nn.Linear(64,64),
            nn.SiLU(),
            nn.Linear(64,64)
        )

        # One noisy gamma channel and six RGB
        # conditioning channels.

        self.e1 = TimeBlock(7,32)

        self.e2 = TimeBlock(32,64)

        self.mid = TimeBlock(64,96)

        self.d2 = TimeBlock(160,64)

        self.d1 = TimeBlock(96,32)

        self.out = conv(32,1)

        # Exact conventional gamma initialization.
        # A zero normalized map corresponds to gamma 0.5.

        nn.init.zeros_(self.out.weight)

        nn.init.zeros_(self.out.bias)

        # Original 200-step cosine diffusion schedule.

        s = torch.linspace(0,1,201)

        a = torch.cos(
            (s+0.008)/1.008*torch.pi/2
        ).square()

        a = a/a[0]

        beta = (
            1-a[1:]/a[:-1]
        ).clamp(0.0001,0.999)

        self.register_buffer(
            "abar",
            (1-beta).cumprod(0)
        )


    def condition(self,x):

        x = x.float().clamp(0,1)

        gamma = x.pow(0.5)

        low = F.adaptive_avg_pool2d(
            x,(16,16)
        )

        enhanced = F.adaptive_avg_pool2d(
            gamma,(16,16)
        )

        return (
            torch.cat([low,enhanced],dim=1)
            *2-1
        )


    def forward(self,z,condition,t):

        frequencies = torch.exp(
            -torch.arange(
                32,device=z.device
            )*9.21034/31
        )

        u = t.float()[:,None]*frequencies[None]

        embedding = self.te(
            torch.cat(
                [u.sin(),u.cos()],
                dim=1
            )
        )

        a = self.e1(
            torch.cat([z,condition],dim=1),
            embedding
        )

        b = self.e2(
            F.avg_pool2d(a,2),
            embedding
        )

        c = self.mid(
            F.avg_pool2d(b,2),
            embedding
        )

        c = self.d2(

            torch.cat([

                F.interpolate(
                    c,
                    size=b.shape[-2:],
                    mode="nearest"
                ),

                b

            ],dim=1),

            embedding
        )

        c = self.d1(

            torch.cat([

                F.interpolate(
                    c,
                    size=a.shape[-2:],
                    mode="nearest"
                ),

                a

            ],dim=1),

            embedding
        )

        return self.out(c).tanh()


    def objective(self,x,y,gamma_target):

        # Convert physical gamma to normalized [-1,1].

        clean = (
            (gamma_target.float()-0.5)/0.35
        ).clamp(-1,1)

        # Forward diffusion at a random timestep.

        t = torch.randint(

            0,len(self.abar),

            (len(x),),

            device=x.device
        )

        a = self.abar[t,None,None,None]

        noise = torch.randn_like(clean)

        z = (
            a.sqrt()*clean
            +(1-a).sqrt()*noise
        )

        condition = self.condition(x)

        prediction = self(
            z,condition,t
        ).float()

        # Genuine clean-state diffusion objective.

        mse = F.mse_loss(
            prediction,clean
        )

        predicted_gamma = (
            0.5+0.35*prediction
        )

        enhanced = apply_gamma_map(
            x,predicted_gamma
        )

        image_loss = F.l1_loss(
            enhanced,y.float()
        )

        smoothness,deviation = (
            map_regularization(predicted_gamma)
        )

        # Image-space supervision and illumination
        # regularization supplement the diffusion MSE.

        total = (

            mse

            +0.25*image_loss

            +0.03*smoothness.mean()

            +0.02*deviation.mean()
        )

        return total,{

            "diffusion_mse":mse,

            "image_L1":image_loss,

            "gamma_smoothness":
                smoothness.mean(),

            "gamma_deviation":
                deviation.mean()
        }


def build():

    return SpatialGammaDDPM()


@torch.inference_mode()
def predict(model,x,seed=6042,steps=20,return_map=False):

    assert 2 <= steps <= len(model.abar)

    model.eval()

    condition = model.condition(x)

    generator = torch.Generator(
        device=x.device
    ).manual_seed(int(seed))

    z = torch.randn(
        (len(x),1,16,16),
        generator=generator,
        device=x.device,
        dtype=torch.float32
    )

    timesteps = torch.linspace(

        len(model.abar)-1,

        0,

        steps

    ).round().long().tolist()

    # Deterministic DDIM-style reverse diffusion.

    for k,t in enumerate(timesteps):

        ti = torch.full(
            (len(x),),
            t,
            device=x.device,
            dtype=torch.long
        )

        a = model.abar[t]

        clean = model(
            z,condition,ti
        ).float()

        eps = (

            z-a.sqrt()*clean

        )/(1-a).sqrt().clamp_min(1e-6)

        if k==len(timesteps)-1:

            z = clean

        else:

            an = model.abar[
                timesteps[k+1]
            ]

            z = (
                an.sqrt()*clean
                +(1-an).sqrt()*eps
            )

    gamma_map = (
        0.5+0.35*z
    ).clamp(0.15,0.85)

    enhanced = apply_gamma_map(
        x,gamma_map
    )

    if return_map:

        return enhanced,gamma_map

    return enhanced
