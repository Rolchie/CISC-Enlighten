
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialGammaGAN(nn.Module):

    def __init__(self, backbone):

        super().__init__()

        self.backbone = backbone

        # Original RGB reconstruction layer is unused.
        self.backbone.out.requires_grad_(False)

        # 32 U-Net feature channels
        # + 3 original image channels
        # + 3 gamma-enhanced image channels.

        self.gamma_head = nn.Sequential(
            nn.Conv2d(38,32,3,padding=1),
            nn.GELU(),
            nn.Conv2d(32,16,3,padding=1),
            nn.GELU(),
            nn.Conv2d(16,1,1)
        )

        # Start from conventional gamma correction.
        nn.init.zeros_(self.gamma_head[-1].weight)
        nn.init.zeros_(self.gamma_head[-1].bias)

    def extract_features(self, context):

        b = self.backbone

        a = b.e1(context)

        c = b.e2(
            F.avg_pool2d(a,2)
        )

        d = b.e3(
            F.avg_pool2d(c,2)
        )

        z = b.b(
            F.avg_pool2d(d,2)
        )

        def up(features, skip):

            resized = F.interpolate(
                features,
                size=skip.shape[-2:],
                mode='bilinear',
                align_corners=False
            )

            return torch.cat(
                [resized,skip],
                dim=1
            )

        z = b.d3(up(z,d))
        z = b.d2(up(z,c))
        z = b.d1(up(z,a))

        return z

    @staticmethod
    def apply_gamma_map(x,gamma_map):

        # x is original RGB in [0,1].

        g = x.clamp(0,1).pow(0.5)

        luminance = (
            0.299*g[:,0:1]
            + 0.587*g[:,1:2]
            + 0.114*g[:,2:3]
        )

        ratio = torch.exp(
            (gamma_map/0.5-1)
            * torch.log(
                luminance.clamp_min(1e-4)
            )
        )

        # Prevent saturation-induced changes in RGB ratios.
        max_gain = 1.0 / (
            g.amax(
                dim=1,
                keepdim=True
            ).clamp_min(1e-6)
        )

        ratio = torch.minimum(
            ratio,max_gain
        )

        return (g*ratio).clamp(0,1)

    def forward(self,x,return_map=False):

        # Existing GAN interface uses [-1,1].
        original = (
            (x.float()+1)/2
        ).clamp(0,1)

        gamma_image = original.pow(0.5)

        context = F.interpolate(
            gamma_image,
            size=(128,128),
            mode='bilinear',
            align_corners=False,
            antialias=True
        )

        # Analyze the gamma-enhanced image.
        features = self.extract_features(
            context*2-1
        )

        features = F.adaptive_avg_pool2d(
            features,(16,16)
        )

        original_context = F.adaptive_avg_pool2d(
            original,(16,16)
        )

        gamma_context = F.adaptive_avg_pool2d(
            gamma_image,(16,16)
        )

        combined = torch.cat(
            [
                features,
                original_context,
                gamma_context
            ],
            dim=1
        )

        raw_map = self.gamma_head(
            combined
        ).float()

        gamma_grid = (
            0.5 + 0.35*torch.tanh(raw_map)
        )

        gamma_map = F.interpolate(
            gamma_grid,
            size=original.shape[-2:],
            mode='bilinear',
            align_corners=False
        )

        enhanced = self.apply_gamma_map(
            original,gamma_map
        )

        # Maintain compatibility with the existing
        # discriminator and training functions.
        output = enhanced*2-1

        if return_map:
            return output,gamma_map

        return output
