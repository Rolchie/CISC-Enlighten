
import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialGammaTransformer(nn.Module):

    def __init__(self, backbone):

        super().__init__()

        self.backbone = backbone

        # The original RGB output projection is unused.
        self.backbone.body[0].denoiser.mapping.requires_grad_(
            False
        )

        self.gamma_head = nn.Sequential(
            nn.Conv2d(46,32,3,padding=1),
            nn.GELU(),
            nn.Conv2d(32,16,3,padding=1),
            nn.GELU(),
            nn.Conv2d(16,1,1)
        )

        # Zero initialization makes the initial output
        # equivalent to ordinary gamma correction.
        nn.init.zeros_(self.gamma_head[-1].weight)
        nn.init.zeros_(self.gamma_head[-1].bias)

    def transformer_features(self, g):

        stage = self.backbone.body[0]
        denoiser = stage.denoiser

        illumination, illumination_map = stage.estimator(g)

        enhanced = g * illumination_map + g

        features = denoiser.embedding(enhanced)

        skips = []
        illumination_skips = []

        # Original Retinexformer encoder.
        for attention, down, illumination_down in (
            denoiser.encoder_layers
        ):

            features = attention(features,illumination)

            skips.append(features)
            illumination_skips.append(illumination)

            features = down(features)
            illumination = illumination_down(illumination)

        # Original Transformer bottleneck.
        features = denoiser.bottleneck(
            features,illumination
        )

        # Original Retinexformer decoder.
        for i,(up,fusion,attention) in enumerate(
            denoiser.decoder_layers
        ):

            idx = len(skips)-1-i

            features = up(features)

            features = fusion(
                torch.cat(
                    [features,skips[idx]],
                    dim=1
                )
            )

            features = attention(
                features,
                illumination_skips[idx]
            )

        return features

    def forward(self, x, return_map=False):

        x = x.float().clamp(0,1)

        # Gamma is our enhancement foundation.
        g = x.pow(0.5)

        # Analyze lighting at a lower spatial resolution.
        context = F.interpolate(
            g,
            size=(128,128),
            mode='bilinear',
            align_corners=False,
            antialias=True
        )

        features = self.transformer_features(context)

        # Generate a coarse illumination map.
        features = F.adaptive_avg_pool2d(
            features,(16,16)
        )

        dark_context = F.adaptive_avg_pool2d(
            x,(16,16)
        )

        gamma_context = F.adaptive_avg_pool2d(
            g,(16,16)
        )

        combined = torch.cat(
            [features,dark_context,gamma_context],
            dim=1
        )

        raw_map = self.gamma_head(combined).float()

        # Effective gamma range: 0.15 to 0.85.
        gamma_grid = 0.5 + 0.35*torch.tanh(raw_map)

        gamma_map = F.interpolate(
            gamma_grid,
            size=x.shape[-2:],
            mode='bilinear',
            align_corners=False
        )

        # Calculate luminance from the gamma-corrected image.
        luminance = (
            0.299*g[:,0:1]
            + 0.587*g[:,1:2]
            + 0.114*g[:,2:3]
        )

        # Adjust luminance while retaining RGB ratios.
        # Gamma = 0.5 produces a multiplier of exactly 1.
        ratio = torch.exp(
            (gamma_map/0.5-1)
            * torch.log(luminance.clamp_min(1e-4))
        )

        # Prevent channel saturation from changing color ratios.
        maximum_gain = 1.0 / (
            g.amax(dim=1,keepdim=True).clamp_min(1e-6)
        )

        ratio = torch.minimum(
            ratio,maximum_gain
        )

        result = (g*ratio).clamp(0,1)

        if return_map:
            return result,gamma_map

        return result
