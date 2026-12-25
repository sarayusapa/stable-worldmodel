"""LeWM and DINO-WM, built from the repo's modules, with one interface.

    wm = build('lewm' | 'dinowm', act_in)        # act_in = frameskip * A
    wm = load(path)                              # our checkpoint or HF LeWM
    z  = wm.encode(pixels_uint8)                 # (B, T, *tok)
    zh = wm.predict_next(z, actions)             # (B, T-1, *tok): z_hat[t+1]
    f  = wm.pool(z)                              # (B, T, D) flat features

LeWM (Maes et al., 2026): ViT-tiny/14 encoder trained jointly, CLS token
-> projector (192-d), AdaLN predictor over a 3-frame history, SIGReg.
DINO-WM (Zhou et al., 2024): frozen DINOv2-small patch tokens (256 x 384),
action embedding concatenated per patch, causal predictor over 3 frames.
V-JEPA 2 (Assran et al., 2025), kinds 'vjepa2_l' / '_h' / '_g': frozen
V-JEPA 2 video encoder; each frame is fed as a 2-frame tubelet of itself
(as V-JEPA 2-AC does), at 256 px. Its 16x16 patch tokens are average-pooled
to 8x8 = 64 tokens to keep the predictor cheap. Then the same causal,
action-conditioned predictor as DINO-WM is trained on top (V-JEPA 2-AC
recipe: frozen encoder + trained action-conditioned predictor; our
predictor is smaller than their 300M one).
No proprio input: the latent comes from pixels (+ actions) only.
"""

import json
import os

import torch
from torch import nn
from torch.nn import functional as F

from stable_worldmodel.wm.lewm import LeWM
from stable_worldmodel.wm.lewm.module import MLP, Embedder, Predictor
from stable_worldmodel.wm.prejepa.module import (
    CausalPredictor,
    Embedder as PatchActEmbedder,
    create_backbone,
)
from stable_worldmodel.wm.prejepa.prejepa import PreJEPA
from stable_worldmodel.wm.loss import VCReg

_VCREG = VCReg()

HISTORY = 3
VJEPA2_HF = {'vjepa2_l': 'facebook/vjepa2-vitl-fpc64-256',
             'vjepa2_h': 'facebook/vjepa2-vith-fpc64-256',
             'vjepa2_g': 'facebook/vjepa2-vitg-fpc64-256'}
VJEPA2_GRID = 8
# Supervised baseline (R6b): ViT-B/16 pretrained on ImageNet-21k and fine-tuned
# on ImageNet-1k with labels. Same frozen-encoder recipe as V-JEPA 2.
SUPVIT_HF = 'google/vit-base-patch16-224'
FROZEN = tuple(VJEPA2_HF) + ('supvit',)  # frozen encoder + trained predictor
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def vit_tiny(image_size=224, patch_size=14):
    from transformers import ViTConfig, ViTModel

    cfg = ViTConfig(hidden_size=192, num_hidden_layers=12,
                    num_attention_heads=3, intermediate_size=768,
                    image_size=image_size, patch_size=patch_size)
    m = ViTModel(cfg, add_pooling_layer=False, use_mask_token=False)
    m.config.interpolate_pos_encoding = True
    return m


def to_input(pixels):
    """uint8 (N, H, W, 3) or (N, 3, H, W) -> ImageNet-normalised float."""
    x = pixels
    if x.shape[-1] == 3:
        x = x.permute(0, 3, 1, 2)
    x = x.float() / 255.0
    if x.shape[-1] != 224:
        x = F.interpolate(x, size=224, mode='bilinear', align_corners=False)
    return (x - IMNET_MEAN.to(x.device)) / IMNET_STD.to(x.device)


class RealWM(nn.Module):
    def __init__(self, kind, act_in, act_emb_dinowm=10):
        super().__init__()
        self.kind, self.act_in = kind, act_in
        if kind in ('lewm', 'pldm'):  # pldm: same net, VCReg objective
            self.m = LeWM(
                encoder=vit_tiny(),
                predictor=Predictor(num_frames=HISTORY, input_dim=192,
                                    hidden_dim=192, output_dim=192, depth=6,
                                    heads=16, mlp_dim=2048, dim_head=64,
                                    dropout=0.1, emb_dropout=0.0),
                action_encoder=Embedder(input_dim=act_in, emb_dim=192),
                projector=MLP(192, 2048, 192, norm_fn=nn.BatchNorm1d),
                pred_proj=MLP(192, 2048, 192, norm_fn=nn.BatchNorm1d),
            )
        elif kind == 'dinowm':
            enc = create_backbone('dinov2_small')
            enc.requires_grad_(False)
            self.pix_dim, self.n_patch = 384, 256
            self.m = PreJEPA(
                encoder=enc,
                predictor=CausalPredictor(
                    num_patches=self.n_patch, num_frames=HISTORY,
                    dim=self.pix_dim + act_emb_dinowm, depth=6, heads=16,
                    mlp_dim=2048, dim_head=64, dropout=0.1, emb_dropout=0.0),
                extra_encoders=nn.ModuleDict({'action': PatchActEmbedder(
                    in_chans=act_in, emb_dim=act_emb_dinowm)}),
                history_size=HISTORY, num_pred=1)
        elif kind in VJEPA2_HF:
            from transformers import VJEPA2Model
            enc = VJEPA2Model.from_pretrained(VJEPA2_HF[kind],
                                              torch_dtype=torch.bfloat16)
            enc.requires_grad_(False)
            enc.eval()
            self.pix_dim = enc.config.hidden_size
            self.n_patch = VJEPA2_GRID ** 2
            self.m = PreJEPA(
                encoder=enc,
                predictor=CausalPredictor(
                    num_patches=self.n_patch, num_frames=HISTORY,
                    dim=self.pix_dim + act_emb_dinowm, depth=6, heads=16,
                    mlp_dim=2048, dim_head=64, dropout=0.1, emb_dropout=0.0),
                extra_encoders=nn.ModuleDict({'action': PatchActEmbedder(
                    in_chans=act_in, emb_dim=act_emb_dinowm)}),
                history_size=HISTORY, num_pred=1)
        elif kind == 'supvit':
            from transformers import ViTModel
            enc = ViTModel.from_pretrained(SUPVIT_HF, add_pooling_layer=False)
            enc.requires_grad_(False)
            enc.eval()
            self.pix_dim = enc.config.hidden_size
            self.n_patch = VJEPA2_GRID ** 2
            self.m = PreJEPA(
                encoder=enc,
                predictor=CausalPredictor(
                    num_patches=self.n_patch, num_frames=HISTORY,
                    dim=self.pix_dim + act_emb_dinowm, depth=6, heads=16,
                    mlp_dim=2048, dim_head=64, dropout=0.1, emb_dropout=0.0),
                extra_encoders=nn.ModuleDict({'action': PatchActEmbedder(
                    in_chans=act_in, emb_dim=act_emb_dinowm)}),
                history_size=HISTORY, num_pred=1)
        else:
            raise KeyError(kind)

    def encode_supvit(self, x, chunk=256):
        """x: ImageNet-normalised (N, 3, 224, 224) -> (N, 64, 768) tokens.
        google/vit-base expects mean 0.5 / std 0.5, so renormalise first."""
        x = x * IMNET_STD.to(x.device) + IMNET_MEAN.to(x.device)
        x = (x - 0.5) / 0.5
        out = []
        for i in range(0, len(x), chunk):
            with torch.no_grad():
                h = self.m.backbone(pixel_values=x[i:i + chunk]).last_hidden_state[:, 1:]
            g = int(h.shape[1] ** 0.5)
            h = h.reshape(-1, g, g, h.shape[-1]).permute(0, 3, 1, 2).float()
            h = F.adaptive_avg_pool2d(h, VJEPA2_GRID)
            out.append(h.flatten(2).transpose(1, 2))
        return torch.cat(out)

    def encode_vjepa2(self, x, chunk=128):
        """x: ImageNet-normalised (N, 3, 224, 224) -> (N, 64, D) tokens."""
        out = []
        for i in range(0, len(x), chunk):
            xi = F.interpolate(x[i:i + chunk], size=256, mode='bilinear',
                               align_corners=False)
            v = xi.unsqueeze(1).expand(-1, 2, -1, -1, -1)  # 2-frame tubelet
            with torch.no_grad():
                h = self.m.backbone(pixel_values_videos=v.to(torch.bfloat16),
                                    skip_predictor=True).last_hidden_state
            g = int(h.shape[1] ** 0.5)
            h = h.reshape(-1, g, g, h.shape[-1]).permute(0, 3, 1, 2).float()
            h = F.adaptive_avg_pool2d(h, VJEPA2_GRID)
            out.append(h.flatten(2).transpose(1, 2))
        return torch.cat(out)

    # ------------------------------------------------------------ encode
    def encode(self, pixels):
        """pixels uint8 (B, T, H, W, 3) -> LeWM (B,T,192) | DINO (B,T,256,384)."""
        B, T = pixels.shape[:2]
        x = to_input(pixels.flatten(0, 1))
        if self.kind in ('lewm', 'pldm'):
            out = self.m.encoder(x, interpolate_pos_encoding=True)
            z = self.m.projector(out.last_hidden_state[:, 0])
            return z.view(B, T, -1)
        if self.kind in VJEPA2_HF:
            z = self.encode_vjepa2(x)
            return z.reshape(B, T, *z.shape[1:])
        if self.kind == 'supvit':
            z = self.encode_supvit(x)
            return z.reshape(B, T, *z.shape[1:])
        with torch.no_grad():
            out = self.m.backbone(x, interpolate_pos_encoding=True)
        z = out.last_hidden_state[:, 1:]
        return z.reshape(B, T, *z.shape[1:])

    # ----------------------------------------------------------- predict
    def _step(self, z, a):
        """One predictor call on a history z (B,H,...) with action blocks
        a (B,H,act_in); returns the prediction for the frame after the last."""
        if self.kind in ('lewm', 'pldm'):
            ae = self.m.action_encoder(a)
            return self.m.predict(z, ae)[:, -1]
        ae = self.m.extra_encoders['action'](a.float())  # (B, H, e)
        ae = ae.unsqueeze(2).expand(-1, -1, z.shape[2], -1)
        pred = self.m.predict(torch.cat([z, ae.to(z.dtype)], -1))
        return pred[:, -1, :, :self.pix_dim]

    def predict_next(self, z, actions):
        """z (B,T,...), actions (B,T,act_in) [block leaving frame t] ->
        z_hat (B, T-1, ...) where z_hat[:, t] predicts z[:, t+1] from the
        history frames max(0, t-2)..t."""
        T = z.shape[1]
        outs = []
        for t in range(T - 1):
            lo = max(0, t - HISTORY + 1)
            outs.append(self._step(z[:, lo:t + 1], actions[:, lo:t + 1]))
        return torch.stack(outs, 1)

    # -------------------------------------------------------------- loss
    def loss(self, pixels, actions, sigreg=None, sigreg_weight=0.09, z=None):
        """Training loss on clips of HISTORY+1 frames (z: cached latents)."""
        if z is None:
            z = self.encode(pixels)  # (B, 4, ...)
        if self.kind == 'pldm':  # PLDM recipe (scripts/train/config/pldm.yaml)
            ae = self.m.action_encoder(actions[:, :HISTORY])
            pred = self.m.predict(z[:, :HISTORY], ae)
            pl = (pred - z[:, 1:HISTORY + 1]).pow(2).mean()
            r = _VCREG(z.float())
            ta = F.mse_loss(z[:, :-1], z[:, 1:])
            tot = pl + 18 * r['std_loss'] + 0.7 * r['std_t_loss'] + 12 * r['cov_loss'] + 0.2 * ta
            return tot, {'pred': pl.item(), 'std': r['std_loss'].item()}
        if self.kind == 'lewm':
            ae = self.m.action_encoder(actions[:, :HISTORY])
            pred = self.m.predict(z[:, :HISTORY], ae)
            pl = (pred - z[:, 1:HISTORY + 1]).pow(2).mean()
            sl = sigreg(z.transpose(0, 1)) if sigreg is not None else 0 * pl
            return pl + sigreg_weight * sl, {'pred': pl.item(),
                                             'sigreg': float(sl)}
        ae = self.m.extra_encoders['action'](actions[:, :HISTORY].float())
        ae = ae.unsqueeze(2).expand(-1, -1, z.shape[2], -1)
        pred = self.m.predict(torch.cat([z[:, :HISTORY], ae.to(z.dtype)], -1))
        pl = F.mse_loss(pred[..., :self.pix_dim], z[:, 1:HISTORY + 1].detach())
        return pl, {'pred': pl.item()}

    # -------------------------------------------------------------- pool
    def pool(self, z):
        """Flat per-frame features: LeWM 192-d; DINO 4x4 grid x 384."""
        if self.kind in ('lewm', 'pldm'):
            return z
        lead = z.shape[:-2]
        g = int(self.n_patch ** 0.5)
        x = z.reshape(-1, g, g, self.pix_dim).permute(0, 3, 1, 2)
        x = F.adaptive_avg_pool2d(x.float(), 4)
        return x.flatten(1).reshape(*lead, -1)

    def trainable(self):
        if self.kind in ('lewm', 'pldm'):
            return self.m.parameters()
        return [p for n, p in self.m.named_parameters()
                if not n.startswith('backbone.')]


def build(kind, act_in):
    return RealWM(kind, act_in)


def save(wm, path, extra=None):
    os.makedirs(path, exist_ok=True)
    sd = wm.m.state_dict()
    if wm.kind in FROZEN:  # frozen HF encoder: don't store it
        sd = {k: v for k, v in sd.items() if not k.startswith('backbone.')}
    torch.save(sd, os.path.join(path, 'weights.pt'))
    meta = {'kind': wm.kind, 'act_in': wm.act_in, **(extra or {})}
    json.dump(meta, open(os.path.join(path, 'meta.json'), 'w'), indent=1)


_VIT_RENAMES = [
    ('encoder.encoder.layer.', 'encoder.layers.'),
    ('.attention.attention.query.', '.attention.q_proj.'),
    ('.attention.attention.key.', '.attention.k_proj.'),
    ('.attention.attention.value.', '.attention.v_proj.'),
    ('.attention.output.dense.', '.attention.o_proj.'),
    ('.intermediate.dense.', '.mlp.fc1.'),
    ('.output.dense.', '.mlp.fc2.'),
]


def remap_vit_keys(sd, model_keys):
    """HF ViT checkpoints saved with transformers 4.x use the old layer
    names; transformers 5 renamed them. Map old -> new where needed."""
    if all(k in model_keys for k in sd):
        return sd
    out = {}
    for k, v in sd.items():
        nk = k
        if k not in model_keys and k.startswith('encoder.encoder.layer.'):
            for a, b in _VIT_RENAMES:
                nk = nk.replace(a, b)
        out[nk] = v
    return out


def load(path):
    """Our checkpoint dir (meta.json + weights.pt) or an HF LeWM dir
    (config.json + weights.pt, e.g. quentinll/lewm-reacher)."""
    meta_p = os.path.join(path, 'meta.json')
    if os.path.exists(meta_p):
        meta = json.load(open(meta_p))
        wm = RealWM(meta['kind'], meta['act_in'])
    else:
        cfg = json.load(open(os.path.join(path, 'config.json')))
        wm = RealWM('lewm', cfg['action_encoder']['input_dim'])
    sd = torch.load(os.path.join(path, 'weights.pt'), map_location='cpu')
    if isinstance(sd, dict) and 'state_dict' in sd:
        sd = sd['state_dict']
    sd = remap_vit_keys(sd, set(wm.m.state_dict()))
    missing, unexpected = wm.m.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f'[load] missing {len(missing)} unexpected {len(unexpected)}: '
              f'{missing[:5]} {unexpected[:5]}')
    return wm
