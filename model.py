"""Two-stream RGB + HSI CNN. Based on Li et al. 2020 (TGRS)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SE(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        h = max(c // r, 1)
        self.fc1 = nn.Linear(c, h)
        self.fc2 = nn.Linear(h, c)

    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1).flatten(1)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s), inplace=True)))
        return x * s.view(s.size(0), s.size(1), 1, 1)


class SEConv(nn.Module):
    def __init__(self, ci, co, stride=1, r=4):
        super().__init__()
        self.conv = nn.Conv2d(ci, co, 3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(co)
        self.se = SE(co, r)

    def forward(self, x):
        return self.se(F.relu(self.bn(self.conv(x)), inplace=True))


class SERes(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)
        self.se = SE(c, r)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        y = self.se(self.b2(self.c2(y)))
        return F.relu(x + y, inplace=True)


class HSIStream(nn.Module):
    """Shallow + SE-Conv. Input (B, 24, 256, 256) -> (B, 64)."""
    def __init__(self, in_ch=24, r=4):
        super().__init__()
        self.b1 = SEConv(in_ch, 32, r=r)
        self.b2 = SEConv(32, 64, r=r)
        self.b3 = SEConv(64, 64, r=r)
        self.pool = nn.MaxPool2d(4)

    def forward(self, x):
        x = self.b3(self.b2(self.b1(x)))
        x = self.pool(x)
        return F.adaptive_avg_pool2d(x, 1).flatten(1)


class RGBStream(nn.Module):
    """Deep + SE-Res. Input (B, 3, 256, 256) -> (B, 256)."""
    def __init__(self, in_ch=3, r=4):
        super().__init__()
        self.d1 = SEConv(in_ch, 32, stride=2, r=r)
        self.r1a = SERes(32, r); self.r1b = SERes(32, r)
        self.d2 = SEConv(32, 64, stride=2, r=r)
        self.r2a = SERes(64, r); self.r2b = SERes(64, r)
        self.d3 = SEConv(64, 128, stride=2, r=r)
        self.r3a = SERes(128, r); self.r3b = SERes(128, r)
        self.d4 = SEConv(128, 256, stride=2, r=r)

    def forward(self, x):
        x = self.r1b(self.r1a(self.d1(x)))
        x = self.r2b(self.r2a(self.d2(x)))
        x = self.r3b(self.r3a(self.d3(x)))
        x = self.d4(x)
        return F.adaptive_avg_pool2d(x, 1).flatten(1)


class TwoStream(nn.Module):
    """Fusion: concat -> FC(L2 on W1) -> sigmoid -> FC -> logits."""
    def __init__(self, num_classes, hsi_bands=24, rgb_ch=3, r=4, mode='both'):
        super().__init__()
        assert mode in ('both', 'rgb', 'hsi')
        self.mode = mode
        self.hsi = HSIStream(hsi_bands, r) if mode != 'rgb' else None
        self.rgb = RGBStream(rgb_ch, r) if mode != 'hsi' else None
        feat_dim = (64 if mode != 'rgb' else 0) + (256 if mode != 'hsi' else 0)
        self.fc1 = nn.Linear(feat_dim, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, rgb, hsi):
        feats = []
        if self.mode != 'rgb':
            feats.append(self.hsi(hsi))
        if self.mode != 'hsi':
            feats.append(self.rgb(rgb))
        y = torch.cat(feats, dim=1) if len(feats) > 1 else feats[0]
        h = torch.sigmoid(self.fc1(y))
        return self.fc2(h)

    def fusion_l2(self):
        return self.fc1.weight.pow(2).sum()
