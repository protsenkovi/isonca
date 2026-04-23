import torch
import torch.nn.functional as F
import torchvision
import numpy as np

from utils import sharpen_filter

# --- THE FIX: Explicitly set device for global filters ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Apply the device to lap6. nhood_kernel will automatically inherit it.
lap6 = torch.tensor([[0.0, 2.0, 2.0], [2.0, -12.0, 2.0], [2.0, 2.0, 0.0]], device=device)
nhood_kernel = (lap6 != 0.0).to(torch.float32)

def perchannel_conv(x, filters):
    b, ch, h, w = x.shape
    y = x.reshape(b * ch, 1, h, w)
    y = F.pad(y, [1, 1, 1, 1], 'circular')
    y = F.conv2d(y, filters[:, None])
    return y.reshape(b, -1, h, w)

def perception(state):
    state_lap = perchannel_conv(state, lap6[None, :])
    return torch.cat([state, state_lap], 1)

def get_alive_mask(x):
    mature = (x[:, 3:4] > 0.1).to(torch.float32)
    return perchannel_conv(mature, nhood_kernel[None, :]) > 0.5

class CA(torch.nn.Module):
    def __init__(self, chn, hidden_n, scalar_chn):
        super().__init__()
        self.chn = chn
        self.scalar_chn = scalar_chn
        perc_n = perception(torch.zeros([1, chn, 8, 8])).shape[1]
        print(f"Initializing CA -> perc_n: {perc_n}, hidden_n: {hidden_n}")

        self.w1 = torch.nn.Linear(perc_n, hidden_n)
        self.w2 = torch.nn.Linear(hidden_n, chn, bias=False)
        self.w2.weight.data.zero_()
        
    # def __init__(self, chn, hidden_n, scalar_chn):
    #     super().__init__()
    #     self.chn = chn
    #     self.scalar_chn = scalar_chn
    #     perc_n = perception(torch.zeros([1, chn, 8, 8])).shape[1]
        
    #     self.w1 = torch.nn.Linear(perc_n, hidden_n)
    #     self.w2 = torch.nn.Linear(hidden_n, chn, bias=False)
        
    #     # --- SIREN Initialization ---
    #     # We use a frequency factor (omega) of 30.0 for the first layer
    #     self.omega_0 = 3.0
    #     with torch.no_grad():
    #         # First layer initialization for Sine
    #         self.w1.weight.uniform_(-1 / perc_n, 1 / perc_n)
    #         self.w1.bias.uniform_(-1 / perc_n, 1 / perc_n)
            
    #         # Keep second layer at zero to maintain the identity-residual start
    #         self.w2.weight.data.zero_()
    
    def forward(self, x, update_rate=0.5):
        alive = get_alive_mask(x)
        y = perception(x)
        
        y = y.permute(0, 2, 3, 1)
        
        # Apply Sine with omega scaling
        # y = torch.sin(self.omega_0 * self.w1(y)) 
        y = torch.relu(self.w1(y))
        y = self.w2(y)
        
        y = y.permute(0, 3, 1, 2)
        
        b, c, h, w = y.shape
        update_mask = (torch.rand(b, 1, h, w) + update_rate).floor()
        x = x + y * update_mask
        
        if self.scalar_chn == self.chn:
            x = x * alive
        else:
            x = torch.cat([x[:, :self.scalar_chn] * alive, x[:, self.scalar_chn:] % (np.pi * 2.0)], 1)
        return x

    def seed(self, n, sz=128, angle=None, seed_size=1):
        x = torch.zeros(n, self.chn, sz, sz)
        if self.scalar_chn != self.chn:
            x[:, -1] = torch.rand(n, sz, sz) * np.pi * 2.0
        r, s = sz // 2, seed_size
        x[:, 3:self.scalar_chn, r:r+s, r:r+s] = 1.0
        if angle is not None:
            x[:, -1, r:r+s, r:r+s] = angle
        return x

def make_circle_masks(n, h, w):
    x = np.linspace(-1.0, 1.0, w)[None, None, :]
    y = np.linspace(-1.0, 1.0, h)[None, :, None]
    center = np.random.uniform(-0.5, 0.5, [2, n, 1, 1])
    r = np.random.uniform(0.1, 0.4, [n, 1, 1])
    x, y = (x - center[0]) / r, (y - center[1]) / r
    mask = (x * x + y * y < 1.0).astype(np.float32)
    return mask


class InvariantLoss:
    def __init__(self, target, target_size, mirror=False, hex_grid=False, xy2hex=None, skip_target_resize=False):
        self.mirror = mirror
        self.channel_n = target.shape[0]
        self.target_size = target_size
        W = target.shape[-1] * 2
        self.r = r = torch.linspace(0.5 / W, 1, W // 2)[:, None]
        self.angle = a = torch.arange(0, W * np.pi) / (W / 2)
        self.polar_xy = torch.stack([r * a.cos(), r * a.sin()], -1)[None, :]
        
        if hex_grid and xy2hex is not None:
            self.polar_xy = (self.polar_xy @ xy2hex + 1.0) % 2.0 - 1.0

        target = target[None, :]
        if not skip_target_resize:
            target = torchvision.transforms.functional.resize(
                target, (2 * (target_size + target_size // 2), 2 * (target_size + target_size // 2))
            )
        target = sharpen_filter(target)
        
        self.polar_target = F.grid_sample(target, self.polar_xy, align_corners=False)
        self.fft_target = torch.fft.rfft(self.polar_target).conj()
        self.polar_target_sqnorm = self.polar_target.square().sum(-1, keepdim=True)

    def calc_losses(self, batch, extra_outputs=False):
        batch = batch[:, :self.channel_n]
        batch = torchvision.transforms.functional.resize(
            batch, (2 * (self.target_size + self.target_size // 2), 2 * (self.target_size + self.target_size // 2))
        )
        batch = sharpen_filter(batch)
        
        polar_batch = F.grid_sample(batch, self.polar_xy.repeat(len(batch), 1, 1, 1), align_corners=False)
        X = torch.fft.rfft(polar_batch)
        n = polar_batch.shape[-1]
        xy = torch.fft.irfft(X * self.fft_target, n)
        
        if self.mirror:
            xy = torch.cat([xy, torch.fft.irfft(X * self.fft_target.conj(), n)], -1)
            
        xx = polar_batch.square().sum(-1, keepdim=True)
        yy = self.polar_target_sqnorm
        sqdiff = (xx + yy - 2.0 * xy)
        losses = sqdiff.mean([1, 2])
        
        return (losses, batch, polar_batch) if extra_outputs else losses

    def __call__(self, batch):
        return self.calc_losses(batch).min(-1)[0].mean()