import io
import base64
import json
import os
from base64 import b64encode
import requests
import numpy as np
import PIL.Image
from PIL import ImageFilter
import torch
from torchvision.transforms.functional import gaussian_blur
from IPython.display import Image, display

# ==========================================
# 1. Image IO & Web Utilities
# ==========================================

def imread(url, max_size=None, mode=None):
    if url.startswith(('http:', 'https:')):
        headers = {'User-Agent': 'Requests in Colab/0.0'}
        r = requests.get(url, headers=headers)
        f = io.BytesIO(r.content)
    else:
        f = url
    img = PIL.Image.open(f)
    if max_size is not None:
        img = img.resize((max_size, max_size), PIL.Image.LANCZOS)
    if mode is not None:
        img = img.convert(mode)
    
    img = np.float32(img) / 255.
    if img.shape[-1] == 3:
        img = np.concatenate([img, np.ones_like(img[:,:,0:1])], axis=2)
    return img

def imread_edge(url, max_size=None, mode=None):
    if url.startswith(('http:', 'https:')):
        headers = {'User-Agent': 'Requests in Colab/0.0'}
        r = requests.get(url, headers=headers)
        f = io.BytesIO(r.content)
    else:
        f = url
    img = PIL.Image.open(f)
    if max_size is not None:
        img = img.resize((max_size, max_size), PIL.Image.LANCZOS)
    if mode is not None:
        img = img.convert(mode)
        
    gray_image = img.convert("L")
    edge_image = gray_image.filter(ImageFilter.FIND_EDGES)
    for _ in range(2):
        edge_image = edge_image.filter(ImageFilter.MaxFilter(5))
        
    img = np.float32(img) / 255.
    edge_image = np.float32(edge_image) / 255.  
    
    if img.shape[-1] == 3:
        img = np.concatenate([img, np.ones_like(img[:,:,0:1])], axis=2)
    return img, edge_image

# ==========================================
# 2. Display & Formatting Utilities
# ==========================================

def np2pil(a):
    if a.dtype in [np.float32, np.float64]:
        a = np.uint8(np.clip(a, 0, 1) * 255)
    return PIL.Image.fromarray(a)

def imwrite(f, a, fmt=None):
    a = np.asarray(a)
    if isinstance(f, str):
        fmt = f.rsplit('.', 1)[-1].lower()
        if fmt == 'jpg':
            fmt = 'jpeg'
        f = open(f, 'wb')
    np2pil(a).save(f, fmt, quality=95)

def imencode(a, fmt='jpeg'):
    a = np.asarray(a)
    if len(a.shape) == 3 and a.shape[-1] == 4:
        fmt = 'png'
    f = io.BytesIO()
    imwrite(f, a, fmt)
    return f.getvalue()

def im2url(a, fmt='jpeg'):
    encoded = imencode(a, fmt)
    base64_byte_string = base64.b64encode(encoded).decode('ascii')
    return 'data:image/' + fmt.upper() + ';base64,' + base64_byte_string

def imshow(a, fmt='jpeg'):
    display(Image(data=imencode(a, fmt)))

def tile2d(a, w=None):
    a = np.asarray(a)
    if w is None:
        w = int(np.ceil(np.sqrt(len(a))))
    th, tw = a.shape[1:3]
    pad = (w - len(a)) % w
    a = np.pad(a, [(0, pad)] + [(0, 0)] * (a.ndim - 1), 'constant')
    h = len(a) // w
    a = a.reshape([h, w] + list(a.shape[1:]))
    a = np.rollaxis(a, 2, 1).reshape([th * h, tw * w] + list(a.shape[4:]))
    return a

def zoom(img, scale=4):
    img = np.repeat(img, scale, 0)
    img = np.repeat(img, scale, 1)
    return img

def sharpen_filter(img):
    blured = gaussian_blur(img, [5, 5], [1.0, 1.0])
    return img + (img - blured) * 2.0

# ==========================================
# 3. Spatial & Positional Encodings
# ==========================================

def make_concentric_discrete(h, w, n):
    x = np.linspace(-1.0, 1.0, w)[None, :]
    y = np.linspace(-1.0, 1.0, h)[:, None]
    center = np.zeros([2, 1, 1])
    x, y = (x - center[0]), (y - center[1])
    act = np.sin if n % 2 == 0 else np.cos
    mask = np.sign(act(np.sqrt(x * x + y * y) * n * np.pi))
    return mask.astype(np.float32) * 0.5

def make_concentric(h, w, n):
    x = np.linspace(-1.0, 1.0, w)[None, :]
    y = np.linspace(-1.0, 1.0, h)[:, None]
    center = np.zeros([2, 1, 1])
    x, y = (x - center[0]), (y - center[1])
    grad_start = 0.2
    act = np.sin if n % 2 == 0 else np.cos
    period = act(np.sqrt(x * x + y * y) * n * np.pi)
    grad = (np.abs(period) < grad_start).astype(np.float32)
    mask = np.sign(period) * (1 - grad) + period * grad / grad_start
    return mask.astype(np.float32) * 0.5

def make_stripes(h, w, n):
    x = np.linspace(-1.0, 1.0, w)[None, :]
    y = np.linspace(-1.0, 1.0, h)[:, None]
    center = np.zeros([2, 1, 1])
    x, y = (x - center[0]) * np.ones_like(y), (y - center[1]) * np.ones_like(x)
    act = np.sin if n % 2 == 0 else np.cos
    grad_start = 0.2
    
    x_period = act(x * n * np.pi)
    x_grad = (np.abs(x_period) < grad_start).astype(np.float32)
    x_mask = np.sign(x_period) * (1 - x_grad) + x_period * x_grad / grad_start
    
    y_period = act(y * n * np.pi)
    y_grad = (np.abs(y_period) < grad_start).astype(np.float32)
    y_mask = np.sign(y_period) * (1 - y_grad) + y_period * y_grad / grad_start
    return x_mask.astype(np.float32) * 0.5, y_mask.astype(np.float32) * 0.5

def make_2d_pe_list(h, w, n_freqs=2):
    """
    Generates an N-channel 2D positional encoding.
    Each frequency adds 4 channels: sin/cos for both X and Y.
    """
    x = np.linspace(-1.0, 1.0, w)
    y = np.linspace(-1.0, 1.0, h)
    xv, yv = np.meshgrid(x, y)
    
    channels = []
    # Generates frequencies as powers of 2 (e.g., 1.0, 2.0, 4.0, 8.0...)
    freqs = [2.0**i for i in range(n_freqs)]
    
    for f in freqs:
        channels.append((np.sin(xv * f * np.pi) * 0.5).astype(np.float32))
        channels.append((np.cos(xv * f * np.pi) * 0.5).astype(np.float32))
        channels.append((np.sin(yv * f * np.pi) * 0.5).astype(np.float32))
        channels.append((np.cos(yv * f * np.pi) * 0.5).astype(np.float32))
        
    return channels

def to_rgb(x):
  rgb, a = x[:,:3], x[:,3:4]
  return 1.0-a+rgb



def export_webgl_model(model, filepath):
    # Unwrap the DDP module prefix if it exists
    underlying_model = model.module if hasattr(model, 'module') else model
    d = underlying_model.state_dict()
    
    # Ensure float32 casting for WebGL compatibility
    w1 = d['w1.weight'].cpu().detach().numpy().astype('float32').squeeze()
    b1 = d['w1.bias'].cpu().detach().numpy().astype('float32').squeeze()
    w2 = d['w2.weight'].cpu().detach().numpy().astype('float32').squeeze().T
    
    out_json = {
        'w1': { 
            'shape': list(w1.shape),
            'data64': b64encode(w1.tobytes()).decode("utf-8")
        },
        'b1': { 
            'shape': list(b1.shape),
            'data64': b64encode(b1.tobytes()).decode("utf-8")
        },
        'w2': { 
            'shape': list(w2.shape),
            'data64': b64encode(w2.tobytes()).decode("utf-8")
        }
    }
    
    # Atomic write: write to temp file, then rename
    tmp_path = filepath + ".tmp"
    with open(tmp_path, 'w') as g:
        json.dump(out_json, g)
    os.replace(tmp_path, filepath)