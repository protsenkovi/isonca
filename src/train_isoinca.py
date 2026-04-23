"""
================================================================================
Neural Cellular Automata (NCA) Training Script: Isotropic Hexagonal Growth
================================================================================

PURPOSE:
This script trains a Neural Cellular Automata (NCA) to "grow" a target image 
from a single starting pixel (the seed). It simulates biological growth where 
every pixel is an independent cell containing the exact same neural network (DNA).
Cells can only communicate with their immediate neighbors to figure out where 
they are and what color they should become.

KEY FEATURES:
- Isotropic Hexagonal Grid: Uses a 'lap6' perception kernel. Because hexagons 
  are isotropic (uniform in all directions), the cells don't need a hardcoded 
  physical orientation to figure out shapes.
- Auxiliary Positional Encoding: To help cells figure out their global location 
  in the image, the loss function forces them to internally generate a 2D 
  positional encoding map (similar to Transformers) alongside the RGB image.
- The Gym (Pool Training): Instead of starting from scratch every time, the 
  model saves partially grown organisms in a persistent "Pool". It continuously 
  damages them and forces them to regenerate, ensuring the final pattern is 
  highly resilient and stable over infinite time steps.
- Temporal Stability: During training, the number of growth steps per iteration 
  is randomized (e.g., 32 to 96 steps). If the steps were fixed, the model would 
  learn to reach the target exactly at that step and then collapse. Randomizing 
  the steps forces the cells to reach the target shape and actively maintain it 
  indefinitely.

DEPENDENCIES:
Requires `utils.py` (data/image handling) and `models.py` (neural architecture).
================================================================================
"""

import os
import numpy as np
import matplotlib.pylab as pl
import yaml
import torch
import torch.nn.functional as F
import torchvision
from tqdm import tqdm
import datetime
import time
import json
import random
from pathlib import Path

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

# Local imports
from utils import (
    imread_edge, make_2d_pe_list, sharpen_filter, 
    to_rgb, tile2d, zoom, imwrite, export_webgl_model
)
from models import CA, InvariantLoss, make_circle_masks

# ==============================================================================
# MASTER CONFIGURATION & PARAMETER BLOCK
# ==============================================================================

# --- 1. Target & Environment ---
TARGET_P = "avatar.png"          # Name of the target image file (without .jpg).
IMAGE_SIZE = 64                 # Resolution of the core target. The actual grid will be padded.
PADDING_SIZE = IMAGE_SIZE // 4  # why it is not enough?
MODEL_TYPE = "lap6"             # Grid topology ('lap6' = Isotropic Hexagonal, 'laplacian' = Square).
MIRROR_SYMMETRY = True          # If True, the loss function enforces bilateral symmetry.
DEFAULT_UPDATE_RATE = 0.5       # Asynchronous update probability (50% chance a cell updates per step).

# --- 2. Channel Architecture (Cell Memory) ---
PE_FREQUENCIES = 2              # Number of Positional Encoding frequencies (2 freqs = 8 channels).
PE_CHANNELS = PE_FREQUENCIES * 4 
HIDDEN_CHANNELS = 12            # Private memory channels for the cells to communicate and think.
TOTAL_CHANNELS = 4 + PE_CHANNELS + HIDDEN_CHANNELS # 4 (RGBA) + 8 (PE) + 12 (Hidden) = 24 total.
ANGLE_CHN = 0                   # Reserved for "Steerable" models. 0 because lap6 is isotropic.
SCALAR_CHN = TOTAL_CHANNELS - ANGLE_CHN

# --- 3. Neural Network & Training Gym ---
HIDDEN_N = 256                  # Number of neurons in the cell's internal MLP (brain capacity).
TRAIN_STEPS = 128000            # Total number of training loop iterations.         
# Temporal Stability Range
MIN_TRAIN_STEPS = 32            # Minimum number of growth steps per training iteration
MAX_TRAIN_STEPS = 64            # Maximum number of growth steps per training iteration

DATA_PATH = "./data/"

# --- 4. Learning Rate Schedule ---
WARMUP_STEPS = 1000
BASE_LR = 1e-4  # Reduced from 1e-4 tp 1e-5 for SIREN stability
MIN_LR = 1e-6
SEED_RATE_INCREASE_THRESHOLD = 3000

EVOLUTION_RATIO = 128  # Target Pool-to-Batch ratio
# EVOLUTION_RATIO = 64  # Target Pool-to-Batch ratio increase exploitation

# ==============================================================================
# DISTRIBUTED DATA PARALLEL (DDP) INITIALIZATION
# ==============================================================================
# os.environ['FFMPEG_BINARY'] = 'ffmpeg'

# Initialize the distributed environment (NCCL is optimized for NVIDIA GPUs)
dist.init_process_group(backend="nccl")

# Get the specific rank (ID) of this node
global_rank = int(os.environ["RANK"])
local_rank = int(os.environ["LOCAL_RANK"])

# Force this specific process to only use its assigned GPU
torch.cuda.set_device(local_rank)
device = torch.device(f"cuda:{local_rank}")

# Set PyTorch to automatically allocate new tensors on the current GPU
torch.set_default_device(device)

# Helper flag so we only print logs/save files from the Master Node
is_master = (global_rank == 0)


# --- THE FIX: Unique Seeding per Worker ---

# Create a unique seed for each process by adding its rank to a base seed
base_seed = 42 
unique_seed = base_seed + global_rank

# Seed all random number generators
random.seed(unique_seed)
np.random.seed(unique_seed)
torch.manual_seed(unique_seed)
torch.cuda.manual_seed_all(unique_seed)


# ==============================================================================
# SCRIPT INITIALIZATION
# ==============================================================================
TARGET_NAME = Path(TARGET_P).stem

# Only Master node handles directories
if is_master:
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    OUT_DIR = f"outputs/{timestamp}_{TARGET_NAME}"
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"--- All logs and checkpoints will be saved to: {OUT_DIR}/ ---")
else:
    OUT_DIR = None

# Coordinate Grid setup
hex_grid = (MODEL_TYPE == 'lap6')
xy_grid, xy2hex = None, None

# Load Data

HIGH_RES_SIZE = int(2 * (IMAGE_SIZE + IMAGE_SIZE // 2))

# Load low-res for any standard visual comparisons (if needed)
target_img, target_edge = imread_edge(f"{DATA_PATH}{TARGET_P}", IMAGE_SIZE)
# Load high-res strictly for the InvariantLoss
target_img_high, target_edge_high = imread_edge(f"{DATA_PATH}{TARGET_P}", HIGH_RES_SIZE)

# Pad the high-res target
high_pad = HIGH_RES_SIZE // 4
target_high = F.pad(torch.tensor(target_img_high).permute(2, 0, 1), [high_pad, high_pad, high_pad, high_pad, 0, 0])

# target_img, target_edge = imread_edge(f"{DATA_PATH}{TARGET_P}", IMAGE_SIZE)

target = F.pad(torch.tensor(target_img).permute(2, 0, 1), [PADDING_SIZE, PADDING_SIZE, PADDING_SIZE, PADDING_SIZE, 0, 0])
target_edge = F.pad(torch.tensor(target_edge), [PADDING_SIZE, PADDING_SIZE, PADDING_SIZE, PADDING_SIZE])

W = target.shape[1]
Hp, Wp = target.shape[1], target.shape[2]

# Setup Positional Encodings
aux_target_l = []
#[*[torch.tensor(c) for c in make_2d_pe_list(Hp, Wp, n_freqs=PE_FREQUENCIES)]]

if len(aux_target_l) > 0:
    aux_target = torch.stack(aux_target_l) * target[3:4]
    target = torch.cat([target, aux_target])
    model_suffix = f"{MODEL_TYPE}_{TARGET_NAME}_PE{len(aux_target_l)}"
else:
    aux_target = None
    model_suffix = f"{MODEL_TYPE}_{TARGET_NAME}_noaux"

if is_master:
    print(f"Model Profile: {model_suffix} | Target Shape: {target.shape}")

if hex_grid:
    s = np.sqrt(3) / 2.0
    hex2xy = np.float32([[1.0, 0.0], [0.5, s]])
    xy2hex = torch.tensor(np.linalg.inv(hex2xy), device=device)

    x_coord = torch.linspace(-1, 1, W)
    y_coord, x_coord = torch.meshgrid(x_coord, x_coord, indexing='ij')
    xy_grid = torch.stack([x_coord, y_coord], -1)
    xy_grid = (xy_grid @ xy2hex + 1.0) % 2.0 - 1.0

# Initialize Loss Functions
target_loss_f = InvariantLoss(target_high[:4], target_size=IMAGE_SIZE, mirror=MIRROR_SYMMETRY, hex_grid=hex_grid, xy2hex=xy2hex, skip_target_resize=True)
aux_target_loss_f = InvariantLoss(aux_target, target_size=IMAGE_SIZE, mirror=MIRROR_SYMMETRY, hex_grid=hex_grid, xy2hex=xy2hex) if aux_target is not None else None

# ==============================================================================
# VRAM AUTO-TUNER (Empirical Dry-Run & Allocation)
# ==============================================================================
if is_master:
    print("\n--- Running Intelligent VRAM Auto-Tuner ---")
    
torch.cuda.empty_cache()
base_mem = torch.cuda.memory_allocated(device)
total_vram = torch.cuda.get_device_properties(device).total_memory

# 1. Perform a Realistic Dry Run
dummy_ca = CA(chn=TOTAL_CHANNELS, hidden_n=HIDDEN_N, scalar_chn=SCALAR_CHN).to(device)
dummy_x = dummy_ca.seed(1, W).to(device)

torch.cuda.reset_peak_memory_stats(device)

dummy_diff_loss = 0.0
dummy_overflow_loss = 0.0
dummy_target_loss = 0.0

# Account for the heaviest possible random step_n
for k in range(MAX_TRAIN_STEPS):
    px = dummy_x
    dummy_x = dummy_ca(dummy_x)
    
    # Replicate intermediate graph accumulation
    dummy_diff_loss = dummy_diff_loss + (dummy_x - px).abs().mean()
    dummy_overflow_loss = dummy_overflow_loss + (dummy_x - dummy_x.clamp(-2.0, 2.0))[:, :SCALAR_CHN].square().sum()
    
    if k == 0:
        dummy_target_loss = dummy_target_loss + target_loss_f(dummy_x[:, :4])

dummy_target_loss = dummy_target_loss + target_loss_f(dummy_x[:, :4])
dummy_diff_loss = dummy_diff_loss * 10.0

if aux_target is not None:
    aux_chn = aux_target.shape[0]
    dummy_aux_loss = aux_target_loss_f(dummy_x[:, 4:4 + aux_chn]) * 1e-1
    dummy_loss = dummy_target_loss + dummy_overflow_loss + dummy_diff_loss + dummy_aux_loss
else:
    dummy_loss = dummy_target_loss + dummy_overflow_loss + dummy_diff_loss

dummy_loss.backward()

# 2. Calculate Exact Costs
peak_mem = torch.cuda.max_memory_allocated(device)
graph_mem_per_sample = peak_mem - base_mem                      
state_mem_per_sample = dummy_x.element_size() * dummy_x.nelement() 

del dummy_ca, dummy_x, dummy_loss
torch.cuda.empty_cache()

# 3. Intelligent Allocation (Ratio-Based Derivation)
free_vram = (total_vram - torch.cuda.memory_allocated(device)) * 0.75

# Calculate the VRAM cost of a single "Evolutionary Unit" (1 Batch Graph + 128 Pool States)
unit_cost = graph_mem_per_sample + (EVOLUTION_RATIO * state_mem_per_sample)

# Maximize the number of units we can fit in free VRAM
BATCH_SIZE = int(free_vram // unit_cost)

# Derive the pool size directly from the batch size to maintain the exact ratio
POOL_SIZE = BATCH_SIZE * EVOLUTION_RATIO

# 4. Sane Boundaries (Prevent extreme batch dynamics on massive GPUs like A100s)
BATCH_SIZE = max(4, min(BATCH_SIZE, 64))
POOL_SIZE = BATCH_SIZE * EVOLUTION_RATIO

if is_master:
    print(f"Total GPU VRAM: {total_vram / 1024**3:.2f} GB")
    print(f"Graph Mem per Sample (Max Steps): {graph_mem_per_sample / 1024**2:.2f} MB")
    print(f"State Mem per Sample (Pool Item): {state_mem_per_sample / 1024**2:.2f} MB")
    print(f"--> Auto-Configured POOL_SIZE: {POOL_SIZE}")
    print(f"--> Auto-Configured BATCH_SIZE: {BATCH_SIZE}\n")

# ==============================================================================
# EXPORT CONFIGURATION TO YAML
# ==============================================================================
if is_master:
    config_dict = {
        "environment": {
            "target_image": TARGET_NAME,
            "base_image_size": IMAGE_SIZE,
            "model_type": MODEL_TYPE,
            "mirror_symmetry": MIRROR_SYMMETRY,
            "update_rate": DEFAULT_UPDATE_RATE
        },
        "architecture": {
            "pe_frequencies": PE_FREQUENCIES,
            "pe_channels": PE_CHANNELS,
            "hidden_channels": HIDDEN_CHANNELS,
            "total_channels": TOTAL_CHANNELS,
            "scalar_channels": SCALAR_CHN,
            "angle_channels": ANGLE_CHN,
            "hidden_neurons": HIDDEN_N
        },
        "training_gym": {
            "train_steps": TRAIN_STEPS,
            "min_growth_steps": MIN_TRAIN_STEPS,
            "max_growth_steps": MAX_TRAIN_STEPS,
            "pool_size": POOL_SIZE,       
            "batch_size": BATCH_SIZE      
        },
        "runtime_shapes": {
            "padded_grid_height": Hp,
            "padded_grid_width": Wp,
            "target_tensor_shape": list(target.shape),
            "aux_tensor_shape": list(aux_target.shape) if aux_target is not None else "None"
        },
        "hardware_allocation": {
            "total_vram_gb": round(total_vram / 1024**3, 2),
            "usable_free_vram_gb": round(free_vram / 1024**3, 2),
            "graph_mem_per_sample_mb": round(graph_mem_per_sample / 1024**2, 2),
            "state_mem_per_sample_mb": round(state_mem_per_sample / 1024**2, 2)
        }
    }

    config_path = f"{OUT_DIR}/{MODEL_TYPE}_{TARGET_NAME}_PE{PE_FREQUENCIES*4}_config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    print(f"--- Configuration saved to: {config_path} ---\n")

    target_padded_visual = target[:4].permute(1, 2, 0).cpu().numpy()
    imwrite(f"{OUT_DIR}/target_small_padded.png", target_padded_visual)


# ==============================================================================
# MODEL & OPTIMIZER INITIALIZATION
# ==============================================================================

# Initialize Model
ca = CA(chn=TOTAL_CHANNELS, hidden_n=HIDDEN_N, scalar_chn=SCALAR_CHN).to(device)

if is_master:
    print(f'CA param count: {sum(p.numel() for p in ca.parameters())}')

# Wrap Model in DDP
ca = DDP(ca, device_ids=[local_rank], output_device=local_rank)

# Initialize Pool (Using ca.module to bypass DDP wrapper for seeding)
with torch.no_grad():
    pool = ca.module.seed(POOL_SIZE, W).to(device)

# Optimizer Setup (Grab parameters from ca.module)
muon_params = [p for p in ca.module.parameters() if p.ndim == 2]
adam_params = [p for p in ca.module.parameters() if p.ndim < 2]

opt_muon = torch.optim.Muon(muon_params, lr=BASE_LR, momentum=0.95)
opt_adam = torch.optim.AdamW(adam_params, lr=BASE_LR)

# Combine Schedulers for Warmup + Decay
def get_sched(optimizer):
    warmup = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=WARMUP_STEPS)
    decay = CosineAnnealingLR(optimizer, T_max=TRAIN_STEPS - WARMUP_STEPS, eta_min=MIN_LR)
    return SequentialLR(optimizer, schedulers=[warmup, decay], milestones=[WARMUP_STEPS])

sched_muon = get_sched(opt_muon)
sched_adam = get_sched(opt_adam)

# ==============================================================================
# HEADLESS TRAINING LOOP
# ==============================================================================

loss_log = []

start_time = time.time()
# Only Master node renders the progress bar
pbar = tqdm(range(TRAIN_STEPS), desc=f"Training {model_suffix}") if is_master else range(TRAIN_STEPS)

for i in pbar:
    with torch.no_grad():
        batch_idx = np.random.choice(len(pool), BATCH_SIZE, replace=False)
        x = pool[batch_idx]

        seed_rate = 1 if len(loss_log) < SEED_RATE_INCREASE_THRESHOLD else 6
        if i % seed_rate == 0:
            x[:1] = ca.module.seed(1, W)
            
        damage_rate = 6 
        if i % damage_rate == 0:
            # Route specific masking tensor to the precise device to prevent collisions
            mask = torch.from_numpy(make_circle_masks(1, W, W)[:, None]).to(device)
            if hex_grid:
                mask = F.grid_sample(mask, xy_grid[None, :].repeat([len(mask), 1, 1, 1]), mode='bicubic', align_corners=False)
            x[-1:] *= (1.0 - mask)
      
        if len(loss_log) % 10 == 0:
            all_cells_dead_mask = (torch.sum(x[1:, 3:4], (1, 2, 3)) < 1e-6).float()[:, None, None, None]
            if all_cells_dead_mask.sum() > 1e-6:
                x[1:] = all_cells_dead_mask * ca.module.seed(BATCH_SIZE - 1, W) + (1. - all_cells_dead_mask) * x[1:]

    step_n = np.random.randint(MIN_TRAIN_STEPS, MAX_TRAIN_STEPS)
    
    overflow_loss = 0.0
    diff_loss = 0.0
    target_loss = 0.0

    for k in range(step_n):
        px = x
        x = ca(x) # Automatically triggers DDP forward logic
        diff_loss += (x - px).abs().mean()
        overflow_loss += (x - x.clamp(-2.0, 2.0))[:, :SCALAR_CHN].square().sum()

        if k == 0:
            target_loss += target_loss_f(x[:, :4])

    target_loss += target_loss_f(x[:, :4])
    diff_loss = diff_loss * 10.0
    
    if aux_target is not None:
        aux_chn = aux_target.shape[0]
        aux_target_loss = aux_target_loss_f(x[:, 4:4 + aux_chn]) * 1e-1
        loss = target_loss + overflow_loss + diff_loss + aux_target_loss
    else:
        aux_target_loss = 0.0 
        loss = target_loss + overflow_loss + diff_loss

    # DDP automatically averages the gradients across nodes during backward()
    with torch.no_grad():
        loss.backward()
        
        for p in adam_params:
            if p.grad is not None:
                p.grad /= (p.grad.norm() + 1e-8) 
                
        opt_muon.step()
        opt_adam.step()
        
        # Step the schedulers
        sched_muon.step()
        sched_adam.step()
        
        opt_muon.zero_grad()
        opt_adam.zero_grad()

        pool[batch_idx] = x                
        loss_log.append(loss.item())
        
        # ---------------------------------------------------------
        # Master Logging & Disk Visualization (Runs every 32 steps)
        # ---------------------------------------------------------
        if is_master and i % 32 == 0:
            pl.figure(figsize=(10, 4))
            pl.plot(loss_log, '.', alpha=0.1)
            pl.yscale('log')
            pl.ylim(np.min(loss_log), loss_log[0])
            pl.title(f"Loss curve: {model_suffix}")
            pl.savefig(f"{OUT_DIR}/loss_plot.png", bbox_inches='tight')
            pl.close() 

            imgs = to_rgb(x)
            if hex_grid:
                imgs = F.grid_sample(imgs, xy_grid[None, :].repeat([len(imgs), 1, 1, 1]), mode='bicubic', align_corners=False)
            imgs = imgs.permute([0, 2, 3, 1]).cpu()
            
            main_grid = zoom(tile2d(imgs), 1)
            imwrite(f"{OUT_DIR}/batch_preview_rgb.jpg", main_grid)

            if aux_target is not None:
                alphas = x[:, 3].cpu()
                for extra_i in range(aux_target.shape[0]):
                    aux_imgs = 1. - alphas + alphas * (x[:, 4 + extra_i].cpu() + 0.5)
                    if hex_grid:
                        aux_imgs = F.grid_sample(
                            aux_imgs[:, None], xy_grid[None, :].repeat([len(aux_imgs), 1, 1, 1]).cpu(), 
                            mode='bicubic', align_corners=False)[:, 0]
                    
                    aux_grid = zoom(tile2d(aux_imgs), 1)
                    imwrite(f"{OUT_DIR}/batch_preview_aux_{extra_i}.jpg", aux_grid)

            export_webgl_model(ca, os.path.join(OUT_DIR, "model.json"))

            elapsed_s = time.time() - start_time
            # Avoid division by zero on first step
            steps_completed = i + 1
            avg_time_per_step = elapsed_s / steps_completed
            remaining_s = avg_time_per_step * (TRAIN_STEPS - steps_completed)
            
            current_lr = opt_adam.param_groups[0]['lr'] # Sample LR from Adam optimizer
    
            stats = {
                "elapsed": str(datetime.timedelta(seconds=int(elapsed_s))),
                "remaining": str(datetime.timedelta(seconds=int(remaining_s))),
                "progress": round((steps_completed / TRAIN_STEPS) * 100, 2),
                "lr": f"{current_lr:.2e}", # Add learning rate here
                "timestamp": time.time()
            }
            with open(f"{OUT_DIR}/stats.json", "w") as f:
                json.dump(stats, f)

        # ---------------------------------------------------------
        # Master Progress Bar Updates (Runs every 10 steps)
        # ---------------------------------------------------------
        if is_master and i % 10 == 0:
            aux_val = aux_target_loss if isinstance(aux_target_loss, float) else aux_target_loss.item()
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'aux': f"{aux_val:.4f}",
                'diff': f"{diff_loss.item():.4f}"
            })
            
        # ---------------------------------------------------------
        # Master Checkpointing (Runs every 500 steps)
        # ---------------------------------------------------------
        if is_master and len(loss_log) % 500 == 0:
            current_step = len(loss_log)
            model_name = f"{OUT_DIR}/{model_suffix}_{current_step:07d}.pt"
            # MUST use ca.module.state_dict() when saving a DDP wrapped model
            torch.save(ca.module.state_dict(), model_name)
            
            old_step = current_step - (500 * 5) 
            if old_step > 0:
                old_model_name = f"{OUT_DIR}/{model_suffix}_{old_step:07d}.pt"
                if os.path.exists(old_model_name):
                    os.remove(old_model_name)