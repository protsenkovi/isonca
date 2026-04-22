```markdown
# IsoNCA Training

Project for distributed training Isotropic Neural Cellular Automata (NCA). Features a PyTorch cluster orchestrator and a FastHTML/SwissGL real-time monitoring dashboard with interactive WebGL inference.

---

## Hardware Recommendations

* **Node Uniformity:** Use **identical GPU hardware** across all nodes.
    * **Synchronization:** Distributed training speed is limited by the slowest node. Mixing GPU generations causes faster cards to idle while waiting for older ones.
    * **Memory Alignment:** The global batch size is restricted by the node with the lowest VRAM. Uniformity ensures maximum resource utilization across the cluster.
* **Requirements:** NVIDIA GPUs with NVIDIA Container Toolkit, Docker, and SSH key access from the head node to all workers.

---

## Quick Start

### 1. Data Setup
Place the target training image in the `data/` directory.
* **Path:** `data/logo.png`
* **Format:** RGBA (the alpha channel defines the "alive" cell mask).

### 2. SSH Configuration
The orchestrator leverages your local `~/.ssh/config`. Ensure the host machine can access all worker nodes via SSH keys without password prompts. The script mounts your `.ssh` directory into the orchestration environment to handle authentication.

### 3. Build & Launch
Build the training container locally and trigger the orchestration script. Modify CLUSTER_POOL in as script to target specific nodes.

```bash
# Build the training image
docker build -t isonca-trainer .

# Launch training on specific SSH aliases defined in your config
python src/launch_cluster.py 
```

### 4. Real-time Monitoring
Run the dashboard on your local machine or head node to track loss and interact with the currently training model.

```bash
python src/monitoring.py
```
Access the UI at `http://localhost:5001`.

### 5. Interactive Model Gallery & Sandbox
Run the standalone model viewer to explore previously trained models from the output directory.

```bash
# Scans the default outputs/ directory
python src/ncatoy.py 

# Or specify a custom target directory
python src/ncatoy.py path/to/custom/outputs
```
Access the UI at `http://localhost:5002`.

---

## Technical Architecture

### Orchestration (`launch_cluster.py`)
* **Deployment:** Synchronizes `src/` and `data/` to worker nodes via RSYNC.
* **Execution:** Remote-starts Docker containers with specified GPU passthrough.
* **Data Sync:** Automatically retrieves `model.json` and training plots from workers to the local `outputs/` directory for the monitor.

### Dashboard & Inference (`monitoring.py`)
* **Backend:** FastHTML server provides artifact visualization (Loss/Batch previews) via HTMX polling.
* **Live Playground:** Executes the PyTorch model logic natively in the browser using **SwissGL**.
* **Precision:** Uses `rgba32f` WebGL textures to maintain 32-bit floating point parity with PyTorch, preventing numerical divergence during inference.
* **Interactivity:** Real-time seeding and erasing of the NCA organism directly on the skewed hexagonal grid.

### Model Explorer (`ncatoy.py`)
* **Dynamic Routing:** Automatically parses directory trees to serve `model.json` payloads via parameterized FastHTML routes.
* **Concurrent Rendering:** Manages multiple WebGL contexts within a single `requestAnimationFrame` loop to prevent browser CPU/GPU starvation.
* **Scalable Contexts:** Provides a 256x256 multi-card gallery view and routes to an isolated 1024x1024 high-resolution sandbox for detailed interactions.
* **Modular State Isolation:** Encapsulates shader states and network weights into class instances to prevent uniform collisions between distinct models.

---

## Technical Specifications

* **Perception:** Isotropic hexagonal Laplacian (`lap6`) kernel.
* **Model:** 2-layer MLP (1x1 convolutions).
* **Stochasticity:** 50% cell update probability per step.
* **Phase Channels:** Supports auxiliary internal channels updated via `mod 2π`.
```