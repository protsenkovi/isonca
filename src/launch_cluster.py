import os
import subprocess
import time
import socket
import sys
import ipaddress

# ==========================================
# DYNAMIC CLUSTER CONFIGURATION
# ==========================================

# Optional: If the auto-detector grabs your internet interface instead of your 5G network,
# you can explicitly hardcode your master's 5G IP address here (e.g., "10.127.0.90").
FORCE_MASTER_IP = None

def get_lan_ip():
    """Bypasses localhost to get the actual LAN IP address of this node."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.255.255.255', 1))
        IP = s.getsockname()[0]
    except Exception:
        IP = '127.0.0.1'
    finally:
        s.close()
    return IP

def get_interface_and_subnet(ip_addr, node):
    """Finds the network interface and subnet CIDR for a given IP via SSH to the host."""
    cmd = "ip -o -f inet addr show"
    # Execute the command on the host machine via SSH
    result = subprocess.run(["ssh", "-o", "StrictHostKeyChecking=no", node, cmd], capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"❌ CRITICAL ERROR: Could not execute network check on {node}.\nError: {result.stderr}")
        sys.exit(1)
        
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 4:
            iface = parts[1]
            cidr = parts[3]
            if cidr.startswith(ip_addr + '/'):
                return iface, cidr
                
    print(f"❌ CRITICAL ERROR: Could not find a network interface matching IP {ip_addr} on {node}.")
    sys.exit(1)

def validate_worker_network(worker, required_iface, master_subnet):
    """Checks via SSH if the worker has the required interface and an IP in the Master's subnet."""
    cmd = f"ip -o -f inet addr show {required_iface}"
    result = subprocess.run(["ssh", "-o", "StrictHostKeyChecking=no", worker, cmd], capture_output=True, text=True)
    
    if result.returncode != 0 or not result.stdout.strip():
        print(f"❌ [Network Check Failed] Node '{worker}' does NOT have interface '{required_iface}'.")
        return False
        
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 4:
            worker_cidr = parts[3]
            worker_ip = worker_cidr.split('/')[0]
            try:
                if ipaddress.IPv4Address(worker_ip) in master_subnet:
                    print(f"✅ [{worker}] Validated: Interface '{required_iface}' active with IP {worker_ip} (Subnet Match).")
                    return True
            except ipaddress.AddressValueError:
                continue
                
    print(f"❌ [Network Check Failed] Node '{worker}' interface '{required_iface}' has no IPs in subnet {master_subnet}.")
    return False

# 1. Dynamically get node info
MASTER_IP = FORCE_MASTER_IP if FORCE_MASTER_IP else get_lan_ip()
MASTER_HOSTNAME = socket.gethostname().strip()

# Pass the MASTER_HOSTNAME into the function so it knows where to SSH
MASTER_IFACE, MASTER_CIDR = get_interface_and_subnet(MASTER_IP, MASTER_HOSTNAME)
MASTER_SUBNET = ipaddress.IPv4Network(MASTER_CIDR, strict=False)

# Define the Cluster
CLUSTER_POOL = ["d13", "d14", "d15", "d16", "d17", "d18", "d19", "d20", "d21", "d22"]

# 2. Assign Workers (Strictly excluding the machine we are currently on)
WORKER_NODES = [node.strip() for node in CLUSTER_POOL if node.strip() != MASTER_HOSTNAME]
ALL_NODES = [MASTER_HOSTNAME] + WORKER_NODES
WORLD_SIZE = len(ALL_NODES)

MASTER_PORT = 29500

# Paths and Naming
LOCAL_WD = "/wd"                 
REMOTE_WD = "/tmp/isoinca_run"   
SCRIPT_TO_RUN = "src/train_isoinca.py"
WORKER_IMAGE_NAME = "isoinca_worker_node"
WORKER_CONTAINER_NAME = "isoinca_ddp_worker"

# ==========================================
# ORCHESTRATION FUNCTIONS
# ==========================================

def run_cmd(cmd, node=None, stream=False):
    if node:
        full_cmd = ["ssh", "-o", "StrictHostKeyChecking=no", node, cmd]
    else:
        full_cmd = cmd.split()
        
    if stream:
        result = subprocess.run(full_cmd)
        return result.returncode == 0
    else:
        result = subprocess.run(full_cmd, capture_output=True, text=True)
        if result.returncode != 0 and node:
            print(f"❌ Error on {node}:\n{result.stderr}")
        return result.returncode == 0

def sync_code_to_worker(worker):
    print(f"🔄 Syncing code to {worker}...")
    run_cmd(f"mkdir -p {REMOTE_WD}", node=worker)
    rsync_cmd = (
        f"rsync -avz --exclude 'outputs' --exclude '.git' --exclude '__pycache__' "
        f"--exclude '.env' --exclude '.venv' -e 'ssh -o StrictHostKeyChecking=no' "
        f"{LOCAL_WD}/ {worker}:{REMOTE_WD}/"
    )
    subprocess.run(rsync_cmd, shell=True)

def ensure_docker_image(worker):
    print(f"🐳 Building image on {worker}...")
    build_cmd = (
        f"cd {REMOTE_WD} && docker build . -t {WORKER_IMAGE_NAME} "
        f"--build-arg USER=$(whoami) --build-arg GROUP=$(whoami) "
        f"--build-arg UID=$(id -u) --build-arg GID=$(id -g)"
    )
    run_cmd(build_cmd, node=worker, stream=True)

def launch_worker(worker, rank):
    print(f"🚀 Launching Worker Rank {rank} on {worker}...")
    run_cmd(f"docker rm -f {WORKER_CONTAINER_NAME} > /dev/null 2>&1", node=worker)
    
    # We dynamically inject MASTER_IFACE here so NCCL knows exactly which controller to use
    docker_cmd = (
        f"docker run -d --name {WORKER_CONTAINER_NAME} "
        f"--gpus all --network host -v {REMOTE_WD}:/wd "
        f"--add-host {worker}:127.0.0.1 "
        f"--add-host {MASTER_HOSTNAME}:{MASTER_IP} "
        f"--env NCCL_IB_DISABLE=1 "
        f"--env NCCL_SOCKET_IFNAME={MASTER_IFACE} "
        f"--env NCCL_IPV6=0 "
        f"--env GLOO_SOCKET_IFNAME={MASTER_IFACE} " # Add this
        f"--env TP_SOCKET_IFNAME={MASTER_IFACE} "   # Add this
        f"--env NCCL_DEBUG=INFO "
        f"--env TORCH_CPP_LOG_LEVEL=INFO "
        f"{WORKER_IMAGE_NAME} "
        f"torchrun --nproc_per_node=1 --nnodes={WORLD_SIZE} "
        f"--node_rank={rank} --master_addr={MASTER_IP} --master_port={MASTER_PORT} "
        f"{SCRIPT_TO_RUN}"
    )
    run_cmd(docker_cmd, node=worker)

def launch_master():
    print(f"\n👑 Launching Master Rank 0 on {MASTER_HOSTNAME}...")
    master_cmd = (
        f"NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME={MASTER_IFACE} NCCL_IPV6=0 "
        f"torchrun --nproc_per_node=1 --nnodes={WORLD_SIZE} "
        f"--node_rank=0 --master_addr={MASTER_IP} --master_port={MASTER_PORT} "
        f"{SCRIPT_TO_RUN}"
    )
    process = subprocess.Popen(master_cmd, shell=True)
    process.communicate()

def cleanup_workers():
    print("\n🛑 Catching Ctrl+C! Cleaning up remote containers...")
    for worker in WORKER_NODES:
        run_cmd(f"docker rm -f {WORKER_CONTAINER_NAME} > /dev/null 2>&1", node=worker)
    print("🛑 Killing local Master process...")
    # Aggressively kill the local torchrun/python processes spawned by the master
    os.system("pkill -f 'torchrun'")
    os.system("pkill -f 'src/train_isoinca.py'")
    sys.exit(0)

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    print(f"=== Pre-Flight Network Diagnostics ===")
    print(f"Master Node : {MASTER_HOSTNAME}")
    print(f"Master IP   : {MASTER_IP}")
    print(f"Interface   : {MASTER_IFACE}")
    print(f"Subnet CIDR : {MASTER_SUBNET}\n")
    
    print("=== Validating Worker Networks ===")
    validation_failed = False
    for worker in WORKER_NODES:
        if not validate_worker_network(worker, MASTER_IFACE, MASTER_SUBNET):
            validation_failed = True
            
    if validation_failed:
        print("\n❌ CRITICAL: Cluster network topology is inconsistent. Aborting launch.")
        sys.exit(1)
        
    print("\n✅ All nodes validated. Proceeding to deployment...")
    
    try:
        for rank, worker in enumerate(WORKER_NODES, start=1):
            sync_code_to_worker(worker)
            ensure_docker_image(worker)
            launch_worker(worker, rank)
            
        print("\n⏳ Synchronizing... Starting Master in 5s.")
        time.sleep(5)
        launch_master()
        
    except KeyboardInterrupt:
        cleanup_workers()