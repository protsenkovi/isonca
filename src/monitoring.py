import os
import glob
import time
import base64
import json
import urllib.request
from fasthtml.common import *
from starlette.responses import FileResponse

# ==========================================
# DYNAMIC PATH RESOLUTION
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# 1. SELF-HEALING SWISSGL LOADER
# ==========================================
SWISSGL_CODE = ""

search_paths = glob.glob(os.path.join(SCRIPT_DIR, "*wissgl*")) + \
               glob.glob(os.path.join(PROJECT_ROOT, "*wissgl*"))

for path in search_paths:
    if path.endswith(".py") or os.path.isdir(path): continue
    try:
        with open(path, "r", encoding="utf-8") as f:
            SWISSGL_CODE = f.read()
            print(f"[INFO] Loaded SwissGL from disk: {path}")
            break
    except Exception:
        pass

if not SWISSGL_CODE:
    try:
        url = "https://google-research.github.io/self-organising-systems/isonca/swissgl.js"
        req = urllib.request.urlopen(url, timeout=5)
        SWISSGL_CODE = req.read().decode('utf-8')
    except Exception as e:
        SWISSGL_CODE = f"console.error('Critical Error: SwissGL could not be loaded from disk or internet. {e}');"


app, rt = fast_app()

def get_latest_out_dir():
    dirs = [d for d in glob.glob(os.path.join(OUTPUT_DIR, '*')) if os.path.isdir(d)]
    return max(dirs, key=os.path.getctime) if dirs else None

def get_base64_src(filepath):
    for _ in range(3):
        try:
            if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
                with open(filepath, "rb") as f:
                    b64_data = base64.b64encode(f.read()).decode("utf-8")
                mime = "image/png" if filepath.endswith(".png") else "image/jpeg"
                return f"data:{mime};base64,{b64_data}"
        except Exception:
            pass
        time.sleep(0.1)
    return None

@rt('/model.json')
def serve_model():
    latest_dir = get_latest_out_dir()
    if not latest_dir: 
        return Response(status_code=404)
    path = os.path.join(latest_dir, "model.json")
    if os.path.exists(path):
        return FileResponse(path, media_type="application/json")
    return Response(status_code=404)

@rt('/api/version')
def get_version():
    latest_dir = get_latest_out_dir()
    if not latest_dir:
        return {"version": "none", "mtime": 0}
    
    model_path = os.path.join(latest_dir, "model.json")
    if os.path.exists(model_path):
        # Return exact modification time as a float
        return {"version": os.path.basename(latest_dir), "mtime": os.path.getmtime(model_path)}
        
    return {"version": os.path.basename(latest_dir), "mtime": 0}

@rt('/')
def get():
    FULL_PAYLOAD = SWISSGL_CODE + "\n\n" + Path("src/nca.js").read_text(encoding="utf-8")
    
    return (
        Title("NCA Training Monitor"),
        Main(
            Div(
                Div(id="dashboard", hx_get="/update", hx_trigger="every 5s", hx_swap="innerHTML"),
                Div(
                    H3("Live Interactive Playground", style="margin-bottom: 1rem;"),
                    Div(
                        Span("Current Model: ", style="font-weight: bold;"),
                        Div("None", id="current-model-lbl", style="font-size: 0.9em; margin-bottom: 0.5rem; color: #555;"),
                        style="margin-bottom: 1rem; font-family: monospace;"
                    ),
                    # Flex container for the top controls
                    Div(
                        Button(
                            "Auto-Update: ON (Fetching Latest)", 
                            id="auto-update-btn", 
                            onclick="toggleAutoUpdate()", 
                            style="flex: 1; background: #4CAF50; color: white; border: none; padding: 0.75rem; border-radius: 4px; cursor: pointer; font-weight: bold; transition: background 0.2s;"
                        ),
                        Button("⬇️ Download JSON", onclick="downloadModel()", title="Stop updates and download current model", style="background: #2196F3; color: white; border: none; padding: 0.75rem; border-radius: 4px; cursor: pointer; font-weight: bold;"),
                        style="display: flex; gap: 0.5rem; margin-bottom: 1rem;"
                    ),
                    Canvas(id="c", style="width: 100%; aspect-ratio: 1/1; background: #fff; cursor: crosshair; border-radius: 8px; border: 1px solid #333;"),
                    Button("Reset Grid", onclick="resetGrid()", style="margin-top: 1rem; width: 100%; padding: 0.5rem; border-radius: 4px; cursor: pointer;"),
                    Script(NotStr(FULL_PAYLOAD)),
                    style="position: sticky; top: 2rem;"
                ),
                style="display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 1fr); gap: 2rem; align-items: start; width: 100%; padding-top: 1rem;"
            ),
            cls="container-fluid", 
            style="padding: 1rem 2vw; max-width: 100%;"
        )
    )

@rt('/update')
def get_update():
    latest_dir = get_latest_out_dir()
    if not latest_dir:
        return P("Waiting for training...")
    
    dir_name = os.path.basename(latest_dir)
    try: 
        files = os.listdir(latest_dir)
    except FileNotFoundError: 
        return P("Directory vanished...")

    loss_path = os.path.join(latest_dir, "loss_plot.png")
    rgb_path = os.path.join(latest_dir, "batch_preview_rgb.jpg")
    loss_src = get_base64_src(loss_path) if "loss_plot.png" in files else None
    rgb_src = get_base64_src(rgb_path) if "batch_preview_rgb.jpg" in files else None
    aux_files = sorted([f for f in files if f.startswith("batch_preview_aux_")])

    loss_section = Card(Img(src=loss_src, style="width:100%; max-height:300px; object-fit:contain; background:#fff;"), header=H3("Loss"), id="card-loss") if loss_src else Div()
    rgb_section = Card(Img(src=rgb_src, style="width:100%; max-height:300px; object-fit:contain; background:#000;"), header=H3("RGB Batch"), id="card-rgb") if rgb_src else Div()
    
    aux_cards = [Card(Img(src=get_base64_src(os.path.join(latest_dir, f)), style="width:100%; aspect-ratio:1/1; object-fit:cover; background:#000;"), header=H6(f.replace('batch_preview_', ''), style="font-size:0.7rem; margin:0;"), id=f"card-{f[:10]}") for f in aux_files]

    # Read time statistics
    stats = {}
    stats_path = os.path.join(latest_dir, "stats.json")
    if os.path.exists(stats_path):
        try:
            with open(stats_path, "r") as f:
                stats = json.load(f)
        except: pass

    # Create time info component
    time_info = Div(
        Grid(
            Div(
                P("Elapsed", style="color: #888; font-weight: bold; font-size: 0.7rem; margin: 0; text-transform: uppercase;"), 
                P(stats.get("elapsed", "--:--:--"), style="color: #fff; font-size: 1.2rem; margin: 0; font-weight: 500;")
            ),
            Div(
                P("Remaining", style="color: #888; font-weight: bold; font-size: 0.7rem; margin: 0; text-transform: uppercase;"), 
                P(stats.get("remaining", "--:--:--"), style="color: #fff; font-size: 1.2rem; margin: 0; font-weight: 500;")
            ),
            Div(
                P("Progress", style="color: #888; font-weight: bold; font-size: 0.7rem; margin: 0; text-transform: uppercase;"), 
                P(f"{stats.get('progress', 0)}%", style="color: #fff; font-size: 1.2rem; margin: 0; font-weight: 500;")
            ),
            Div(
                P("Learning Rate", style="color: #888; font-weight: bold; font-size: 0.7rem; margin: 0; text-transform: uppercase;"), 
                P(stats.get("lr", "0.00e00"), style="color: #fff; font-size: 1.2rem; margin: 0; font-weight: 500;")
            ),
        ),
        style="background: #000; padding: 1.5rem; border-radius: 8px; border: 1px solid #333; margin-bottom: 1.5rem; font-family: 'JetBrains Mono', 'Fira Code', monospace;"
    )

    return (
        H2(f"Monitoring: {dir_name}", id="title-main"),
        time_info, # Insert metrics above the plots
        loss_section,
        rgb_section,
        Div(*aux_cards, style="display: grid; grid-template-columns: repeat(auto-fill, minmax(120px, 1fr)); gap: 0.5rem;")
    )

if __name__ == '__main__':
    serve(host="0.0.0.0", port=5001)