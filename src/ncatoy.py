# src/ncatoy.py
import sys
import urllib.request
from pathlib import Path
from fasthtml.common import *
from starlette.responses import FileResponse

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TARGET_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT / "outputs"

SWISSGL_CODE = ""
search_paths = list(SCRIPT_DIR.glob("*wissgl*")) + list(PROJECT_ROOT.glob("*wissgl*"))

for path in search_paths:
    if path.is_file() and path.suffix != ".py":
        try:
            SWISSGL_CODE = path.read_text(encoding="utf-8")
            break
        except Exception:
            pass

if not SWISSGL_CODE:
    try:
        url = "https://google-research.github.io/self-organising-systems/isonca/swissgl.js"
        req = urllib.request.urlopen(url, timeout=5)
        SWISSGL_CODE = req.read().decode('utf-8')
    except Exception as e:
        SWISSGL_CODE = f"console.error('SwissGL Load Error: {e}');"

app, rt = fast_app()

def get_model_folders():
    folders = []
    if not TARGET_DIR.exists(): 
        return folders
    for d in TARGET_DIR.iterdir():
        if d.is_dir() and (d / 'model.json').exists():
            folders.append(d.name)
    return sorted(folders, reverse=True)

@rt('/models/{folder:str}/model.json')
def serve_model(folder: str):
    path = TARGET_DIR / folder / "model.json"
    if path.exists():
        return FileResponse(path, media_type="application/json")
    return Response(status_code=404)

# TOY_JS refactored to use per-instance configuration (this.config)
TOY_JS = """
const VIEWERS = [];

class NCAViewer {
    constructor(containerId, modelUrl, customConfig = {}) {
        this.config = Object.assign({
            GRID_SIZE: [256, 256],
            SPEED_EXP: 0,
            LASER_DELAY_MS: 200,
            VIEW_SCALE: 64,
            SEED_RADIUS: 36,
            ERASER_SCALE: 2.0
        }, customConfig);

        this.container = document.getElementById(containerId);
        this.canvas = this.container.querySelector('canvas');
        this.btn = this.container.querySelector('.play-btn');
        this.swissGL = (typeof SwissGL !== 'undefined') ? SwissGL(this.canvas) : self._SwissGL(this.canvas);
        
        this.paused = true;
        this.modelWeights = null;
        this.caState = null;
        this.texCount = 0;
        
        this.mousePos = null;
        this.pressTime = 0;
        
        this.setupInteractions();
        this.loadModel(modelUrl);
        
        VIEWERS.push(this);
    }
    
    toggle() {
        this.paused = !this.paused;
        this.btn.textContent = this.paused ? "▶ Start" : "⏸ Pause";
        this.btn.style.background = this.paused ? "#4CAF50" : "#f44336";
    }

    reset() {
        if (this.texCount > 0) this.initCaState(this.texCount);
    }

    generateShaderUnrolls(texCount) {
        let neibReads = `vec4 v0 = Src(p, 0); maxAlpha = max(maxAlpha, v0.a); stateVector[TEX_COUNT] += w * v0;`;
        let initReads = `stateVector[0] = Src(I, 0); stateVector[TEX_COUNT] = -12.0 * stateVector[0]; stateUpdate[0] = vec4(0.0); FOut = stateVector[0];`;
        let stateWrites = `FOut = stateVector[0];`;

        for (let i = 1; i < texCount; i++) {
            neibReads += `stateVector[TEX_COUNT + ${i}] += w * Src(p, ${i});`;
            initReads += `stateVector[${i}] = Src(I, ${i}); stateVector[TEX_COUNT + ${i}] = -12.0 * stateVector[${i}]; stateUpdate[${i}] = vec4(0.0); FOut${i} = stateVector[${i}];`;
            stateWrites += `FOut${i} = stateVector[${i}];`;
        }

        let emptyWrites = `FOut = vec4(0);`;
        for (let i = 1; i < texCount; i++) emptyWrites += `FOut${i} = vec4(0);`;

        return { neibReads, initReads, stateWrites, emptyWrites };
    }

    initCaState(textureCount) {
        this.texCount = textureCount;
        const { emptyWrites } = this.generateShaderUnrolls(textureCount);
        
        this.caState = null;
        const states = [];
        for (let i = 0; i < 2; ++i) {
            states.push(this.swissGL({ FP: `
                ${emptyWrites}
                if (I == ViewSize / 2) {
                    FOut = vec4(0, 0, 0, 1);
                    ${Array.from({length: textureCount - 1}, (_, idx) => `FOut${idx + 1} = vec4(1);`).join('')}
                }
            `}, { size: this.config.GRID_SIZE, layern: textureCount, format: 'rgba16f', story: 2, tag: 'caState'+i }));
        }
        this.caState = states[1]; 
    }

    async loadModel(url) {
        try {
            const res = await fetch(url);
            if (!res.ok) return;
            const modelData = await res.json();
            
            const decodeBase64 = d => new Float32Array(Uint8Array.from(atob(d), c => c.charCodeAt(0)).buffer);
            const inputCh = modelData.w1.shape[1];
            const hiddenCh = modelData.w1.shape[0];
            const outputCh = modelData.w2.shape[1];
            
            const requiredTextures = Math.ceil(outputCh / 4.0);
            this.initCaState(requiredTextures);

            this.modelWeights = {
                w1: this.swissGL({}, { size: [inputCh / 4, hiddenCh], format: 'rgba32f', data: decodeBase64(modelData.w1.data64), tag: 'w1' }),
                b1: this.swissGL({}, { size: [1, hiddenCh], format: 'r32f', data: decodeBase64(modelData.b1.data64), tag: 'b1' }),
                w2: this.swissGL({}, { size: [outputCh / 4, hiddenCh], format: 'rgba32f', data: decodeBase64(modelData.w2.data64), tag: 'w2' }),
                texCount: requiredTextures,
                inputCh: inputCh,
                hiddenCh: hiddenCh
            };
        } catch (e) { console.error("Load failed", e); }
    }

    step() {
        if (!this.modelWeights || !this.caState) return;
        const unrolls = this.generateShaderUnrolls(this.modelWeights.texCount);

        this.swissGL({...this.modelWeights, seed: Math.random() * 26321, FP: `
            const int TEX_COUNT = ${this.modelWeights.texCount};
            vec4 stateVector[TEX_COUNT * 2], stateUpdate[TEX_COUNT];
            float maxAlpha = 0.0;

            void aggregateNeighbor(int x, int y, float w) {
                ivec2 p = (ivec2(I.x + x, I.y + y) + ViewSize) % ViewSize;
                ${unrolls.neibReads}
            }

            void fragment() {
                ${unrolls.initReads}
                if (hash(ivec3(I, seed)).x > 0.5) return;
                
                maxAlpha = stateVector[0].a;
                aggregateNeighbor(-1, -1, 2.0); aggregateNeighbor(0, -1, 2.0); 
                aggregateNeighbor(-1,  0, 2.0); aggregateNeighbor(1,  0, 2.0);
                aggregateNeighbor( 0,  1, 2.0); aggregateNeighbor(1,  1, 2.0);
                
                if (maxAlpha < 0.1) {
                    ${unrolls.emptyWrites}
                    return;
                }
                
                int inCh = w1_size().x;
                int hCh = w1_size().y;

                for (int h = 0; h < hCh; ++h) {
                    float val = b1(ivec2(0, h)).x;
                    for (int i = 0; i < inCh; ++i) {
                        val += dot(stateVector[i], w1(ivec2(i, h)));
                    }
                    float activation = max(0.0, val);
                    for (int i = 0; i < TEX_COUNT; ++i) {
                        stateUpdate[i] += activation * w2(ivec2(i, h));
                    }
                }
                
                for (int i = 0; i < TEX_COUNT; ++i) {
                    stateVector[i] = clamp(stateVector[i] + stateUpdate[i], -2.0, 2.0);
                }
                ${unrolls.stateWrites}
            }
        `}, this.caState);
    }

    getAspect() {
        const w = this.canvas.clientWidth;
        const h = this.canvas.clientHeight;
        return [1.0, w / Math.max(h, 1)];
    }

    getShaderIncludes() {
        return `
            uniform vec2 aspect;
            vec2 gridToHexWorld(ivec2 id, ivec2 gridSize) {
                vec2 ext = vec2(gridSize - 1);
                vec2 p = vec2(id) - ext * 0.5;
                p *= mat2(1, -0.5, 0.0, sqrt(3.) / 2.);
                p.x = (fract(p.x / ext.x + 0.5) - 0.5) * ext.x;
                return p;
            }
            vec2 ndcToWorld(vec2 p) { return p * float(${this.config.VIEW_SCALE}) / aspect; }
            vec2 worldToNDC(vec2 p) { return p * aspect / float(${this.config.VIEW_SCALE}); }
        `;
    }

    setupInteractions() {
        const setPointer = (e, buttons) => {
            const w = this.canvas.clientWidth;
            const h = this.canvas.clientHeight;
            this.mousePos = buttons ? [2 * e.offsetX / w - 1, 1.0 - 2 * e.offsetY / h] : null;
        };

        this.canvas.addEventListener('pointerdown', e => {
            if (!e.isPrimary) return;
            setPointer(e, e.buttons);
            this.pressTime = Date.now();
        });
        this.canvas.addEventListener('pointerout', e => setPointer(e, 0));
        this.canvas.addEventListener('pointerup', e => {
            if (this.mousePos && Date.now() - this.pressTime < this.config.LASER_DELAY_MS) this.plantSeed();
            setPointer(e, 0);
        });
        this.canvas.addEventListener('pointermove', e => {
            if (!e.isPrimary || e.buttons != 1) return;
            setPointer(e, e.buttons);
        });
    }

    plantSeed() {
        if (!this.caState || !this.modelWeights) return;
        let seedWrites = `FOut = vec4(0,0,0,1);`;
        for(let i=1; i<this.modelWeights.texCount; i++) seedWrites += `FOut${i} = vec4(1);`;
        
        let passThrough = `FOut=Src(I,0);`;
        for(let i=1; i<this.modelWeights.texCount; i++) passThrough += `FOut${i}=Src(I,${i});`;

        this.swissGL({aspect: this.getAspect(), mousePos: this.mousePos, Inc: this.getShaderIncludes(), FP:`
            ${passThrough}
            vec2 r = abs(gridToHexWorld(I, ViewSize) - ndcToWorld(mousePos * float(${this.config.SEED_RADIUS})));
            if (max(r.x, dot(r, vec2(0.5, 0.866))) < 0.5) {
                ${seedWrites}                
            }
        `}, this.caState);
    }

    draw() {
        if (!this.caState) return;
        
        const dpr = window.devicePixelRatio;
        const w = this.canvas.clientWidth * dpr;
        const h = this.canvas.clientHeight * dpr;
        if (this.canvas.width != w || this.canvas.height != h) {
            this.canvas.width = w; this.canvas.height = h;
        }

        this.swissGL({Clear: [1.0, 1.0, 1.0, 1]});

        const inc = this.getShaderIncludes();
        const common = {aspect: this.getAspect()};
        
        if (this.mousePos && Date.now() - this.pressTime > this.config.LASER_DELAY_MS) {
            let eraseWrites = `FOut = vec4(c);`;
            for(let i=1; i<this.modelWeights.texCount; i++) eraseWrites += `FOut${i} = vec4(c);`;

            this.swissGL({...common, mousePos: this.mousePos, Inc: inc, Blend: 'd*s', FP:`
                vec2 wld = gridToHexWorld(I, ViewSize);
                float c = smoothstep(0.1, 0.15, length(worldToNDC(wld) - mousePos) * (4.0 / float(${this.config.ERASER_SCALE})));
                ${eraseWrites}
            `}, this.caState[0]);
            
            this.swissGL({...common, mousePos: this.mousePos, Inc: inc, Blend: 'd*(1-sa)+s',
                VP: `mousePos + XY * aspect * (0.1 * float(${this.config.ERASER_SCALE})), 0, 1`,
                FP: `smoothstep(1.0, 0.1, length(XY) * 1.0) * vec4(1, 0, 0, 0.7)` 
            });
        }

        this.swissGL({caState0: this.caState[0], caState1: this.caState[1], ...common,
            t: 0.0, Grid: this.caState[0].size, Mesh: [20, 1], DepthTest: 1, Inc: inc + `varying vec4 state;`, VP:`
            state = mix(caState0(ID.xy, 0), caState1(ID.xy, 0), t);
            vec2 wld = gridToHexWorld(ID.xy, Grid.xy);
            float r = clamp(state.a / 0.1, 0.0, 1.0);
            VPos.xy = worldToNDC(wld + vec2(UV.y * r, 0.0) * rot2(UV.x * TAU));
            VPos.z = UV.y;`, FP:`
            FOut = vec4(0.9 * (1.0 - state.a) + state.rgb, 1);
            FOut.rgb *= 1.0 - UV.y * UV.y * 0.2;`});
    }
}

function globalLoop() {
    VIEWERS.forEach(v => {
        if (!v.paused && v.modelWeights && v.caState) {
            const stepN = Math.pow(2.0, Math.abs(v.config.SPEED_EXP));
            for(let i=0; i<stepN; i++) v.step();
        }
        if (v.caState) v.draw();
    });
    requestAnimationFrame(globalLoop);
}
requestAnimationFrame(globalLoop);
"""

# New route for the detailed, expanded interactive sandbox
@rt('/model/{folder:str}')
def get_model_sandbox(folder: str):
    container_id = "detailed_sandbox"
    
    controls = Div(
        Button("▶ Start", cls="play-btn", onclick=f"{container_id}_inst.toggle()", style="flex: 1; background: #4CAF50; color: white; border: none; padding: 1rem; border-radius: 4px; cursor: pointer; font-weight: bold; font-size: 1.1rem;"),
        Button("🔄 Reset Grid", onclick=f"{container_id}_inst.reset()", style="flex: 1; background: #2196F3; color: white; border: none; padding: 1rem; border-radius: 4px; cursor: pointer; font-weight: bold; font-size: 1.1rem;"),
        A("⬅ Back to Gallery", href="/", style="flex: 1; background: #555; color: white; text-align: center; text-decoration: none; border-radius: 4px; padding: 1rem; font-weight: bold; font-size: 1.1rem; display: flex; align-items: center; justify-content: center;"),
        style="display: flex; gap: 1rem; margin-top: 1rem;"
    )
    
    # Instantiate with a 4x bigger grid (1024x1024) and zoomed out view scale
    init_script = Script(NotStr(f"""
        const {container_id}_inst = new NCAViewer('{container_id}', '/models/{folder}/model.json', {{
            GRID_SIZE: [1024, 1024],
            VIEW_SCALE: 256, 
            SEED_RADIUS: 120,
            ERASER_SCALE: 4.0
        }});
        // Auto-start the detailed view
        {container_id}_inst.toggle();
    """))
    
    return (
        Title(f"Sandbox - {folder}"),
        Main(
            Script(NotStr(SWISSGL_CODE)),
            Script(NotStr(TOY_JS)),
            
            H2(f"Interactive Sandbox: {folder}", style="padding: 0; margin-top: 1.5rem;"),
            P("Grid Size: 1024x1024. Click and hold to plant a seed. Hold longer to erase.", style="color: #666;"),
            
            Div(
                # Massive canvas for playground area
                Canvas(style="width: 100%; height: 75vh; max-height: 1000px; background: #fff; cursor: crosshair; border-radius: 8px; border: 1px solid #333; display: block; box-shadow: 0 10px 30px rgba(0,0,0,0.1);"),
                controls,
                init_script,
                id=container_id
            ),
            
            style="max-width: 1600px; margin: 0 auto; padding: 1.5rem; font-family: sans-serif;"
        )
    )

@rt('/')
def get():
    folders = get_model_folders()
    cards = []
    
    for i, folder in enumerate(folders):
        container_id = f"model_{i}"
        
        controls = Div(
            Button("▶", cls="play-btn", onclick=f"{container_id}_inst.toggle()", title="Play/Pause", style="background: #4CAF50; color: white; border: none; padding: 0.5rem; border-radius: 4px; cursor: pointer; font-weight: bold;"),
            Button("🔄", onclick=f"{container_id}_inst.reset()", title="Reset", style="background: #2196F3; color: white; border: none; padding: 0.5rem; border-radius: 4px; cursor: pointer; font-weight: bold;"),
            A("Expand ↗", href=f"/model/{folder}", style="flex: 1; background: #333; color: white; text-align: center; text-decoration: none; border: none; padding: 0.5rem; border-radius: 4px; font-weight: bold; display: flex; align-items: center; justify-content: center;"),
            style="display: flex; gap: 0.5rem; margin-top: 0.5rem;"
        )
        
        # Standard size (256x256) for the gallery cards
        init_script = Script(NotStr(f"const {container_id}_inst = new NCAViewer('{container_id}', '/models/{folder}/model.json');"))
        
        card = Card(
            Div(
                Canvas(style="width: 100%; aspect-ratio: 1/1; background: #fff; cursor: crosshair; border-radius: 4px; border: 1px solid #ddd; display: block;"),
                controls,
                init_script,
                id=container_id
            ),
            header=H4(folder, style="font-size: 0.9rem; margin: 0; word-break: break-all;")
        )
        cards.append(card)

    grid = Div(*cards, style="display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 1.5rem; padding: 1.5rem;")

    return (
        Title("NCA Model Demo Toy"),
        Main(
            Script(NotStr(SWISSGL_CODE)),
            Script(NotStr(TOY_JS)),
            
            H2(f"Trained Models ({len(folders)})", style="padding: 0 1.5rem; margin-top: 1.5rem;"),
            grid,
            
            style="max-width: 1400px; margin: 0 auto; font-family: sans-serif;"
        )
    )

if __name__ == '__main__':
    serve(host="0.0.0.0", port=5002)