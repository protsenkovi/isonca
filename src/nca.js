// ==========================================
// CONFIGURATION PARAMETERS
// ==========================================
const CONFIG = {
    GRID_SIZE: [256, 256],       // Dimensions of the CA state grid
    SPEED_EXP: 0,                // 2^SPEED_EXP steps per animation frame (0 = 1 step)
    POLL_INTERVAL_MS: 5000,      // How often to check for updated weights
    LASER_DELAY_MS: 200,         // Hold duration before seed turns to eraser
    VIEW_SCALE: 64,              // Rendering scale / zoom factor
    SEED_RADIUS: 36,              // Radius of the mouse interaction
    ERASER_SCALE: 2.0
};

// ==========================================
// SYSTEM INITIALIZATION
// ==========================================
const canvas = document.getElementById("c");
const swissGL = (typeof SwissGL !== 'undefined') ? SwissGL(canvas) : self._SwissGL(canvas);

let modelWeights = null;
let caState = null;
let currentTextureCount = 0;

let currentModelVersion = "none";
let currentModelTime = 0;
let autoUpdate = true; // Toggle state for automatic weight injection
let rawModelJSON = null; // Add this line to cache the JSON payload

function generateShaderUnrolls(texCount) {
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

function initCaState(textureCount) {
    currentTextureCount = textureCount;
    const { emptyWrites } = generateShaderUnrolls(textureCount);
    
    for (let i = 0; i < 2; ++i) {
        caState = swissGL({ FP: `
            ${emptyWrites}
            if (I == ViewSize / 2) {
                FOut = vec4(0, 0, 0, 1); /* Alpha/Maturity channel */
                /* Initialize hidden channels with 1s for the seed */
                ${Array.from({length: textureCount - 1}, (_, idx) => `FOut${idx + 1} = vec4(1);`).join('')}
            }
        `}, { size: CONFIG.GRID_SIZE, layern: textureCount, format: 'rgba16f', story: 2, tag: 'caState' });
    }
}

window.resetGrid = function() {
    if (currentTextureCount > 0) {
        initCaState(currentTextureCount);
    }
};

window.update_nca_weights = function(modelData) {
    if (!modelData || !modelData.w1) return;
    
    const decodeBase64 = d => new Float32Array(Uint8Array.from(atob(d), c => c.charCodeAt(0)).buffer);
    const inputCh = modelData.w1.shape[1];
    const hiddenCh = modelData.w1.shape[0];
    const outputCh = modelData.w2.shape[1];
    
    const requiredTextures = Math.ceil(outputCh / 4.0);
    
    if (!caState || currentTextureCount !== requiredTextures) {
        initCaState(requiredTextures);
    }

    modelWeights = {
        w1: swissGL({}, { size: [inputCh / 4, hiddenCh], format: 'rgba32f', data: decodeBase64(modelData.w1.data64), tag: 'w1' }),
        b1: swissGL({}, { size: [1, hiddenCh], format: 'r32f', data: decodeBase64(modelData.b1.data64), tag: 'b1' }),
        w2: swissGL({}, { size: [outputCh / 4, hiddenCh], format: 'rgba32f', data: decodeBase64(modelData.w2.data64), tag: 'w2' }),
        texCount: requiredTextures,
        inputCh: inputCh,
        hiddenCh: hiddenCh
    };
};

// --- AUTO-UPDATE LOGIC ---

window.toggleAutoUpdate = function() {
    autoUpdate = !autoUpdate;
    updateButtonUI();
    if (autoUpdate) {
        // Force an immediate check when turning ON
        checkVersion(true); 
    }
};

function updateButtonUI(newAvailable = false) {
    const btn = document.getElementById("auto-update-btn");
    if (!btn) return;

    if (autoUpdate) {
        btn.style.background = "#4CAF50"; // Green
        btn.textContent = "Auto-Update: ON (Fetching Latest)";
    } else {
        btn.style.background = newAvailable ? "#ff9800" : "#555"; // Orange if new, Gray if matching
        btn.textContent = newAvailable ? "Auto-Update: OFF (New Weights Ready)" : "Auto-Update: OFF";
    }
}

window.fetchAndUpdateModel = async function(version, mtime) {
    try {
        const res = await fetch("/model.json?t=" + Date.now());
        if (res.ok) {
            const data = await res.json();
            rawModelJSON = data; // Cache the raw JSON here
            window.update_nca_weights(data);
            
            currentModelVersion = version;
            currentModelTime = mtime;
            
            const lbl = document.getElementById("current-model-lbl");
            if (lbl) {
                const dateStr = new Date(mtime * 1000).toLocaleString();
                lbl.innerHTML = `${version}<br/>${dateStr}`;
            }
            updateButtonUI(false);
        }
    } catch (e) {
        console.error("Failed to load model weights.", e);
    }
};

window.downloadModel = function() {
    if (!rawModelJSON) {
        console.warn("No model loaded yet.");
        return;
    }

    // Force auto-update OFF to freeze the current state
    if (autoUpdate) {
        window.toggleAutoUpdate(); 
    }

    // Convert cached JSON back to a Blob
    const dataStr = JSON.stringify(rawModelJSON);
    const blob = new Blob([dataStr], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    
    // Create temporary link and trigger download
    const a = document.createElement("a");
    a.href = url;
    
    // Sanitize version name for safe filename
    const safeVersion = currentModelVersion.replace(/[^a-z0-9]/gi, '_').toLowerCase();
    a.download = `nca_model_${safeVersion}.json`;
    
    document.body.appendChild(a);
    a.click();
    
    // Cleanup
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
};

async function checkVersion(forceFetch = false) {
    try {
        const res = await fetch("/api/version?t=" + Date.now());
        if (res.ok) {
            const data = await res.json();
            const latestVersion = data.version;
            const latestTime = data.mtime;
            
            // Check if backend model is newer than what we have in JS
            const isNew = (latestVersion !== "none") && 
                          (latestVersion !== currentModelVersion || latestTime !== currentModelTime);
            
            if (isNew) {
                if (currentModelVersion === "none" || autoUpdate || forceFetch) {
                    await window.fetchAndUpdateModel(latestVersion, latestTime);
                } else {
                    // Alert the user via button color without destroying their grid state
                    updateButtonUI(true); 
                }
            } else {
                updateButtonUI(false);
            }
        }
    } catch (e) {}
}

setInterval(checkVersion, CONFIG.POLL_INTERVAL_MS);
checkVersion();

// --- RENDERING PIPELINE ---

function step() {
    if (!modelWeights || !caState) return;
    
    const unrolls = generateShaderUnrolls(modelWeights.texCount);

    swissGL({...modelWeights, seed: Math.random() * 26321, FP: `
        const int TEX_COUNT = ${modelWeights.texCount};
        vec4 stateVector[TEX_COUNT * 2], stateUpdate[TEX_COUNT];
        float maxAlpha = 0.0;

        void aggregateNeighbor(int x, int y, float w) {
            ivec2 p = (ivec2(I.x + x, I.y + y) + ViewSize) % ViewSize;
            ${unrolls.neibReads}
        }

        void fragment() {
            ${unrolls.initReads}
            
            if (hash(ivec3(I, seed)).x > 0.5) return; /* Stochastic update rate */
            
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
            
            //const float omega0 = 3.0; // Must match the Python side

            for (int h = 0; h < hCh; ++h) {
                float val = b1(ivec2(0, h)).x; // Bias
                for (int i = 0; i < inCh; ++i) {
                    val += dot(stateVector[i], w1(ivec2(i, h)));
                }
                
                // --- SIREN Activation ---
                //float activation = sin(omega0 * val);
                // --- ReLU Activation ---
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
    `}, caState);
}

const inc = `
uniform vec2 aspect;
vec2 gridToHexWorld(ivec2 id, ivec2 gridSize) {
    vec2 ext = vec2(gridSize - 1);
    vec2 p = vec2(id) - ext * 0.5;
    p *= mat2(1, -0.5, 0.0, sqrt(3.) / 2.);
    p.x = (fract(p.x / ext.x + 0.5) - 0.5) * ext.x;
    return p;
}
vec2 worldToNDC(vec2 p) {
    return p * aspect / float(${CONFIG.VIEW_SCALE});
}
vec2 ndcToWorld(vec2 p) {
    return p * float(${CONFIG.VIEW_SCALE}) / aspect;
}
`;

function getAspect() {
    const [w, h] = [canvas.clientWidth, canvas.clientHeight];
    return [1.0, w / Math.max(h, 1)];
}

let mousePos = null;
let pressTime = 0;

function plantSeed() {
    if (!caState || !modelWeights) return;
    
    let seedWrites = `FOut = vec4(0,0,0,1);`;
    for(let i=1; i<modelWeights.texCount; i++) {
        seedWrites += `FOut${i} = vec4(1);`;
    }
    
    let passThrough = `FOut=Src(I,0);`;
    for(let i=1; i<modelWeights.texCount; i++) {
        passThrough += `FOut${i}=Src(I,${i});`;
    }

    swissGL({aspect: getAspect(), mousePos, Inc: inc, FP:`
        ${passThrough}
        vec2 r = abs(gridToHexWorld(I, ViewSize) - ndcToWorld(mousePos * float(${CONFIG.SEED_RADIUS})));
        if (max(r.x, dot(r, vec2(0.5, 0.866))) < 0.5) {
            ${seedWrites}                
        }
    `}, caState);
}

const setPointer = (e, buttons) => {
    const [w, h] = [canvas.clientWidth, canvas.clientHeight];
    mousePos = buttons ? [2 * e.offsetX / w - 1, 1.0 - 2 * e.offsetY / h] : null;
};

canvas.addEventListener('pointerdown', e => {
    if (!e.isPrimary) return;
    setPointer(e, e.buttons);
    pressTime = Date.now();
});
canvas.addEventListener('pointerout', e => setPointer(e, 0));
canvas.addEventListener('pointerup', e => {
    if (mousePos && Date.now() - pressTime < CONFIG.LASER_DELAY_MS) plantSeed();
    setPointer(e, 0);
});
canvas.addEventListener('pointermove', e => {
    if (!e.isPrimary || e.buttons != 1) return;
    setPointer(e, e.buttons);
});

function adjustCanvas() {
    const dpr = window.devicePixelRatio;
    const w = canvas.clientWidth * dpr, h = canvas.clientHeight * dpr;
    if (canvas.width != w || canvas.height != h) {
        canvas.width = w; canvas.height = h;
    }        
}

function frame(time) {
    requestAnimationFrame(frame);
    adjustCanvas();

    if (!caState) return;

    const stepOrSkipN = Math.pow(2.0, Math.abs(CONFIG.SPEED_EXP));
    
    for (let i = 0; i < stepOrSkipN; ++i) step();

    swissGL({Clear: [1.0, 1.0, 1.0, 1]});

    const common = {aspect: getAspect()};
    if (mousePos && Date.now() - pressTime > CONFIG.LASER_DELAY_MS) {
        let eraseWrites = `FOut = vec4(c);`;
        for(let i=1; i<modelWeights.texCount; i++) eraseWrites += `FOut${i} = vec4(c);`;

        swissGL({...common, mousePos, Inc: inc, Blend: 'd*s', FP:`
            vec2 wld = gridToHexWorld(I, ViewSize);
            // Use scale factor to adjust radius
            float c = smoothstep(0.1, 0.15, length(worldToNDC(wld) - mousePos) * (4.0 / float(${CONFIG.ERASER_SCALE})));
            ${eraseWrites}
        `}, caState[0]);
        
        swissGL({...common, mousePos, Inc: inc, Blend: 'd*(1-sa)+s',
            // Scale the red indicator circle size
            VP: `mousePos + XY * aspect * (0.1 * float(${CONFIG.ERASER_SCALE})), 0, 1`,
            FP: `smoothstep(1.0, 0.1, length(XY) * 1.0) * vec4(1, 0, 0, 0.7)` 
        });
    }

    swissGL({caState0: caState[0], caState1: caState[1], ...common,
        t: 0.0,
        Grid: caState[0].size, Mesh: [20, 1], DepthTest: 1, Inc: inc + `varying vec4 state;`, VP:`
        state = mix(caState0(ID.xy, 0), caState1(ID.xy, 0), t);
        vec2 wld = gridToHexWorld(ID.xy, Grid.xy);
        float r = clamp(state.a / 0.1, 0.0, 1.0);
        VPos.xy = worldToNDC(wld + vec2(UV.y * r, 0.0) * rot2(UV.x * TAU));
        VPos.z = UV.y;`, FP:`
        FOut = vec4(0.9 * (1.0 - state.a) + state.rgb, 1);
        FOut.rgb *= 1.0 - UV.y * UV.y * 0.2;`});
}
requestAnimationFrame(frame);