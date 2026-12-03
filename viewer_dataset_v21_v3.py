import asyncio
import csv
import hashlib
import json
import os
import sys
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(SCRIPT_DIR, "dataset_harpia_v21_baremetal.csv")
PHI = (1.0 + np.sqrt(5.0)) / 2.0


def load_and_validate_dataset(csv_path: str) -> dict:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset não encontrado: {csv_path}")

    frames = []
    prev_expected = "0" * 128
    chain_valid = True
    first_broken = None
    rdtsc_sum = 0

    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame_idx = int(row["frame"])
            ts_ns = int(row["timestamp_ns"])
            rdtsc_cycles = int(row["rdtsc_cycles"])
            t_sim = float(row["t_sim"])
            noise_prob_p = float(row.get("noise_prob_p", 1.0))
            thermal_pct = float(row.get("thermal_noise_pct", 100.0))
            bitflip_pct = float(row.get("bit_flip_pct", 100.0))
            bitflips_cnt = int(row.get("bit_flips_count", 2))

            coherence_avg = float(row["coherence_avg"])
            coherence_min = float(row["coherence_min"])
            q_stream = float(row["quantum_stream"])
            bell_chsh = float(row["bell_chsh"])
            vr_hilbert = float(row["vr_hilbert_reversion"])
            claimed_prev = row["prev_sha512"].strip()
            claimed_hash = row["sha512"].strip()

            payload = (
                f"{claimed_prev}|{frame_idx}|{rdtsc_cycles}|{t_sim:.4f}|"
                f"{noise_prob_p:.2f}|{coherence_avg:.8f}|{bell_chsh:.6f}|{vr_hilbert:.6f}"
            ).encode("utf-8")
            computed_hash = hashlib.sha512(payload).hexdigest()
            frame_ok = (claimed_prev == prev_expected) and (computed_hash == claimed_hash)

            if not frame_ok and chain_valid:
                chain_valid = False
                first_broken = frame_idx

            rdtsc_sum += rdtsc_cycles
            frames.append({
                "frame": frame_idx,
                "timestamp_ns": ts_ns,
                "rdtsc_cycles": rdtsc_cycles,
                "t_sim": t_sim,
                "noise_prob_p": noise_prob_p,
                "thermal_noise_pct": thermal_pct,
                "bit_flip_pct": bitflip_pct,
                "bit_flips_count": bitflips_cnt,
                "coherence_avg": coherence_avg,
                "coherence_min": coherence_min,
                "quantum_stream": q_stream,
                "sha512_chained": claimed_hash,
                "chain_ok": frame_ok,
                "x0": float(row["x0"]),
                "y0": float(row["y0"]),
                "z0": float(row["z0"]),
                "s0": float(row["s0"]),
                "analysers": {
                    "noether_charge": float(row["noether_charge"]),
                    "er_epr_correlation": float(row["er_epr_correlation"]),
                    "shannon_entropy": float(row["shannon_entropy"]),
                    "einstein_gravitational_tensor": float(row["einstein_gravitational_tensor"]),
                    "novel_plasma_iter_cern": float(row["novel_plasma_iter_cern"]),
                    "von_neumann_entropy": float(row["von_neumann_entropy"]),
                    "bell_chsh": bell_chsh,
                    "phase_decoherence": float(row["phase_decoherence"]),
                    "action_density": float(row["action_density"]),
                    "vr_hilbert_reversion": vr_hilbert,
                },
            })
            prev_expected = claimed_hash

    return {
        "csv_name": os.path.basename(csv_path),
        "total_frames": len(frames),
        "chain_valid": chain_valid,
        "first_broken": first_broken,
        "rdtsc_avg": (rdtsc_sum / len(frames)) if frames else 0.0,
        "frames": frames,
    }


CSV_TARGET = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CSV
AUDIT_BUNDLE = load_and_validate_dataset(CSV_TARGET)
DATASET_FRAMES = AUDIT_BUNDLE["frames"]

app = FastAPI(title="Harpia V21 - Standalone SHA-512 Dataset Validator")


@app.get("/", response_class=HTMLResponse)
async def get_index():
    return HTML_INTERFACE


@app.websocket("/ws/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    n_qumodes = 1200
    R_TORUS = 21.0
    r_TORUS = 2.5
    F_FLATTENING = 0.5
    pos_idx = 0

    try:
        while True:
            try:
                raw_msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.001)
                cfg = json.loads(raw_msg)
                n_qumodes = int(cfg.get("n_qumodes", n_qumodes))
            except asyncio.TimeoutError:
                pass

            rec = DATASET_FRAMES[pos_idx % len(DATASET_FRAMES)]
            t_sim = rec["t_sim"]
            local_s = rec["s0"]

            offsets = np.arange(n_qumodes) * (2.0 * np.pi / max(1, n_qumodes))
            base_angle = np.arctan2(rec["y0"], rec["x0"])
            dyn_r = r_TORUS * (1.0 + (1.0 - local_s) * 0.00001 * np.sin(rec["frame"] / (PHI * PHI * 10.0)))
            radial = R_TORUS + dyn_r * np.cos(t_sim)
            angles = base_angle + offsets
            xs = radial * np.cos(angles)
            ys = radial * np.sin(angles)
            zs = np.full(n_qumodes, (dyn_r * F_FLATTENING) * np.sin(t_sim))

            display_count = min(n_qumodes, 300)
            payload = {
                "frame": rec["frame"],
                "timestamp_ns": rec["timestamp_ns"],
                "rdtsc_cycles": rec["rdtsc_cycles"],
                "rdtsc_avg": AUDIT_BUNDLE["rdtsc_avg"],
                "chain_valid": AUDIT_BUNDLE["chain_valid"],
                "frame_valid": rec["chain_ok"],
                "csv_name": AUDIT_BUNDLE["csv_name"],
                "total_frames": AUDIT_BUNDLE["total_frames"],
                "noise_prob_p": rec["noise_prob_p"],
                "thermal_noise_pct": rec["thermal_noise_pct"],
                "bit_flip_pct": rec["bit_flip_pct"],
                "bit_flips_count": rec["bit_flips_count"],
                "coherence_avg": rec["coherence_avg"],
                "coherence_min": rec["coherence_min"],
                "quantum_stream": rec["quantum_stream"],
                "sha512_chained": rec["sha512_chained"],
                "analysers": rec["analysers"],
                "qumodes": [
                    {
                        "id": i,
                        "x": float(xs[i]),
                        "y": float(ys[i]),
                        "z": float(zs[i]),
                        "s": float(local_s),
                    }
                    for i in range(display_count)
                ],
            }
            await websocket.send_text(json.dumps(payload))
            pos_idx += 1
            await asyncio.sleep(0.033)
    except WebSocketDisconnect:
        pass


HTML_INTERFACE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>HARPIA V21 | BareMetal SHA-512 Validator KARDASHEV II TECHNOLOGY</title>
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Share+Tech+Mono&display=swap" rel="stylesheet">
<style>
  :root { --void:#03050d; --cyan:#19e3ff; --mag:#ff3df2; --mint:#5dffb0; --red:#ff3355; --amber:#ffcc33; --ink:#d6e8ff; --dim:#6f88a8;
    --glass:rgba(8,16,34,.55); --pw:0px;
    --disp:'Orbitron','Segoe UI',system-ui,sans-serif; --mono:'Share Tech Mono','Courier New',monospace; }
  * { box-sizing:border-box; }
  html,body { margin:0; height:100%; overflow:hidden; background:var(--void); color:var(--ink); font-family:var(--mono); }
  #canvas-container { position:fixed; inset:0; touch-action:none; }
  #crt { position:fixed; inset:0; pointer-events:none; z-index:5; mix-blend-mode:overlay;
    background:repeating-linear-gradient(0deg, rgba(255,255,255,.025) 0 1px, transparent 1px 3px); }
  .glass { background:var(--glass); backdrop-filter:blur(14px) saturate(1.4); -webkit-backdrop-filter:blur(14px) saturate(1.4);
    border:1px solid rgba(25,227,255,.28); box-shadow:0 0 40px rgba(25,227,255,.07), inset 0 0 30px rgba(25,227,255,.04); transition:border-color .3s, box-shadow .3s; }

  #brand { position:fixed; top:20px; left:26px; z-index:6; pointer-events:none; }
  #brand h1 { margin:0; font:900 34px/1 var(--disp); letter-spacing:.16em; color:transparent; -webkit-background-clip:text; background-clip:text;
    background-image:linear-gradient(100deg,var(--cyan),#fff 40%,var(--mint) 80%); background-size:200% 100%; animation:sheen 6s linear infinite;
    filter:drop-shadow(0 0 14px rgba(25,227,255,.5)); }
  @keyframes sheen { to { background-position:-200% 0; } }
  #brand p { margin:6px 0 0; color:var(--dim); font-size:12px; letter-spacing:.06em; }

  #chainpill { position:fixed; top:22px; left:50%; translate:calc(-50% - var(--pw)/2) 0; z-index:6; padding:9px 22px; border-radius:999px;
    font:700 12px var(--disp); letter-spacing:.12em; white-space:nowrap; color:var(--dim); }
  #chainpill.ok { color:var(--mint); border-color:rgba(93,255,176,.6); box-shadow:0 0 30px rgba(93,255,176,.22); }
  #chainpill.fail { color:var(--red); border-color:rgba(255,51,85,.7); box-shadow:0 0 30px rgba(255,51,85,.3); }
  #chainpill.pop { animation:pop .9s cubic-bezier(.2,.8,.2,1); }
  @keyframes pop { 0% { scale:1.4; filter:brightness(2.2); } 100% { scale:1; filter:none; } }

  #hero { position:fixed; left:26px; top:96px; z-index:6; display:grid; gap:16px; pointer-events:none; }
  .big b { display:block; font:700 28px/1.05 var(--disp); color:#fff; text-shadow:0 0 18px currentColor; }
  .big span { font-size:12px; color:var(--dim); }
  .big.c b { color:var(--cyan); } .big.m b { color:var(--mag); } .big.g b { color:var(--mint); }

  #hud { position:fixed; top:14px; right:14px; bottom:122px; width:min(400px, calc(100vw - 28px)); z-index:7; border-radius:14px; padding:16px 18px;
    overflow-y:auto; transition:transform .45s cubic-bezier(.2,.8,.2,1), opacity .3s, border-color .3s; }
  #hud.hide { transform:translateX(112%); opacity:0; pointer-events:none; }
  body.bad #hud, body.bad #chainpill { border-color:rgba(255,51,85,.75); box-shadow:0 0 40px rgba(255,51,85,.25); }
  #hud h2 { margin:14px 0 8px; font:700 12px var(--disp); letter-spacing:.14em; color:var(--cyan); }
  #hud h2:first-child { margin-top:0; }
  .kv { display:flex; justify-content:space-between; gap:10px; font-size:12.5px; margin-bottom:5px; } .kv i { font-style:normal; color:var(--dim); }
  .hl { color:var(--mint); } .red { color:var(--red); text-shadow:0 0 10px rgba(255,51,85,.5); }
  .an { display:grid; grid-template-columns:1fr 100px; gap:2px 10px; align-items:center; margin-bottom:7px; font-size:12px; }
  .an i { font-style:normal; color:var(--dim); } .an b { grid-column:1; font-weight:normal; color:var(--ink); } .an canvas { grid-column:2; grid-row:1 / span 2; width:100px; height:24px; }
  .noise { border:1px dashed rgba(255,51,85,.5); background:rgba(255,0,55,.07); border-radius:8px; padding:8px 10px; font-size:12px; line-height:1.7; }
  #hash { font-size:10.5px; line-height:1.5; word-break:break-all; color:var(--mint); text-shadow:0 0 8px rgba(93,255,176,.5); }
  body.bad #hash { color:var(--red); text-shadow:0 0 8px rgba(255,51,85,.6); }
  #status { display:flex; align-items:center; gap:8px; margin-top:10px; font-size:11.5px; color:var(--amber); }
  #status::before { content:""; width:8px; height:8px; border-radius:50%; background:currentColor; box-shadow:0 0 10px currentColor; animation:beat 1.4s ease-in-out infinite; }
  @keyframes beat { 50% { opacity:.25; transform:scale(.7); } }

  #dock { position:fixed; left:14px; right:calc(var(--pw) + 28px); bottom:14px; z-index:8; border-radius:16px; padding:10px 14px 12px; transition:right .45s cubic-bezier(.2,.8,.2,1); }
  #ctl { display:flex; gap:7px; align-items:center; flex-wrap:wrap; }
  #ctl button, #boot button { background:rgba(25,227,255,.08); color:var(--ink); border:1px solid rgba(25,227,255,.35); border-radius:999px; padding:6px 13px;
    font:inherit; font-size:12px; cursor:pointer; transition:background .15s, box-shadow .15s, transform .1s; }
  #ctl button:hover, #boot button:hover { background:rgba(25,227,255,.22); box-shadow:0 0 14px rgba(25,227,255,.45); }
  #ctl button:active { transform:scale(.94); } #ctl button.on { background:rgba(25,227,255,.28); border-color:var(--cyan); }
  button:focus-visible, input:focus-visible { outline:2px solid var(--mag); outline-offset:2px; }
  #qsl { display:flex; align-items:center; gap:8px; margin-left:auto; font-size:12px; color:var(--dim); } #qsl input { width:min(24vw,200px); accent-color:var(--cyan); }
  #qsl b { color:var(--cyan); font-weight:normal; min-width:38px; }
  #prog { height:3px; margin-top:10px; background:rgba(255,255,255,.08); border-radius:2px; overflow:hidden; }
  #prog u { display:block; height:100%; width:0; background:linear-gradient(90deg,var(--cyan),var(--mag)); box-shadow:0 0 10px var(--cyan); }
  #hint { position:fixed; left:26px; bottom:128px; z-index:6; font-size:11px; line-height:1.6; color:var(--dim); pointer-events:none; }

  #boot { position:fixed; inset:0; z-index:20; display:grid; place-content:center; text-align:center; background:radial-gradient(ellipse at center, rgba(3,5,13,.35), rgba(3,5,13,.92) 70%); transition:opacity .9s, visibility .9s; }
  #boot.off { opacity:0; visibility:hidden; }
  #boot h3 { font:900 44px var(--disp); letter-spacing:.3em; margin:0 0 10px; color:var(--cyan); text-shadow:0 0 30px var(--cyan); }
  #boot p { margin:0 0 26px; color:var(--dim); font-size:13px; }
  #boot button { font:700 14px var(--disp); letter-spacing:.14em; padding:14px 34px; background:rgba(25,227,255,.14); box-shadow:0 0 30px rgba(25,227,255,.3); animation:beat2 2s ease-in-out infinite; }
  @keyframes beat2 { 50% { box-shadow:0 0 56px rgba(25,227,255,.6); } }
  @media (max-width:900px) { #hero, #hint { display:none; } #brand h1 { font-size:24px; } #chainpill { top:70px; font-size:10px; } }
  @media (prefers-reduced-motion:reduce) { #brand h1, #status::before, #boot button { animation:none; } #chainpill.pop { animation:none; } }
</style>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/shaders/CopyShader.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/shaders/LuminosityHighPassShader.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/postprocessing/EffectComposer.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/postprocessing/RenderPass.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/postprocessing/ShaderPass.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/postprocessing/UnrealBloomPass.js"></script>
<script src="https://cdn.jsdelivr.net/npm/apache-arrow@13.0.0/Arrow.es2015.min.js"></script>
</head>
<body>
<div id="canvas-container"></div>
<div id="crt"></div>

<div id="boot"><div>
  <h3>HARPIA V21 KARDASHEV II TECHNOLOGY</h3>
  <p>Ethereal Diamond &middot; BareMetal SHA-512 Dataset Validator</p>
  <button id="btn_start" onclick="startEmulation()">START VALIDATION STREAM</button>
</div></div>

<div id="brand"><h1>HARPIA V21 KARDASHEV II TECHNOLOGY</h1><p>Ethereal Diamond &middot; standalone baremetal validator</p></div>
<div id="chainpill" class="glass">SHA-512 CHAIN: <span id="h_chain_status">READY</span></div>

<div id="hero">
  <div class="big g"><b id="h_coherence">-</b><span>optical fidelity (avg)</span></div>
  <div class="big c"><b id="an_bell_big">-</b><span>bell_chsh (Tsirelson 2.828)</span></div>
  <div class="big m"><b id="an_vr_big">-</b><span>VR Hilbert reversion</span></div>
  <div class="big"><b id="h_frame" style="font-size:20px">0</b><span>frame</span></div>
</div>

<div id="hint">Drag: orbit &middot; Wheel: zoom &middot; Click: pulse wave<br>Space pause &middot; T trails &middot; B bloom &middot; R orbit &middot; H panel &middot; F fullscreen</div>

<aside id="hud" class="glass">
  <h2>BAREMETAL DATASET</h2>
  <div class="kv"><i>file</i><span id="h_csv_name">-</span></div>
  <div class="kv"><i>rdtsc cycles</i><span id="h_rdtsc" class="hl">0</span></div>
  <div class="kv"><i>rdtsc avg</i><span id="h_rdtsc_avg" class="hl">0.00</span></div>
  <div class="kv"><i>timestamp (ns)</i><span id="h_ts" class="hl">0</span></div>
  <div class="kv"><i>minimum coherence</i><span id="h_min" class="hl">-</span></div>
  <div class="kv"><i>photonic stream</i><span id="h_fluxo" class="hl">-</span></div>

  <h2>FIXED NOISE INJECTION</h2>
  <div class="noise">
    p = <span class="red">1.00 (active)</span><br>
    thermal noise (rotation): <span class="red">100% fixed</span><br>
    bit-flip noise (red flash): <span class="red">100% fixed (<span id="h_flips">2</span> bits/frame)</span><br>
    symbiotic AI core: <span class="hl">noise ignored (0% drift)</span>
  </div>

  <h2>REAL-TIME ANALYZERS</h2>
  <div id="ans"></div>

  <h2>CHAINED SHA-512 (<span id="h_frame_valid" class="hl">OK</span>)</h2>
  <div id="hash">waiting...</div>
  <div id="status">AWAITING START...</div>
</aside>

<div id="dock" class="glass">
  <div id="ctl">
    <button id="bPause">Pause</button><button id="bTr" class="on">Trails</button><button id="bBl" class="on">Bloom</button>
    <button id="bRot" class="on">Orbit</button><button id="bPn" class="on">Panel</button><button id="bFs">Fullscreen</button>
    <button id="bDl">Download .arrow</button>
    <label id="qsl">qumodes <b id="val_qubits">1200</b><input type="range" id="sld_qubits" min="3" max="1200" value="1200" oninput="updateControls()"></label>
  </div>
  <div id="prog"><u></u></div>
</div>

<script>
const $ = i => document.getElementById(i);
const laserColors = [0x00ff66, 0xff0055, 0x00e1ff];
const LRGB = laserColors.map(c => [(c >> 16 & 255) / 255, (c >> 8 & 255) / 255, (c & 255) / 255]);
const FIXED_THERMAL_NOISE = 100.0, FIXED_BIT_FLIP = 100.0, DATASET_SAMPLE_SIZE = 120, MAXQ = 300, TL = 24;

/* ---------- cena ---------- */
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x03050d);
scene.fog = new THREE.FogExp2(0x03050d, 0.004);
const camera = new THREE.PerspectiveCamera(60, innerWidth / innerHeight, 0.1, 1200);
const START_POS = new THREE.Vector3(0, 95, 150), END_POS = new THREE.Vector3(0, 32, 58);
camera.position.copy(START_POS);
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
renderer.setSize(innerWidth, innerHeight);
$('canvas-container').appendChild(renderer.domElement);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
Object.assign(controls, { enableDamping: true, dampingFactor: 0.05, autoRotate: true, autoRotateSpeed: 0.55, maxDistance: 260, minDistance: 12 });

/* pos-processamento: bloom real (se os scripts carregarem) */
let composer = null, bloom = null, bloomOn = true;
if (THREE.EffectComposer && THREE.UnrealBloomPass) {
  composer = new THREE.EffectComposer(renderer);
  composer.addPass(new THREE.RenderPass(scene, camera));
  bloom = new THREE.UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 1.05, 0.65, 0.04);
  composer.addPass(bloom);
} else { $('bBl').style.display = 'none'; }

/* ceu procedural */
const sky = new THREE.Mesh(new THREE.SphereGeometry(600, 32, 16), new THREE.ShaderMaterial({
  side: THREE.BackSide, depthWrite: false, fog: false, uniforms: { uT: { value: 0 } },
  vertexShader: `varying vec3 vD; void main(){ vD = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
  fragmentShader: `varying vec3 vD; uniform float uT;
    float h3(vec3 p){ p = fract(p * .3183099 + .1); p *= 17.; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
    float n3(vec3 x){ vec3 i = floor(x), f = fract(x); f = f*f*(3.-2.*f);
      return mix(mix(mix(h3(i),h3(i+vec3(1,0,0)),f.x),mix(h3(i+vec3(0,1,0)),h3(i+vec3(1,1,0)),f.x),f.y),
                 mix(mix(h3(i+vec3(0,0,1)),h3(i+vec3(1,0,1)),f.x),mix(h3(i+vec3(0,1,1)),h3(i+vec3(1,1,1)),f.x),f.y), f.z); }
    void main(){ vec3 d = normalize(vD); float a = n3(d*2.5 + uT*.01), b = n3(d*5. - uT*.015);
      vec3 col = vec3(.012,.02,.05) + vec3(0.,.12,.26)*pow(a,3.)*1.6 + vec3(.22,0.,.3)*pow(b,3.)*1.2;
      gl_FragColor = vec4(col, 1.); }`
}));
scene.add(sky);

const starGeo = new THREE.BufferGeometry(), sp = new Float32Array(2600 * 3);
for (let i = 0; i < 2600; i++) { const u = Math.random() * 2 - 1, p = Math.random() * 6.2832, s = Math.sqrt(1 - u * u), R = 300 + Math.random() * 200;
  sp[i * 3] = R * s * Math.cos(p); sp[i * 3 + 1] = R * u; sp[i * 3 + 2] = R * s * Math.sin(p); }
starGeo.setAttribute('position', new THREE.BufferAttribute(sp, 3));
scene.add(new THREE.Points(starGeo, new THREE.PointsMaterial({ color: 0xbfe0ff, size: 1.3, sizeAttenuation: false, transparent: true, opacity: .8, fog: false })));

/* toro: malha de arame (flash vermelho do bit-flip) + casca shader com faixas varrendo */
const torusGeo = new THREE.TorusGeometry(21.0, 2.5, 16, 100);
const baseTorusColor = new THREE.Color(0x004466), redFlashColor = new THREE.Color(0xff0000);
const torusMat = new THREE.MeshBasicMaterial({ color: baseTorusColor, wireframe: true, transparent: true, opacity: .25, blending: THREE.AdditiveBlending, depthWrite: false });
const torusMesh = new THREE.Mesh(torusGeo, torusMat); torusMesh.rotation.x = Math.PI / 2; scene.add(torusMesh);
const shellMat = new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, uniforms: { uT: { value: 0 }, uF: { value: 0 } },
  vertexShader: `varying vec2 vUv; varying vec3 vN, vV; void main(){ vUv = uv; vec4 mv = modelViewMatrix * vec4(position, 1.0); vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }`,
  fragmentShader: `varying vec2 vUv; varying vec3 vN, vV; uniform float uT, uF;
    void main(){ float fr = pow(1. - abs(dot(normalize(vN), normalize(vV))), 2.2); float bands = .5 + .5 * sin(vUv.x * 150.8 + uT * 2.);
      float scan = smoothstep(.9, 1., sin(vUv.x * 12.566 - uT * 1.5)); vec3 c = mix(vec3(0., .55, .9), vec3(1., .1, .15), uF);
      float a = fr * (.3 + .45 * bands) + scan * .35; gl_FragColor = vec4(c * a * 1.5, a * .7); }`
});
const shell = new THREE.Mesh(torusGeo, shellMat); shell.rotation.x = Math.PI / 2; shell.scale.setScalar(1.002); scene.add(shell);

/* nucleo simbiotico de IA no centro */
const core = new THREE.Mesh(new THREE.IcosahedronGeometry(3.2, 1), new THREE.MeshBasicMaterial({ color: 0x5dffb0, wireframe: true, transparent: true, opacity: .6, blending: THREE.AdditiveBlending }));
const coreGlow = new THREE.Mesh(new THREE.IcosahedronGeometry(1.5, 2), new THREE.MeshBasicMaterial({ color: 0xffffff }));
scene.add(core, coreGlow);

/* qumodes: um unico Points com shader de brilho */
const qGeo = new THREE.BufferGeometry();
const qPos = new Float32Array(MAXQ * 3), qCol = new Float32Array(MAXQ * 3), qPh = new Float32Array(MAXQ);
for (let i = 0; i < MAXQ; i++) { const c = LRGB[i % 3]; qCol.set(c, i * 3); qPh[i] = Math.random() * 6.28; }
qGeo.setAttribute('position', new THREE.BufferAttribute(qPos, 3).setUsage(THREE.DynamicDrawUsage));
qGeo.setAttribute('color', new THREE.BufferAttribute(qCol, 3)); qGeo.setAttribute('aPh', new THREE.BufferAttribute(qPh, 1));
const qMat = new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, uniforms: { uT: { value: 0 }, uS: { value: 600 } },
  vertexShader: `attribute vec3 color; attribute float aPh; uniform float uT, uS; varying vec3 vC;
    void main(){ vC = color; vec4 mv = modelViewMatrix * vec4(position, 1.0); float sz = 2.4 + .8 * sin(uT * 3. + aPh);
      gl_PointSize = sz * uS / -mv.z; gl_Position = projectionMatrix * mv; }`,
  fragmentShader: `varying vec3 vC; void main(){ float r = length(gl_PointCoord - .5) * 2.; if (r > 1.) discard; float g = pow(1. - r, 2.);
    gl_FragColor = vec4(vC * (.5 + g * 1.5), g); }`
});
const qPoints = new THREE.Points(qGeo, qMat); qPoints.frustumCulled = false; scene.add(qPoints);

/* trilhas: um unico LineSegments com historico circular */
const hist = new Float32Array(MAXQ * TL * 3), tPos = new Float32Array(MAXQ * (TL - 1) * 6), tCol = new Float32Array(MAXQ * (TL - 1) * 6);
const tGeo = new THREE.BufferGeometry();
tGeo.setAttribute('position', new THREE.BufferAttribute(tPos, 3).setUsage(THREE.DynamicDrawUsage));
tGeo.setAttribute('color', new THREE.BufferAttribute(tCol, 3).setUsage(THREE.DynamicDrawUsage));
tGeo.setDrawRange(0, 0);
const trailLines = new THREE.LineSegments(tGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
trailLines.frustumCulled = false; scene.add(trailLines);
let head = 0, filled = 0, count = 0, trailsOn = true;

function updateQumodeCount(n) {
  count = Math.min(n, MAXQ); qGeo.setDrawRange(0, count); filled = 0;
}
updateQumodeCount(1200);

function pushFrame(qs) {
  head = (head + 1) % TL; filled = Math.min(TL, filled + 1);
  const n = Math.min(qs.length, count);
  for (let i = 0; i < n; i++) {
    const q = qs[i], o = (head * MAXQ + i) * 3;
    hist[o] = q.x; hist[o + 1] = q.z; hist[o + 2] = q.y;           /* mesmo mapeamento do original: (x, z, y) */
    qPos[i * 3] = q.x; qPos[i * 3 + 1] = q.z; qPos[i * 3 + 2] = q.y;
  }
  qGeo.attributes.position.needsUpdate = true;
  let v = 0;
  if (trailsOn) {
    for (let i = 0; i < n; i++) {
      const c = LRGB[i % 3];
      for (let k = 0; k < filled - 1; k++) {
        const a = ((head - k + TL) % TL * MAXQ + i) * 3, b = ((head - k - 1 + TL) % TL * MAXQ + i) * 3, f = Math.pow(1 - k / TL, 1.6), g = f * (1 - 1 / TL);
        tPos[v] = hist[a]; tPos[v + 1] = hist[a + 1]; tPos[v + 2] = hist[a + 2]; tCol[v] = c[0] * f; tCol[v + 1] = c[1] * f; tCol[v + 2] = c[2] * f;
        tPos[v + 3] = hist[b]; tPos[v + 4] = hist[b + 1]; tPos[v + 5] = hist[b + 2]; tCol[v + 3] = c[0] * g; tCol[v + 4] = c[1] * g; tCol[v + 5] = c[2] * g;
        v += 6;
      }
    }
  }
  tGeo.setDrawRange(0, v / 3); tGeo.attributes.position.needsUpdate = true; tGeo.attributes.color.needsUpdate = true;
}

/* ondas de pulso ao clicar */
const pulses = [];
let downXY = null;
renderer.domElement.addEventListener('pointerdown', e => { downXY = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener('pointerup', e => {
  if (!downXY || Math.hypot(e.clientX - downXY[0], e.clientY - downXY[1]) > 5) return;
  const m = new THREE.Mesh(new THREE.TorusGeometry(21, .18, 8, 128), new THREE.MeshBasicMaterial({ color: 0x19e3ff, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
  m.rotation.x = Math.PI / 2; scene.add(m); pulses.push({ m, t0: performance.now() / 1000 });
});

/* ---------- HUD: analisadores com sparkline ---------- */
const AN = [['noether_charge', 4, '', 'b'], ['er_epr_correlation', 4, '', 'b'], ['shannon_entropy', 6, '', 'b'], ['einstein_gravitational_tensor', 6, '', 'b'],
  ['novel_plasma_iter_cern', 4, '', 'b'], ['von_neumann_entropy', 4, '', 'o'], ['bell_chsh', 6, '', 'o'], ['phase_decoherence', 4, '', 'o'],
  ['action_density', 4, '', 'c'], ['vr_hilbert_reversion', 6, '%', 'r']];
const COL = { b: '#7aa8ff', o: '#ffb347', c: '#5dffb0', r: '#ff3355' };
const anEl = {}, SPK = 90;
AN.forEach(([k, d, suf, c]) => {
  const row = document.createElement('div'); row.className = 'an';
  row.innerHTML = `<i>${k}</i><canvas width="200" height="48"></canvas><b>-</b>`;
  $('ans').appendChild(row); anEl[k] = { v: row.querySelector('b'), cv: row.querySelector('canvas'), h: [] };
});
function spark(e, val, color) {
  const h = e.h; h.push(val); if (h.length > SPK) h.shift();
  const c = e.cv.getContext('2d'), w = 200, ht = 48; c.clearRect(0, 0, w, ht);
  let mn = Math.min(...h), mx = Math.max(...h); if (mx === mn) { mn -= 1; mx += 1; }
  c.strokeStyle = color; c.lineWidth = 2; c.shadowColor = color; c.shadowBlur = 8; c.beginPath();
  h.forEach((y, i) => { const px = i / (SPK - 1) * w, py = ht - 4 - (y - mn) / (mx - mn) * (ht - 8); i ? c.lineTo(px, py) : c.moveTo(px, py); });
  c.stroke();
}
const HEX = '0123456789abcdef'; let hashT = '', hashK = 999;
function scramble() {
  if (hashK >= hashT.length) return;
  hashK += 24; let s = hashT.slice(0, hashK); while (s.length < hashT.length) s += HEX[(Math.random() * 16) | 0];
  $('hash').textContent = hashK >= hashT.length ? hashT : s;
}

/* ---------- WebSocket (protocolo original) ---------- */
let ws = null, paused = false, introT = 0, started = false, lastValid = null;
const datasetBuffer = [];
function updateControls() {
  const qVal = $('sld_qubits').value; $('val_qubits').innerText = qVal; updateQumodeCount(parseInt(qVal));
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ n_qumodes: parseInt(qVal) }));
}
function setStatus(t, c) { const s = $('status'); s.textContent = t; s.style.color = c; }
function startEmulation() {
  if (ws !== null) return;
  started = true; START_POS.copy(camera.position); $('boot').classList.add('off'); setStatus('CONNECTING...', '#5dffb0');
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(`${proto}//${location.host}/ws/stream`);
  ws.onopen = () => updateControls();
  ws.onclose = () => { ws = null; setStatus('DISCONNECTED - press Enter to reconnect', '#ff3355'); };
  ws.onmessage = ev => { if (!paused) onData(JSON.parse(ev.data)); };
}
function onData(data) {
  $('h_csv_name').innerText = `${data.csv_name} (${data.total_frames})`;
  const pill = $('chainpill'), okc = data.chain_valid;
  const changed = lastValid !== okc; lastValid = okc;
  $('h_chain_status').innerText = okc ? 'VERIFIED OK' : 'BROKEN'; pill.className = 'glass ' + (okc ? 'ok' : 'fail');
  if (changed) { void pill.offsetWidth; pill.classList.add('pop'); }
  document.body.classList.toggle('bad', !okc || !data.frame_valid);

  $('h_frame').innerText = data.frame; $('h_rdtsc').innerText = data.rdtsc_cycles; $('h_rdtsc_avg').innerText = data.rdtsc_avg.toFixed(2);
  $('h_ts').innerText = data.timestamp_ns; $('h_flips').innerText = data.bit_flips_count;
  $('h_frame_valid').innerText = data.frame_valid ? 'VALID' : 'INVALID'; $('h_frame_valid').className = data.frame_valid ? 'hl' : 'red';
  $('h_coherence').innerText = (data.coherence_avg * 100).toFixed(8) + '%'; $('h_min').innerText = (data.coherence_min * 100).toFixed(8) + '%';
  $('h_fluxo').innerText = data.quantum_stream.toFixed(8);
  if (data.sha512_chained !== hashT) { hashT = data.sha512_chained; hashK = 40; }
  $('prog').firstElementChild.style.width = (data.total_frames ? data.frame / data.total_frames * 100 : 0) + '%';

  const a = data.analysers;
  AN.forEach(([k, d, suf, c]) => { const e = anEl[k]; e.v.innerText = a[k].toFixed(d) + suf; spark(e, a[k], COL[c]); });
  $('an_bell_big').innerText = a.bell_chsh.toFixed(6); $('an_vr_big').innerText = a.vr_hilbert_reversion.toFixed(6) + '%';

  if (datasetBuffer.length >= DATASET_SAMPLE_SIZE) datasetBuffer.shift();
  datasetBuffer.push({ frame: data.frame, rdtsc: data.rdtsc_cycles, coherence: data.coherence_avg, bell_chsh: a.bell_chsh, action_density: a.action_density, vr_hilbert: a.vr_hilbert_reversion });
  pushFrame(data.qumodes);
  setStatus('VALIDATING BAREMETAL STREAM (p=1.0)', '#ffcc33');
}

function downloadParquet() {
  if (datasetBuffer.length === 0) return alert('Please wait for validation stream to load data!');
  const Arrow = window.Arrow, sample = datasetBuffer.slice(-120);
  const table = Arrow.tableFromArrays({
    frame: Int32Array.from(sample.map(d => d.frame)), rdtsc_cycles: Float64Array.from(sample.map(d => d.rdtsc)),
    coherence_avg: Float64Array.from(sample.map(d => d.coherence)), bell_chsh: Float64Array.from(sample.map(d => d.bell_chsh)),
    action_density: Float64Array.from(sample.map(d => d.action_density)), vr_hilbert_reversion_pct: Float64Array.from(sample.map(d => d.vr_hilbert))
  });
  const blob = new Blob([Arrow.tableToIPC(table, 'file')], { type: 'application/octet-stream' });
  const url = URL.createObjectURL(blob), el = document.createElement('a');
  el.href = url; el.download = 'harpia_v21_validated_120frames.arrow'; el.click(); URL.revokeObjectURL(url);
}

/* ---------- controles ---------- */
let panelOpen = innerWidth > 900, pwCur = 0;
const setPause = p => { paused = p; $('bPause').textContent = p ? 'Resume' : 'Pause'; $('bPause').classList.toggle('on', p); };
const togglePanel = () => { panelOpen = !panelOpen; $('hud').classList.toggle('hide', !panelOpen); $('bPn').classList.toggle('on', panelOpen); };
const toggleTrails = () => { trailsOn = !trailsOn; $('bTr').classList.toggle('on', trailsOn); if (!trailsOn) tGeo.setDrawRange(0, 0); };
const toggleBloom = () => { bloomOn = !bloomOn; $('bBl').classList.toggle('on', bloomOn); };
const toggleOrbit = () => { controls.autoRotate = !controls.autoRotate; $('bRot').classList.toggle('on', controls.autoRotate); };
const fs = () => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
$('bPause').onclick = () => setPause(!paused); $('bTr').onclick = toggleTrails; $('bBl').onclick = toggleBloom; $('bRot').onclick = toggleOrbit;
$('bPn').onclick = togglePanel; $('bFs').onclick = fs; $('bDl').onclick = downloadParquet;
addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') return;
  if (e.code === 'Space') { e.preventDefault(); setPause(!paused); }
  else if (e.key === 'Enter') startEmulation();
  else if (/^t$/i.test(e.key)) toggleTrails(); else if (/^b$/i.test(e.key)) toggleBloom(); else if (/^r$/i.test(e.key)) toggleOrbit();
  else if (/^h$/i.test(e.key)) togglePanel(); else if (/^f$/i.test(e.key)) fs();
});
if (!panelOpen) $('hud').classList.add('hide');

/* ---------- loop ---------- */
const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(.1, clock.getDelta()), t = clock.elapsedTime;
  sky.material.uniforms.uT.value = t; shellMat.uniforms.uT.value = t; qMat.uniforms.uT.value = t;
  qMat.uniforms.uS.value = renderer.domElement.height / (2 * Math.tan(camera.fov * Math.PI / 360));

  /* 1. thermal noise fixo: rotacao continua do toro */
  torusMesh.rotation.z += FIXED_THERMAL_NOISE * 0.0005 * dt * 60; shell.rotation.z = torusMesh.rotation.z;
  /* 2. bit-flip noise fixo: pulso vermelho continuo (suave, sem strobe) */
  const fi = (.5 + .5 * Math.sin(t * 3.2)) * (FIXED_BIT_FLIP / 100);
  torusMat.color.copy(baseTorusColor).lerp(redFlashColor, fi * .85); torusMat.opacity = .25 + fi * .45; shellMat.uniforms.uF.value = fi * .8;

  core.rotation.y += dt * .8; core.rotation.x += dt * .5; const cs = 1 + .08 * Math.sin(t * 2.2); core.scale.setScalar(cs); coreGlow.scale.setScalar(cs * (.8 + .2 * Math.sin(t * 4)));

  for (let i = pulses.length - 1; i >= 0; i--) {
    const p = pulses[i], age = performance.now() / 1000 - p.t0;
    if (age > 1.5) { scene.remove(p.m); p.m.geometry.dispose(); p.m.material.dispose(); pulses.splice(i, 1); continue; }
    p.m.scale.setScalar(1 + age * .55); p.m.material.opacity = (1 - age / 1.5) * .9;
  }

  pwCur += ((panelOpen && innerWidth > 900 ? 424 : 0) - pwCur) * Math.min(1, dt * 8);
  document.documentElement.style.setProperty('--pw', pwCur + 'px');
  camera.setViewOffset(innerWidth, innerHeight, pwCur / 2, 0, innerWidth, innerHeight);   /* centra a cena na area livre */

  if (started && introT < 1) {                                                          /* voo de entrada da camera */
    introT = Math.min(1, introT + dt / 2.8); const e = 1 - Math.pow(1 - introT, 3);
    controls.enabled = introT >= 1; if (introT < 1) camera.position.lerpVectors(START_POS, END_POS, e);
  }
  controls.update(); scramble();
  (composer && bloomOn) ? composer.render() : renderer.render(scene, camera);
}
animate();

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight); if (composer) composer.setSize(innerWidth, innerHeight);
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    import uvicorn
    print(f"🚀 Starting Harpia V21 Standalone Validator on Port 1984 ({CSV_TARGET})...")
    uvicorn.run(app, host="0.0.0.0", port=1984)
