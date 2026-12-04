# Gerado automaticamente pelo workflow "Gerar takes (LTX)". Roda no Kaggle (GPU grátis).
import json, os, subprocess, sys, time, traceback
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers", "transformers", "accelerate", "sentencepiece", "imageio", "imageio-ffmpeg"], check=True)
import torch
from diffusers import LTXPipeline
from diffusers.utils import export_to_video

LOTE = json.loads(r'''__LOTE__''')
SOMENTE = set(filter(None, "__SOMENTE__".split(",")))
OUT = "/kaggle/working"
W, H = int(LOTE.get("ltx_largura", 480)), int(LOTE.get("ltx_altura", 832))
FPS = 24
CKPT = "https://huggingface.co/Lightricks/LTX-Video/blob/main/ltxv-2b-0.9.6-distilled-04-25.safetensors"
print("GPU:", torch.cuda.get_device_name(0), flush=True)
dtype = torch.float16
pipe = LTXPipeline.from_single_file(CKPT, config="Lightricks/LTX-Video", torch_dtype=dtype)
pipe.vae.to(torch.float32)
pipe.enable_model_cpu_offload()
estilo = LOTE.get("estilo", "").strip()
neg = "worst quality, inconsistent motion, blurry, jittery, distorted, deformed, text, watermark, captions"
rel = {}
for take in LOTE["takes"]:
    tid = str(take["id"])
    if SOMENTE and tid not in SOMENTE:
        continue
    seg = float(take.get("ltx_duracao", 5))
    frames = int(round(seg * FPS / 8)) * 8 + 1
    t0 = time.time()
    try:
        g = torch.Generator("cuda").manual_seed(int(take.get("semente", 42)))
        video = pipe(prompt=(estilo + " " + take["prompt"]).strip(), negative_prompt=take.get("negativo", neg),
                     width=W, height=H, num_frames=frames, num_inference_steps=8, guidance_scale=1.0,
                     decode_timestep=0.05, decode_noise_scale=0.025, generator=g).frames[0]
        export_to_video(video, f"{OUT}/take-{tid}.mp4", fps=FPS)
        rel[tid] = {"status": "ok", "segundos": round(time.time() - t0), "quadros": frames}
    except Exception as e:
        traceback.print_exc()
        rel[tid] = {"status": "falhou", "erro": str(e)[:300]}
    print("Take", tid, rel[tid], flush=True)
    json.dump(rel, open(f"{OUT}/relatorio.json", "w"), indent=2)
