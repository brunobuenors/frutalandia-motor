"""Gera uma cena com o Wan 2.2 (imagem -> vídeo) num Space ZeroGPU do Hugging Face, usando a cota da conta."""
import os, shutil, sys, time, json
from gradio_client import Client, handle_file
img, prompt, saida = sys.argv[1], sys.argv[2], sys.argv[3]
dur = float(os.environ.get("DURACAO", "5"))
t0 = time.time()
c = Client("zerogpu-aoti/wan2-2-fp8da-aoti-faster", token=os.environ["HF_TOKEN"].strip())
try:
    video, seed = c.predict(handle_file(img), prompt, 6,
        "worst quality, blurry, distorted, deformed, extra limbs, text, watermark, static",
        dur, 1, 1, 42, False, api_name="/generate_video")
except Exception as e:
    print("FALHOU:", repr(e)[:500]); sys.exit(1)
path = video["video"] if isinstance(video, dict) else video
os.makedirs(os.path.dirname(saida), exist_ok=True)
shutil.copy(path, saida)
print(json.dumps({"ok": True, "segundos": round(time.time() - t0), "arquivo": saida}))
