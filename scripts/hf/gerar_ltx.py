"""Gera uma cena COM SOM (LTX-2.3, imagem -> vídeo + áudio) no Space oficial da Lightricks, usando a cota da conta."""
import os, shutil, sys, time, json
from gradio_client import Client, handle_file
img, prompt, saida = sys.argv[1], sys.argv[2], sys.argv[3]
dur = float(os.environ.get("DURACAO", "4")); W = int(os.environ.get("LARGURA", "512")); H = int(os.environ.get("ALTURA", "896"))
t0 = time.time()
c = Client("Lightricks/LTX-2-3", token=os.environ["HF_TOKEN"].strip())
try:
    video, seed = c.predict(handle_file(img), prompt, dur, False, 42, False, H, W, api_name="/generate_video")
except Exception as e:
    print("FALHOU:", repr(e)[:500]); sys.exit(1)
path = video["video"] if isinstance(video, dict) else video
os.makedirs(os.path.dirname(saida), exist_ok=True)
shutil.copy(path, saida)
print(json.dumps({"ok": True, "segundos": round(time.time() - t0), "arquivo": saida}))
