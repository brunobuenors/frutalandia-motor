"""Monta um script único para o Kaggle: grava o lote e as imagens de referência (embutidas em base64,
o notebook é privado), instala o Wan2GP, baixa o LTX-2.3 MSR e gera os takes sem interface."""
import base64, json, os, sys
from pathlib import Path
lote_path, somente, dest = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
dest.mkdir(parents=True, exist_ok=True)
aqui = Path(__file__).parent
lote = json.loads(lote_path.read_text(encoding="utf-8"))
imgs = {}
for t in lote["takes"]:
    for r in t["refs"]:
        imgs[r] = base64.b64encode((lote_path.parent / "refs" / r).read_bytes()).decode()
partes = [(aqui / p).read_text(encoding="utf-8") for p in ("parte1_instalar.py", "parte2_modelos.py", "parte3_gerar.py")]
cab = f'''import os, json, base64, subprocess, sys
os.chdir("/kaggle/working")
os.environ["SOMENTE"] = {somente.replace(" ", "")!r}
json.dump(json.loads({json.dumps(json.dumps(lote, ensure_ascii=False))}), open("/kaggle/working/_lote.json", "w"))
os.makedirs("/kaggle/working/_refs", exist_ok=True)
for _n, _b in json.loads({json.dumps(json.dumps(imgs))}).items():
    open(os.path.join("/kaggle/working/_refs", _n), "wb").write(base64.b64decode(_b))
'''
def b64(t):
    return base64.b64encode(t.encode("utf-8")).decode()
def bloco(codigo, i):
    return f"\n# ===== parte {i} =====\nexec(compile(base64.b64decode('{b64(codigo)}').decode('utf-8'), 'parte{i}', 'exec'), globals())\n"
fim = '''
import shutil
shutil.rmtree("/kaggle/working/Wan2GP", ignore_errors=True)
for _x in os.listdir("/kaggle/working"):
    if _x not in ("resultado",):
        _p = os.path.join("/kaggle/working", _x)
        shutil.rmtree(_p, ignore_errors=True) if os.path.isdir(_p) else os.remove(_p)
'''
rodar3 = f'''
os.chdir("/kaggle/working")
open("/kaggle/working/parte3.py", "w", encoding="utf-8").write(base64.b64decode('{b64(partes[2])}').decode('utf-8'))
_r = subprocess.run([sys.executable, "-u", "/kaggle/working/parte3.py"])
print("parte3 terminou com código", _r.returncode, flush=True)
'''
codigo = cab + bloco(partes[0], 1) + bloco(partes[1], 2) + rodar3 + fim
(dest / "ltxref.py").write_text(codigo, encoding="utf-8")
meta = {"id": f"{os.environ['KAGGLE_USERNAME']}/frutalandia-ltx-ref", "title": "frutalandia-ltx-ref", "code_file": "ltxref.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
(dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("script:", len(codigo) // 1024, "KB")
