import json, os, sys
from pathlib import Path
lote, somente, dest = sys.argv[1], sys.argv[2], Path(sys.argv[3])
dest.mkdir(parents=True, exist_ok=True)
tpl = (Path(__file__).parent / "kernel_template.py").read_text(encoding="utf-8")
dados = json.loads(Path(lote).read_text(encoding="utf-8"))
codigo = tpl.replace("__LOTE__", json.dumps(dados, ensure_ascii=False)).replace("__SOMENTE__", somente.replace(" ", ""))
(dest / "ltx.py").write_text(codigo, encoding="utf-8")
user = os.environ["KAGGLE_USERNAME"]
meta = {"id": f"{user}/frutalandia-ltx", "title": "frutalandia-ltx", "code_file": "ltx.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
(dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
