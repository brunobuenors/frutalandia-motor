"""Lista a API (sem gastar GPU) de Spaces de vídeo no Hugging Face. 'busca:termo' procura Spaces."""
import os, sys
from gradio_client import Client
from huggingface_hub import HfApi
tok = os.environ.get("HF_TOKEN", "").strip()
for sp in sys.argv[1:]:
    if sp.startswith("busca:"):
        print("\n##### busca", sp[6:])
        for s in HfApi(token=tok).list_spaces(search=sp[6:], sort="likes", limit=15, full=True):
            hw = getattr(s, "runtime", None)
            print(s.id, "| likes", s.likes, "|", (hw.stage if hw else ""), (hw.hardware if hw else ""))
        continue
    print("\n==========", sp, flush=True)
    try:
        print(Client(sp, token=tok).view_api(print_info=False, return_format="str"), flush=True)
    except Exception as e:
        print("ERRO:", repr(e)[:300], flush=True)
