"""Lista a API (sem gastar GPU) de Spaces de vídeo candidatos no Hugging Face."""
import os, sys, traceback
from gradio_client import Client
tok = os.environ.get("HF_TOKEN", "").strip()
for sp in sys.argv[1:]:
    print("\n==========", sp, flush=True)
    try:
        c = Client(sp, hf_token=tok, verbose=False)
        print(c.view_api(print_info=False, return_format="str"), flush=True)
    except Exception as e:
        print("ERRO:", repr(e)[:300], flush=True)
