#!/usr/bin/env python3
"""Gera os takes de um lote (producao/<pasta>/takes.json) usando o Agnes Video Generator
rodando localmente no runner do GitHub Actions. Cada take pronto é salvo em
saidas/<episodio>/<id>.mp4 e enviado ao repositório na hora, para nada se perder."""
import json, os, subprocess, sys, time
from pathlib import Path
import requests

SERVER = os.environ.get("AGNES_URL", "http://127.0.0.1:8765")
ROOT = Path(__file__).resolve().parent.parent
TIMEOUT_TAKE = int(os.environ.get("TIMEOUT_TAKE_MIN", "120")) * 60


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def esperar_servidor():
    for _ in range(90):
        try:
            if requests.get(f"{SERVER}/api/tasks", timeout=5).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(2)
    sys.exit("Servidor Agnes não subiu. Veja o arquivo server.log nos artefatos da execução.")


def git_salvar(paths, msg):
    """Salva arquivos no repositório sem depender de rebase: a cada tentativa, pega a
    versão mais nova do main, recoloca os arquivos e envia. Vários lotes podem rodar juntos."""
    conteudos = {Path(p): Path(p).read_bytes() for p in paths}
    for tentativa in range(8):
        subprocess.run(["git", "fetch", "-q", "origin", "main"], cwd=ROOT)
        subprocess.run(["git", "reset", "-q", "--hard", "origin/main"], cwd=ROOT)
        for p, b in conteudos.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
        subprocess.run(["git", "add", *map(str, conteudos)], cwd=ROOT, check=True)
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode == 0:
            return
        subprocess.run(["git", "commit", "-q", "-m", msg], cwd=ROOT, check=True)
        if subprocess.run(["git", "push", "-q", "origin", "HEAD:main"], cwd=ROOT).returncode == 0:
            return
        time.sleep(5 + tentativa * 5)
    ramo = f"saidas-{os.environ.get('GITHUB_RUN_ID', int(time.time()))}"
    subprocess.run(["git", "push", "-q", "origin", f"HEAD:refs/heads/{ramo}"], cwd=ROOT)
    log(f"AVISO: main ocupado; arquivos salvos no ramo {ramo}.")


def enviar(take, lote_dir):
    modo = take.get("modo", "t2v")
    data = {"prompt": take["prompt"], "mode": modo, "duration": str(take.get("duracao", 12)),
            "video_width": str(take.get("largura", 720)), "video_height": str(take.get("altura", 1280))}
    if take.get("negativo"):
        data["negative_prompt"] = take["negativo"]
    files, abertos = [], []

    def anexar(campo, caminho):
        p = (ROOT / caminho)
        if not p.exists():
            sys.exit(f"Take {take['id']}: imagem não encontrada: {caminho}")
        fh = open(p, "rb"); abertos.append(fh)
        files.append((campo, (p.name, fh, "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png")))

    if modo == "keyframes":
        anexar("first_frame_image", take["primeiro_quadro"])
        if take.get("ultimo_quadro"):
            anexar("last_frame_image", take["ultimo_quadro"])
    for ref in take.get("referencias", []):
        anexar("reference_images", ref)
    try:
        r = requests.post(f"{SERVER}/api/tasks/simple", data=data, files=files or None, timeout=120)
    finally:
        for fh in abertos:
            fh.close()
    if not r.ok:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()["task_id"]


def main():
    lote = ROOT / sys.argv[1]
    cfg = json.loads(lote.read_text(encoding="utf-8"))
    estilo = cfg.get("estilo", "").strip()
    ep = cfg["episodio"]
    so = set(filter(None, (os.environ.get("SOMENTE") or "").replace(" ", "").split(",")))
    saida = ROOT / "saidas" / ep
    saida.mkdir(parents=True, exist_ok=True)
    relatorio_path = saida / "relatorio.json"
    relatorio = {}

    esperar_servidor()
    fila = []
    for take in cfg["takes"]:
        tid = str(take["id"])
        if so and tid not in so:
            continue
        destino = saida / f"take-{tid}.mp4"
        if destino.exists() and not take.get("refazer") and not so:
            log(f"Take {tid}: já existe, pulando.")
            continue
        take = dict(take, prompt=(estilo + " " + take["prompt"]).strip())
        fila.append((tid, take, destino))

    # Um take por vez: a fila gratuita da Agnes recusa vários pedidos simultâneos.
    for tid, take, destino in fila:
        task = enviar(take, lote.parent)
        log(f"Take {tid}: enviado (tarefa {task}).")
        pendentes = {tid: (task, destino, time.time())}
        acompanhar(pendentes, ep, relatorio, relatorio_path)
    falhas = [k for k, v in relatorio.items() if v.get("status") != "ok"]
    log("Concluído." + (f" Falharam: {', '.join(falhas)}" if falhas else ""))


def acompanhar(pendentes, ep, relatorio, relatorio_path):
    while pendentes:
        time.sleep(30)
        for tid, (task, destino, t0) in list(pendentes.items()):
            try:
                st = requests.get(f"{SERVER}/api/tasks/{task}", timeout=30).json()
            except requests.RequestException as e:
                log(f"Take {tid}: erro ao consultar ({e})."); continue
            status, msg = st.get("status"), st.get("current_message", "")
            if status == "completed":
                v = requests.get(f"{SERVER}/api/video/{task}", timeout=300)
                v.raise_for_status()
                destino.write_bytes(v.content)
                relatorio[tid] = {"status": "ok", "tarefa": task, "quando": time.strftime("%Y-%m-%d %H:%M")}
                info = destino.with_suffix(".json"); info.write_text(json.dumps(relatorio[tid], ensure_ascii=False, indent=2))
                git_salvar([destino, info], f"{ep}: take {tid} gerado")
                log(f"Take {tid}: PRONTO ({len(v.content)//1024} KB).")
                del pendentes[tid]
            elif status in ("failed", "error", "stopped") or time.time() - t0 > TIMEOUT_TAKE:
                relatorio[tid] = {"status": "falhou", "tarefa": task, "mensagem": msg or status}
                info = destino.with_suffix(".json"); info.write_text(json.dumps(relatorio[tid], ensure_ascii=False, indent=2))
                git_salvar([info], f"{ep}: take {tid} falhou")
                log(f"Take {tid}: FALHOU ({msg or status}).")
                del pendentes[tid]
            else:
                log(f"Take {tid}: {status} - {msg[:120]}")


if __name__ == "__main__":
    main()
