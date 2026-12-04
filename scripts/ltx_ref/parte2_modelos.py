import os
os.environ['HF_HOME'] = '/kaggle/tmp/hf_home'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

from huggingface_hub import hf_hub_download

REPO = 'Abiray/LTX-2.3-22B-DISTILLED-1.1-GGUF'
COMPANION_REPO = 'DeepBeepMeep/LTX-2'
MODEL_DIR = 'Wan2GP/models'
TMP_DIR = '/kaggle/tmp/models'
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(TMP_DIR, exist_ok=True)

# Q3_K_M: 14.7 GB, best fit for T4
TRANSFORMER_FILE = 'LTX-2.3-22B-distilled-1.1-Q3_K_M.gguf'
TRANSFORMER_RENAMED = 'ltx-2.3-22b-distilled-1.1-Q3_K_M.gguf'

# Download transformer directly to internal storage (/kaggle/working) to save temp disk space
dest = os.path.join(MODEL_DIR, TRANSFORMER_RENAMED)
if os.path.exists(dest):
    print(f'  ✓ Already exists: {TRANSFORMER_RENAMED}')
else:
    print(f'Downloading {TRANSFORMER_FILE} to {MODEL_DIR} (internal storage)...')
    hf_hub_download(repo_id=REPO, filename=TRANSFORMER_FILE, local_dir=MODEL_DIR, local_dir_use_symlinks=False)
    # Rename it to match the expected name
    actual = os.path.join(MODEL_DIR, TRANSFORMER_FILE)
    if os.path.exists(actual) and actual != dest:
        os.rename(actual, dest)
    print(f'  ✓ {TRANSFORMER_RENAMED} (downloaded directly)')

# Companion large files from DeepBeepMeep - Download to /kaggle/tmp and symlink
LARGE_FILES_COMPANION = [
    'ltx-2.3-22b_embeddings_connector.safetensors',                   # 4.0 GB
    'ltx-2.3-22b_text_embedding_projection.safetensors',              # 2.3 GB
    'ltx-2.3-22b_vae.safetensors',                                    # 1.5 GB
]

for f in LARGE_FILES_COMPANION:
    dest = os.path.join(MODEL_DIR, f)
    if os.path.exists(dest):
        print(f'  ✓ Already exists: {f}')
        continue
    print(f'Downloading {f} → /kaggle/tmp ...')
    hf_hub_download(repo_id=COMPANION_REPO, filename=f, local_dir=TMP_DIR, local_dir_use_symlinks=False)
    actual = os.path.join(TMP_DIR, f)
    os.symlink(actual, dest)
    print(f'  ✓ {f} (symlinked)')

# Download and Symlink the MSR LoRA
os.makedirs(os.path.join(MODEL_DIR, "loras", "ltx2"), exist_ok=True)
dest_lora = os.path.join(MODEL_DIR, "loras", "ltx2", "LTX-2.3-Licon-MSR-V1.safetensors")
if os.path.exists(dest_lora):
    print('  ✓ Already exists: LTX-2.3-Licon-MSR-V1.safetensors')
else:
    print('Downloading LTX-2.3-Licon-MSR-V1.safetensors → /kaggle/tmp ...')
    hf_hub_download(repo_id=COMPANION_REPO, filename="loras/LTX-2.3-Licon-MSR-V1.safetensors", local_dir=TMP_DIR, local_dir_use_symlinks=False)
    actual_lora = os.path.join(TMP_DIR, "loras", "LTX-2.3-Licon-MSR-V1.safetensors")
    os.symlink(actual_lora, dest_lora)
    print('  ✓ LTX-2.3-Licon-MSR-V1.safetensors (symlinked)')

# Small files - Download to /kaggle/tmp and symlink
SMALL_FILES = [
    'ltx-2.3-22b_audio_vae.safetensors',                 # 107 MB
    'ltx-2.3-22b_vocoder.safetensors',                   # 258 MB
    'ltx-2.3-spatial-upscaler-x2-1.1.safetensors',       # 996 MB
]

for f in SMALL_FILES:
    dest = os.path.join(MODEL_DIR, f)
    if os.path.exists(dest):
        print(f'  ✓ Already exists: {f}')
        continue
    print(f'Downloading {f} → /kaggle/tmp ...')
    hf_hub_download(repo_id=COMPANION_REPO, filename=f, local_dir=TMP_DIR, local_dir_use_symlinks=False)
    actual = os.path.join(TMP_DIR, f)
    os.symlink(actual, dest)
    print(f'  ✓ {f} (symlinked)')

# Gemma text encoder → /kaggle/tmp (symlinked)
GEMMA_FOLDER = 'gemma-3-12b-it-qat-q4_0-unquantized'
GEMMA_FILES = [
    'gemma-3-12b-it-qat-q4_0-unquantized_quanto_bf16_int8.safetensors',
    'added_tokens.json', 'chat_template.json', 'config_light.json',
    'generation_config.json', 'preprocessor_config.json', 'processor_config.json',
    'special_tokens_map.json', 'tokenizer.json', 'tokenizer.model', 'tokenizer_config.json',
]

gemma_dest = os.path.join(MODEL_DIR, GEMMA_FOLDER)
gemma_tmp = os.path.join(TMP_DIR, GEMMA_FOLDER)
if os.path.exists(gemma_dest):
    print(f'  ✓ Already exists: {GEMMA_FOLDER}/')
else:
    os.makedirs(gemma_tmp, exist_ok=True)
    for gf in GEMMA_FILES:
        tmp_file = os.path.join(gemma_tmp, gf)
        if os.path.exists(tmp_file): continue
        print(f'Downloading gemma/{gf} → /kaggle/tmp ...')
        hf_hub_download(repo_id=COMPANION_REPO, filename=f'{GEMMA_FOLDER}/{gf}', local_dir=TMP_DIR, local_dir_use_symlinks=False)
    os.symlink(gemma_tmp, gemma_dest)
    print(f'  ✓ {GEMMA_FOLDER}/ (symlinked)')

# Cleanup HF cache
import shutil
for d in [os.path.join(MODEL_DIR, '.cache'), os.path.join(TMP_DIR, '.cache'), '/kaggle/tmp/hf_home']:
    if os.path.exists(d):
        try:
            shutil.rmtree(d)
        except Exception:
            pass

os.system('df -h /kaggle/working /kaggle/tmp')
print('\n✅ All downloads complete!')