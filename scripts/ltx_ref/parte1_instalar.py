import subprocess
try:
    subprocess.run(['nvidia-smi'], check=True)
    print('GPU Active!')
except Exception:
    print('WARNING: No GPU. Go to Settings → Accelerator → GPU T4 x2')

import os
import sys

REPO_DIR = 'Wan2GP'
WAN2GP_URL = 'https://github.com/DeepBeepMeep/Wan2GP.git'
WAN2GP_COMMIT = 'f025f33f34cc368bfa26ec9412adbbfc83c8ebb9'  # DeepBeepMeep/Wan2GP, 25 Sep 2026 (tested)

def _git(*args):
    return subprocess.run(['git', '-C', REPO_DIR, *args], check=True, capture_output=True, text=True).stdout.strip()

if not os.path.exists(os.path.join(REPO_DIR, '.git')):
    os.makedirs(REPO_DIR, exist_ok=True)
    _git('init', '-q')
    _git('remote', 'add', 'origin', WAN2GP_URL)
head = subprocess.run(['git', '-C', REPO_DIR, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
if head != WAN2GP_COMMIT:
    print(f'\n📥 Fetching Wan2GP @ {WAN2GP_COMMIT[:10]}...')
    _git('fetch', '-q', '--depth', '1', 'origin', WAN2GP_COMMIT)
    _git('checkout', '-q', '-f', 'FETCH_HEAD')
    print('✅ Wan2GP ready.')
else:
    _git('reset', '-q', '--hard')  # drop runtime patches from earlier runs; they are re-applied below
    print(f'\n📂 Wan2GP @ {WAN2GP_COMMIT[:10]} already present.')

# Kaggle's PyTorch is kept (no downgrade). Wan2GP's requirements pin an onnxruntime-gpu dev build
# that is not on PyPI (it makes the whole install fail part-way), so that line uses the released package.
print('📦 Installing Wan2GP requirements...')
with open(f'{REPO_DIR}/requirements.txt') as f:
    reqs = [('onnxruntime-gpu>=1.22.0' if line.startswith('onnxruntime-gpu==') and 'dev' in line else line.rstrip('\n'))
            for line in f]
with open('wan2gp_requirements.txt', 'w') as f:
    f.write('\n'.join(reqs) + '\n')
subprocess.run([sys.executable, '-m', 'pip', 'install', '--timeout', '120', '--retries', '5',
                '-q', '--no-warn-conflicts', '-r', 'wan2gp_requirements.txt'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--timeout', '120', '--retries', '5',
                '-q', '--no-warn-conflicts', 'gradio>=5.0.0', 'gguf', 'soundfile'], check=True)
print('✅ Dependencies installed.')

# --- Programmatic Patch for older ffmpeg compatibility ---
import os
import shutil

video_decode_path = 'Wan2GP/shared/utils/video_decode.py'
if os.path.exists(video_decode_path):
    print(f"Patching {video_decode_path} for older ffmpeg compatibility...")
    with open(video_decode_path, 'r') as f:
        content = f.read()
    
    target_str = 'cmd += ["-fps_mode", "passthrough", "-frames:v", str(requested_frames), "-f", "rawvideo", "-pix_fmt", out_pix_fmt, "pipe:1"]'
    replacement_str = """    # Dynamic check for -fps_mode vs -vsync support
    fps_mode_opt = "-fps_mode"
    try:
        import subprocess
        res = subprocess.run([ffmpeg_path, "-h"], capture_output=True, text=True, errors="ignore")
        if "fps_mode" not in res.stdout and "fps_mode" not in res.stderr:
            fps_mode_opt = "-vsync"
    except Exception:
        pass
    out_pix_fmt = "gbrpf32le" if hdr_linear else "rgb24"
    cmd += [fps_mode_opt, "passthrough", "-frames:v", str(requested_frames), "-f", "rawvideo", "-pix_fmt", out_pix_fmt, "pipe:1"]"""
    
    if target_str in content:
        content = content.replace(target_str, replacement_str)
        with open(video_decode_path, 'w') as f:
            f.write(content)
        print("Successfully patched video_decode.py!")
    else:
        print("Warning: target string not found in video_decode.py!")

plugin_path = 'Wan2GP/plugins/wan2gp-motion-designer/plugin.py'
if os.path.exists(plugin_path):
    print(f"Patching {plugin_path} for older ffmpeg compatibility...")
    with open(plugin_path, 'r') as f:
        content = f.read()
    
    target_plugin = '                    **{\n                        "vsync": "cfr",\n                        "fps_mode": "cfr",\n                        "fflags": "+genpts",\n                        "copyts": None,\n                    },'
    replacement_plugin = '                    **{\n                        "vsync": "cfr",\n                        "fflags": "+genpts",\n                        "copyts": None,\n                    },'
    
    if target_plugin in content:
        content = content.replace(target_plugin, replacement_plugin)
        with open(plugin_path, 'w') as f:
            f.write(content)
        print("Successfully patched plugin.py!")
    elif '"fps_mode": "cfr",' in content:
        content = content.replace('"fps_mode": "cfr",', '')
        with open(plugin_path, 'w') as f:
            f.write(content)
        print("Successfully removed fps_mode from plugin.py (fallback)!")
    else:
        print("Warning: target plugin string not found in plugin.py!")

# --- Programmatic Patches for MSR pipeline adjustments in Wan2GP ---
def apply_programmatic_patches():
    import os
    
    # 1. Patch ltx2.py
    ltx2_py_path = 'Wan2GP/models/ltx2/ltx2.py'
    if os.path.exists(ltx2_py_path):
        print(f"Patching {ltx2_py_path}...")
        with open(ltx2_py_path, 'r') as f:
            content = f.read()
        
        target_str = 'input_video_strength = max(0.0, min(1.0, input_video_strength))'
        replacement_str = 'input_video_strength = max(0.0, min(1.0, input_video_strength)) if input_video_strength is not None else 1.0'
        
        target_msr_str = 'video_conditioning.append((ref_video, 0, control_strength))'
        replacement_msr_str = 'video_conditioning.append((ref_video, -200, control_strength, True))'
        
        # Fallback to catch previously modified index
        target_msr_str_2 = 'video_conditioning.append((ref_video, int(frame_num), control_strength))'
        
        content = content.replace(target_str, replacement_str)
        content = content.replace(target_msr_str, replacement_msr_str)
        content = content.replace(target_msr_str_2, replacement_msr_str)
        
        with open(ltx2_py_path, 'w') as f:
            f.write(content)
        print("Successfully patched ltx2.py")
        
    # 2. Patch keyframe_cond.py
    keyframe_cond_path = 'Wan2GP/models/ltx2/ltx_core/conditioning/types/keyframe_cond.py'
    if os.path.exists(keyframe_cond_path):
        print(f"Patching {keyframe_cond_path}...")
        with open(keyframe_cond_path, 'r') as f:
            content = f.read()
        
        target_init = 'def __init__(self, keyframes: torch.Tensor, frame_idx: int, strength: float):'
        replacement_init = 'def __init__(self, keyframes: torch.Tensor, frame_idx: int, strength: float, keep_all_frames: bool = False):'
        
        target_init_body = '        self.strength = strength'
        replacement_init_body = '        self.strength = strength\n        self.keep_all_frames = keep_all_frames'
        
        target_prepend = '        if self.frame_idx < 0:\n            self.frame_idx  = - self.frame_idx \n            remove_prepend = True'
        replacement_prepend = '        if self.frame_idx < 0 and not getattr(self, "keep_all_frames", False):\n            self.frame_idx  = - self.frame_idx \n            remove_prepend = True'
        
        content = content.replace(target_init, replacement_init)
        content = content.replace(target_init_body, replacement_init_body)
        content = content.replace(target_prepend, replacement_prepend)
        
        with open(keyframe_cond_path, 'w') as f:
            f.write(content)
        print("Successfully patched keyframe_cond.py")

    # 3. Patch reference_video_cond.py
    ref_cond_path = 'Wan2GP/models/ltx2/ltx_core/conditioning/types/reference_video_cond.py'
    if os.path.exists(ref_cond_path):
        print(f"Patching {ref_cond_path}...")
        with open(ref_cond_path, 'r') as f:
            content = f.read()
            
        target_init = 'def __init__(self, latent: torch.Tensor, strength: float = 1.0, frame_idx: int = 0, downscale_factor: int = 1):'
        replacement_init = 'def __init__(self, latent: torch.Tensor, strength: float = 1.0, frame_idx: int = 0, downscale_factor: int = 1, keep_all_frames: bool = False):'
        
        target_init_body = '        self.downscale_factor = max(1, int(downscale_factor))'
        replacement_init_body = '        self.downscale_factor = max(1, int(downscale_factor))\n        self.keep_all_frames = keep_all_frames'
        
        target_prepend = '        remove_prepend = frame_idx < 0'
        replacement_prepend = '        remove_prepend = frame_idx < 0 and not getattr(self, "keep_all_frames", False)'
        
        content = content.replace(target_init, replacement_init)
        content = content.replace(target_init_body, replacement_init_body)
        content = content.replace(target_prepend, replacement_prepend)
        
        with open(ref_cond_path, 'w') as f:
            f.write(content)
        print("Successfully patched reference_video_cond.py")

    # 4. Patch helpers.py
    helpers_path = 'Wan2GP/models/ltx2/ltx_pipelines/utils/helpers.py'
    if os.path.exists(helpers_path):
        print(f"Patching {helpers_path}...")
        with open(helpers_path, 'r') as f:
            content = f.read()
            
        target_keyframe_loop = '''    for entry in video_conditioning:
        if len(entry) == 2:
            video_path, strength = entry
            frame_idx = 0
        elif len(entry) == 3:
            video_path, frame_idx, strength = entry
        else:
            raise ValueError("Video conditioning entries must be (video, strength) or (video, frame_idx, strength).")'''
            
        replacement_keyframe_loop = '''    for entry in video_conditioning:
        keep_all_frames = False
        if len(entry) == 2:
            video_path, strength = entry
            frame_idx = 0
        elif len(entry) == 3:
            video_path, frame_idx, strength = entry
        elif len(entry) == 4:
            video_path, frame_idx, strength, keep_all_frames = entry
        else:
            raise ValueError("Video conditioning entries must be (video, strength), (video, frame_idx, strength), or (video, frame_idx, strength, keep_all_frames).")'''
            
        target_inst1 = '''                VideoConditionByKeyframeIndex(
                        keyframes=encoded_video[:, :, split_latent:],
                        frame_idx=split_frame,
                        strength=strength,
                    )'''
        replacement_inst1 = '''                VideoConditionByKeyframeIndex(
                        keyframes=encoded_video[:, :, split_latent:],
                        frame_idx=split_frame,
                        strength=strength,
                        keep_all_frames=keep_all_frames,
                    )'''
                    
        target_inst2 = '''        cond = VideoConditionByKeyframeIndex(
            keyframes=encoded_video,
            frame_idx=frame_idx,
            strength=strength,
        )'''
        replacement_inst2 = '''        cond = VideoConditionByKeyframeIndex(
            keyframes=encoded_video,
            frame_idx=frame_idx,
            strength=strength,
            keep_all_frames=keep_all_frames,
        )'''
        
        target_ref_loop = '''    for entry in video_conditioning:
        if len(entry) == 2:
            video_path, strength = entry
            frame_idx = 0
        elif len(entry) == 3:
            video_path, frame_idx, strength = entry
        else:
            raise ValueError("Video conditioning entries must be (video, strength) or (video, frame_idx, strength).")'''
            
        replacement_ref_loop = '''    for entry in video_conditioning:
        keep_all_frames = False
        if len(entry) == 2:
            video_path, strength = entry
            frame_idx = 0
        elif len(entry) == 3:
            video_path, frame_idx, strength = entry
        elif len(entry) == 4:
            video_path, frame_idx, strength, keep_all_frames = entry
        else:
            raise ValueError("Video conditioning entries must be (video, strength), (video, frame_idx, strength), or (video, frame_idx, strength, keep_all_frames).")'''
            
        target_ref_inst = '''            VideoConditionByReferenceLatent(
                latent=encoded_video,
                frame_idx=frame_idx,
                strength=strength,
                downscale_factor=scale,
            )'''
        replacement_ref_inst = '''            VideoConditionByReferenceLatent(
                latent=encoded_video,
                frame_idx=frame_idx,
                strength=strength,
                downscale_factor=scale,
                keep_all_frames=keep_all_frames,
            )'''
            
        content = content.replace(target_keyframe_loop, replacement_keyframe_loop)
        content = content.replace(target_inst1, replacement_inst1)
        content = content.replace(target_inst2, replacement_inst2)
        content = content.replace(target_ref_loop, replacement_ref_loop)
        content = content.replace(target_ref_inst, replacement_ref_inst)
        
        with open(helpers_path, 'w') as f:
            f.write(content)
        print("Successfully patched helpers.py")

apply_programmatic_patches()

# --- LTX-2 runtime dtype / device patches (same set as the other LTX notebooks) ---
REPO_DIR = 'Wan2GP'
# Patch 2: Spatial Upsampler Dtype Auto-Alignment
upsampler_file = os.path.join(REPO_DIR, 'models/ltx2/ltx_core/model/upsampler/model.py')
if os.path.exists(upsampler_file):
    with open(upsampler_file, 'r') as f:
        ucontent = f.read()
    old_up = 'latent = upsampler(latent)'
    new_up = ('upsampler_dtype = next(upsampler.parameters()).dtype if any(True for _ in upsampler.parameters()) else torch.float16\n'
              '    if latent.dtype != upsampler_dtype:\n'
              '        latent = latent.to(upsampler_dtype)\n'
              '    latent = upsampler(latent)')
    if old_up in ucontent:
        ucontent = ucontent.replace(old_up, new_up)
    with open(upsampler_file, 'w') as f:
        f.write(ucontent)
    print('  ✓ Patched Wan2GP spatial upsampler auto-alignment')

# Patch 3: Video VAE Dtype Auto-Alignment
vae_file = os.path.join(REPO_DIR, 'models/ltx2/ltx_core/model/video_vae/video_vae.py')
if os.path.exists(vae_file):
    with open(vae_file, 'r') as f:
        vcontent = f.read()
    old_v = 'sample = self.conv_in(sample, causal=self.causal)'
    new_v = ('conv_param = next(self.conv_in.parameters(), None)\n'
             '        if conv_param is not None and sample.dtype != conv_param.dtype:\n'
             '            sample = sample.to(conv_param.dtype)\n'
             '        sample = self.conv_in(sample, causal=self.causal)')
    if old_v in vcontent:
        vcontent = vcontent.replace(old_v, new_v)
    old_enc = 'sample = self.conv_in(sample)'
    new_enc = ('enc_param = next(self.conv_in.parameters(), None)\n'
               '        if enc_param is not None and sample.dtype != enc_param.dtype:\n'
               '            sample = sample.to(enc_param.dtype)\n'
               '        sample = self.conv_in(sample)')
    if old_enc in vcontent:
        vcontent = vcontent.replace(old_enc, new_enc)
    with open(vae_file, 'w') as f:
        f.write(vcontent)
    print('  ✓ Patched Wan2GP video VAE auto-alignment')

# Patch 4: Audio VAE Dtype Auto-Alignment
audio_vae_file = os.path.join(REPO_DIR, 'models/ltx2/ltx_core/model/audio_vae/audio_vae.py')
if os.path.exists(audio_vae_file):
    with open(audio_vae_file, 'r') as f:
        acontent = f.read()
    old_a = 'decoded_audio = audio_decoder(latent)'
    new_a = ('decoder_param = next(audio_decoder.parameters(), None)\n'
             '    if decoder_param is not None and latent.dtype != decoder_param.dtype:\n'
             '        latent = latent.to(decoder_param.dtype)\n'
             '    decoded_audio = audio_decoder(latent)\n'
             '    vocoder_param = next(vocoder.parameters(), None)\n'
             '    if vocoder_param is not None and decoded_audio.dtype != vocoder_param.dtype:\n'
             '        decoded_audio = decoded_audio.to(vocoder_param.dtype)')
    if old_a in acontent:
        acontent = acontent.replace(old_a, new_a)
    with open(audio_vae_file, 'w') as f:
        f.write(acontent)
    print('  ✓ Patched Wan2GP audio VAE auto-alignment')

# Patch 5: Vocoder STFT & Filter Dtype Auto-Alignment
vocoder_file = os.path.join(REPO_DIR, 'models/ltx2/ltx_core/model/audio_vae/vocoder.py')
if os.path.exists(vocoder_file):
    with open(vocoder_file, 'r') as f:
        voc_content = f.read()
    old_stft = 'spec = F.conv1d(y, self.forward_basis, stride=self.hop_length, padding=0)'
    new_stft = ('forward_basis = self.forward_basis.to(dtype=y.dtype, device=y.device) if self.forward_basis.dtype != y.dtype else self.forward_basis\n'
                '        spec = F.conv1d(y, forward_basis, stride=self.hop_length, padding=0)')
    if old_stft in voc_content:
        voc_content = voc_content.replace(old_stft, new_stft)
    old_low = 'return F.conv1d(x, self.filter.expand(n_channels, -1, -1), stride=self.stride, groups=n_channels)'
    new_low = ('filt = self.filter.to(dtype=x.dtype, device=x.device) if self.filter.dtype != x.dtype else self.filter\n'
               '        return F.conv1d(x, filt.expand(n_channels, -1, -1), stride=self.stride, groups=n_channels)')
    if old_low in voc_content:
        voc_content = voc_content.replace(old_low, new_low)
    with open(vocoder_file, 'w') as f:
        f.write(voc_content)
    print('  ✓ Patched Wan2GP vocoder auto-alignment')

# Patch 6: Wan2GP Base Text Encoder Device Alignment (Fixes Multi-GPU device mismatch)
# Gemma's hidden states stay in BF16: the feature extractor squares them for RMS normalization, and in
# FP16 any value above 256 overflows (inf -> NaN text features -> black video).
base_enc_file = os.path.join(REPO_DIR, 'models/ltx2/ltx_core/text_encoders/gemma/encoders/base_encoder.py')
if os.path.exists(base_enc_file):
    with open(base_enc_file, 'r') as f:
        bcontent = f.read()
    old_b = 'attention_mask = item.attention_mask.to("cuda")\n        encoded_video_input, encoded_audio_input = _apply_feature_extractor(\n            item.hidden_states,'
    new_b = ('target_dev = next(feature_extractor_linear.parameters()).device if any(True for _ in feature_extractor_linear.parameters()) else torch.device("cuda:0")\n'
             '        attention_mask = item.attention_mask.to(target_dev)\n'
             '        hidden_states = tuple(h.to(device=target_dev) for h in item.hidden_states)\n'
             '        encoded_video_input, encoded_audio_input = _apply_feature_extractor(\n'
             '            hidden_states,')
    if old_b in bcontent:
        bcontent = bcontent.replace(old_b, new_b)
        with open(base_enc_file, 'w') as f:
            f.write(bcontent)
        print('  ✓ Patched Wan2GP base_encoder device & dtype auto-alignment')

# Patch 7: Wan2GP Gemma Feature Extractor & Connector Dtype Auto-alignment
fe_file = os.path.join(REPO_DIR, 'models/ltx2/ltx_core/text_encoders/gemma/feature_extractor.py')
if os.path.exists(fe_file):
    with open(fe_file, 'r') as f:
        fe_content = f.read()
    old_fe = 'normed = _norm_and_concat_per_token_rms(encoded, attention_mask).to(encoded.dtype)\n            v_dim = self.video_aggregate_embed.out_features'
    new_fe = ('v_target_dtype = next(self.video_aggregate_embed.parameters()).dtype if any(True for _ in self.video_aggregate_embed.parameters()) else encoded.dtype\n'
              '            v_target_dev = next(self.video_aggregate_embed.parameters()).device if any(True for _ in self.video_aggregate_embed.parameters()) else encoded.device\n'
              '            normed = _norm_and_concat_per_token_rms(encoded.to(device=v_target_dev), attention_mask.to(v_target_dev)).to(dtype=v_target_dtype)\n'
              '            v_dim = self.video_aggregate_embed.out_features')
    if old_fe in fe_content:
        fe_content = fe_content.replace(old_fe, new_fe)
    old_fe_aud = 'audio = self.audio_aggregate_embed(_rescale_norm(normed, a_dim, self.embedding_dim))'
    new_fe_aud = ('a_target_dtype = next(self.audio_aggregate_embed.parameters()).dtype if any(True for _ in self.audio_aggregate_embed.parameters()) else v_target_dtype\n'
                  '                normed_a = normed.to(dtype=a_target_dtype) if a_target_dtype != v_target_dtype else normed\n'
                  '                audio = self.audio_aggregate_embed(_rescale_norm(normed_a, a_dim, self.embedding_dim))')
    if old_fe_aud in fe_content:
        fe_content = fe_content.replace(old_fe_aud, new_fe_aud)
    with open(fe_file, 'w') as f:
        f.write(fe_content)
    print('  ✓ Patched Wan2GP feature_extractor dtype auto-alignment')

conn_file = os.path.join(REPO_DIR, 'models/ltx2/ltx_core/text_encoders/gemma/embeddings_connector.py')
if os.path.exists(conn_file):
    with open(conn_file, 'r') as f:
        conn_content = f.read()
    old_reg = 'learnable_registers = torch.tile(self.learnable_registers, (num_registers_duplications, 1))'
    new_reg = 'learnable_registers = torch.tile(self.learnable_registers.to(device=hidden_states.device, dtype=hidden_states.dtype), (num_registers_duplications, 1))'
    if old_reg in conn_content:
        conn_content = conn_content.replace(old_reg, new_reg)
        with open(conn_file, 'w') as f:
            f.write(conn_content)
        print('  ✓ Patched Wan2GP embeddings_connector register auto-alignment')

print('✅ Wan2GP setup complete!')

