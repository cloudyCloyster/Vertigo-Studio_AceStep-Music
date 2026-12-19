# ☣️ ACE-Music Audio-Vertigo Studio

A streamlined, standalone Gradio workstation built on top of the open-source [ACE-Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) inference engine. Designed for **local GPUs, remote cloud instances (RunPod/Vast.ai), and ZeroGPU deployments**, it strips away fragile custom HTML/JS wrappers in favor of a single-file Python UI with an integrated **Audio-Vertigo Prompt Forge** and an **unlocked 10-minute (600s) duration ceiling**.

![Audio-Vertigo Studio Banner](./assets/banner_placeholder.png)
*(Drop your mascot logo or neon UI screenshot into `./assets/` and update this path!)*

---

## ✨ What's Different in This Build?

* **Zero Fragile Frontend Dependencies:** Runs strictly off `app.py` and `runner.py`—no external `.html`, `.js`, or `workflow.json` files required.
* **Unlocked 10-Minute Rock Operas (Local & Remote):** Automatically expands the generation slider to **600 seconds (10 minutes)** on local or remote hardware while preserving the 240-second safety cap when hosted on ZeroGPU.
* **Audio-Vertigo Prompt Forge:**
  * **3-Tier Genre Collision Engine:** Mash up 80+ eclectic styles (e.g., *1920s Electro Swing* + *Traditional Irish Bar Fight Anthem* + *Bonham-Style Heavy Blues Drum Solo*).
  * **Vocal Range & Delivery Pairings:** Pre-built dual-vocal contrasts (e.g., *Tuvan Khoomei Throat Singing + Operatic Tenor*).
  * **Graduated BPM Slider & Cheat-Sheet:** Interactive `40–220 BPM` slider paired with a rhythmic collision reference table.
  * **Lyrical Whiplash Injector:** Automatically splits raw lyrics into stanzas and injects alternating `[Section - Genre]` headers.
* **Lazy SheetSage2 Cover Pipeline:** Only builds the isolated transcription virtual environment if you actually upload a reference audio track, keeping cold startups fast.
* **Brutalist Neon UI:** Pitch-black (`#0A0A0A`), neon acid-green (`#39FF14`), safety-orange (`#FF5F1F`) piping, and hot-magenta (`#FF007F`) controls.

---

## 🖥️ Interface Preview

| Audio-Vertigo Prompt Forge | Live 48 kHz Streaming & Mastering |
| :---: | :---: |
| ![Prompt Forge Screenshot](./assets/screenshot_forge.png) | ![Streaming Output Screenshot](./assets/screenshot_player.png) |

---

## 🚀 Quickstart (Local & Remote GPU)

### 1. Prerequisites
* **Python 3.10+** and an NVIDIA GPU (**8 GB+ VRAM** recommended; use `ACEMUSIC_LOW_VRAM=1` on 6–8 GB cards).
* Base `acemusic` runtime installed from the upstream [ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) package.

### 2. Clone & Launch
```bash
git clone https://github.com/cloudyCloyster/Vertigo-Studio_AceStep-Music.git
cd Vertigo-Studio_AceStep-Music

# Optional: Enable Low-VRAM mode for 6GB–8GB GPUs
# export ACEMUSIC_LOW_VRAM=1   (Linux/macOS)
# set ACEMUSIC_LOW_VRAM=1      (Windows CMD)

python app.py
```
Open `http://localhost:7860` in your browser. On first run, the weights (`lm-int4`, `dit`, and `decoder`) are automatically cached locally.

---

## ⚙️ Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ACEMUSIC_MODELS` | `./models/...` | Custom local directory containing `lm*/`, `dit/`, and `decoder/`. |
| `ACEMUSIC_LM` | `lm-int4` | Language model quantization folder (`lm-int4`, `lm-fp8`, etc.). |
| `ACEMUSIC_LM_BACKEND` | `nanovllm` | Inference backend (`nanovllm` or `transformers`). |
| `ACEMUSIC_LOW_VRAM` | `0` | Set to `1` to swap DiT and audio decoder in/out of VRAM on smaller GPUs. |
| `PORT` | `7860` | Local web server port. |

---

## 📜 Credits & License

* **Audio-Vertigo UI & Forge Modifications:** Dual-licensed under Apache-2.0 AND MIT; see [`LICENSE`](./LICENSE).
* **Underlying Music Models & Runner:** Built on [ACE-Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) (Apache 2.0).
* **Optional Audio Cover Transcription:** Powered by [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) (`CC BY-NC 4.0` — non-commercial use only when reference audio covers are enabled).
