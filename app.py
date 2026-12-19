"""ACE Music V1 Flash — standalone streaming Gradio Blocks app.

A song streams while it is made: the language model writes a plan, an optional musical score
and the music tokens; the DiT and the audio decoder render each window as its tokens arrive.
The models run in this process (``runner.py``). On ZeroGPU the GPU belongs to this process
only inside ``compose``, so the models are built there, on the first song of each GPU call.

Environment:
    ACEMUSIC_MODELS      a folder with lm*/, dit/ and decoder/ (default: downloaded from the hub)
    ACEMUSIC_REPOSITORY  the model repository (default ACE-Music/ACE-Music-V1-Flash)
    ACEMUSIC_LM          the language model folder (default lm-int4)
    ACEMUSIC_LM_BACKEND  nanovllm (default) or transformers
    ACEMUSIC_SHEETSAGE2  a folder with SheetSage2/ and MERT-v2-FullSong/ for covers
                         (default: downloaded from m-a-p on the hub)
    HF_TOKEN             a token that can read the model repository while it is private

A cover follows a song the visitor uploads: SheetSage2 transcribes it into the score (ABC)
the language model then follows in place of writing its own, as ``acemusic run --cover``
does. Its weights are CC BY-NC 4.0.
"""

import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
from threading import Thread
import time

# On ZeroGPU, spaces has to come before torch: it replaces CUDA outside decorated calls.
try:
    import spaces
except ImportError:
    spaces = None

import gradio as gr
from gradio.utils import get_upload_folder
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import acemusic  # noqa: E402
from acemusic.audio_output import committed_pcm, write_audio  # noqa: E402
from acemusic.host.logging_setup import configure, get_logger  # noqa: E402
from acemusic.options import validate_options  # noqa: E402
from acemusic.session import Session  # noqa: E402
from acemusic.timeline import SAMPLE_RATE  # noqa: E402

configure("space")
log = get_logger("space")

REPOSITORY = os.environ.get("ACEMUSIC_REPOSITORY", "ACE-Music/ACE-Music-V1-Flash")
LM = os.environ.get("ACEMUSIC_LM", "lm-int4")
LM_BACKEND = os.environ.get("ACEMUSIC_LM_BACKEND", "nanovllm")
ON_SPACE = os.environ.get("SPACE_ID") is not None
if ON_SPACE:
    # TorchInductor fails under ZeroGPU's CUDA wrapper ("Handler already registered for
    # _cuda_exchangeDevice") and the decoder would fall back after a failed attempt.
    os.environ.setdefault("ACEMUSIC_COMPILE", "0")
# ZeroGPU caps each call; local and other remote instances allow the full slider range.
LONGEST = 240 if ON_SPACE else 600
DEFAULT_SECONDS = 60
# How long a cancelled song may take to stop: the language model checks at every token, the
# audio models between windows.
CANCEL_SECONDS = 30


def model_folder() -> Path:
    """The model files, downloaded once: into persistent storage when the Space has it."""
    given = os.environ.get("ACEMUSIC_MODELS")
    if given:
        return Path(given)
    from huggingface_hub import snapshot_download

    root = Path("/data") if os.access("/data", os.W_OK) else HERE
    target = root / "models" / REPOSITORY.split("/")[-1]
    log.info("fetching {} ({}, dit, decoder) into {}", REPOSITORY, LM, target)
    snapshot_download(REPOSITORY, local_dir=target, allow_patterns=[f"{LM}/*", f"{LM}/**", "dit/**", "decoder/*"])
    return target


def sheetsage2_folder() -> Path:
    """SheetSage2 and its MERT-v2 encoder (about 2.8 GB), laid out as docs/COVER.md shows."""
    given = os.environ.get("ACEMUSIC_SHEETSAGE2")
    if given:
        return Path(given)
    from huggingface_hub import snapshot_download

    root = (Path("/data") if os.access("/data", os.W_OK) else HERE) / "models" / "sheetsage2"
    for repository, name in (("m-a-p/SheetSage2", "SheetSage2"), ("m-a-p/MERT-v2-FullSong", "MERT-v2-FullSong")):
        log.info("fetching {} into {}", repository, root / name)
        snapshot_download(repository, local_dir=root / name)
    return root


# SheetSage2's code is written for Transformers 4.45; the music models need 5.x. As in the
# service, it runs in an environment of its own, one process per song. That environment holds
# only the packages whose versions differ and finds every other one (torch, numpy, ...) in
# this interpreter's, which a .pth file appends after its own.
# setuptools as SheetSage2's requirements pin it: pretty_midi 0.2.10 imports pkg_resources,
# which a new environment does not have.
SHEETSAGE2_PACKAGES = ["transformers==4.45.2", "tokenizers==0.20.3", "huggingface-hub==0.36.0", "setuptools==78.1.1"]
RUNNER = Path(acemusic.__file__).parent / "cover" / "sheetsage2_runner.py"


def sheetsage2_python() -> Path:
    """The Python of SheetSage2's environment, created on first use (a few seconds)."""
    import subprocess
    import venv

    env = Path(tempfile.gettempdir()) / "acemusic-sheetsage2-env"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if (env / "ready").is_file():
        return python
    started = time.perf_counter()
    venv.EnvBuilder(with_pip=True, clear=True).create(env)
    purelib = subprocess.run(
        [str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    parents = [path for path in sys.path if path.endswith("site-packages")]
    (Path(purelib) / "acemusic-parent.pth").write_text("\n".join(parents) + "\n", encoding="utf-8")
    # pip compares these against every package it sees through the .pth file and reports
    # the intended version differences as conflicts; its output is shown only on failure.
    install = subprocess.run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--quiet",
            "--disable-pip-version-check",
            "--root-user-action=ignore",
            *SHEETSAGE2_PACKAGES,
        ],
        capture_output=True,
        text=True,
    )
    if install.returncode:
        log.error("SheetSage2 environment failed:\n{}", (install.stdout + install.stderr)[-4000:])
        install.check_returncode()
    (env / "ready").write_text("", encoding="utf-8")
    log.info("SheetSage2 environment ready in {:.1f} s: {}", time.perf_counter() - started, env)
    return python


MODELS = model_folder()
EXAMPLES = json.loads((Path(acemusic.__file__).parent / "data" / "examples.json").read_text(encoding="utf-8"))
SONGS = Path(tempfile.gettempdir()) / "acemusic-space"
SONGS.mkdir(parents=True, exist_ok=True)

loaded = None


def audio_seconds(path) -> float | None:
    """The length of an uploaded song, or None when neither reader knows it."""
    try:
        import soundfile

        return soundfile.info(str(path)).duration
    except Exception:
        pass
    import subprocess

    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return float(probe.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def transcribe(path) -> dict:
    """SheetSage2's score of a song: ``{"abc", "warnings", "device", ...}``, from the same
    runner the service uses (``acemusic/cover/sheetsage2_runner.py``)."""
    import subprocess

    from acemusic.host.encoding import child_environment

    sheetsage2_root = sheetsage2_folder()
    sheetsage2_interpreter = sheetsage2_python()
    with tempfile.TemporaryDirectory(prefix="sheetsage2-") as out:
        result_file = Path(out) / "result.json"
        done = subprocess.run(
            [
                str(sheetsage2_interpreter),
                str(RUNNER),
                "--root",
                str(sheetsage2_root),
                "--audio",
                str(path),
                "--out",
                out,
                "--result",
                str(result_file),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=child_environment(),
            timeout=900,
        )
        if done.returncode or not result_file.is_file():
            log.error("SheetSage2 failed ({}):\n{}", done.returncode, done.stderr[-4000:])
            raise gr.Error(f"SheetSage2 could not transcribe this song: {done.stderr.strip()[-300:]}")
        result = json.loads(result_file.read_text(encoding="utf-8"))
    log.info(
        "SheetSage2 on {}: loaded in {} s, transcribed {:.0f} s of audio in {} s",
        result.get("device"),
        result.get("load_seconds"),
        result.get("seconds") or 0,
        result.get("transcribe_seconds"),
    )
    if result.get("abc_error") or not result.get("abc"):
        raise gr.Error(f"SheetSage2 wrote no score for this song: {result.get('abc_error') or 'no ABC'}")
    return result


def models():
    """The models of this GPU process, built on its first song."""
    global loaded
    if loaded is None:
        from runner import Models

        started = time.perf_counter()
        loaded = Models(MODELS, lm=LM, lm_backend=LM_BACKEND)
        log.info("models loaded in {:.1f} s", time.perf_counter() - started)
    return loaded


def gpu_seconds(caption, lyrics, seconds, seed, score, cover=None, *_):
    """The GPU time a song asks for, kept close to what it takes: ZeroGPU refuses a call that
    asks for more than the visitor's quota has left (a free account's 5 minutes a day are
    checked at 1.5 times the request). On ZeroGPU a 60 s song took 22 s on a new GPU
    process (15 s to load the models, 13 s to make it) and 11 s on one that had them, about
    0.2 s per second of music; a score adds up to 8192 tokens at about 230 tok/s. A cover adds
    SheetSage2: 8 s to load and about 0.3 s per second of the song on an RTX 3080."""
    if cover:
        seconds = min(audio_seconds(cover) or LONGEST, LONGEST)
        return int(min(300, 40 + 0.45 * seconds))
    seconds = float(seconds or DEFAULT_SECONDS)
    return int(min(300, 25 + 0.3 * seconds + (40 if score else 0)))


def gpu(function):
    if spaces is None:
        return function
    return spaces.GPU(size="xlarge", duration=gpu_seconds)(function)


def describe(metadata):
    """The plan's musical facts, in one line."""
    if not metadata:
        return ""
    facts = [
        f"{metadata['bpm']} BPM" if metadata.get("bpm") else None,
        metadata.get("keyscale"),
        metadata.get("timesignature") and f"{metadata['timesignature']}/4",
        metadata.get("duration") and f"{float(metadata['duration']):.0f} s",
        metadata.get("language"),
    ]
    return " · ".join(str(fact) for fact in facts if fact)


@gpu
def compose(caption, lyrics, seconds, seed, score, cover=None):
    """Make one song and stream it: yields (stream chunk, status, plan, score, song folder).

    With ``cover`` (an uploaded song), SheetSage2 writes the score first and the new song
    follows it, as long as the original up to LONGEST seconds. The listening master is
    written afterwards by ``master``, outside the GPU call."""
    given = None
    if cover:
        length = audio_seconds(cover)
        if not length:
            raise gr.Error("This file could not be read as audio")
        yield None, "Transcribing the song into a score (SheetSage2)…", "", "", None, None
        given = transcribe(cover)["abc"]
        seconds = min(length, LONGEST)
        yield None, f"Score written; the cover will be {seconds:.0f} s long", "", given, None, None
    try:
        options = validate_options(
            dict(
                caption=caption,
                lyrics=lyrics,
                duration=seconds,
                max_duration=LONGEST,
                seed=None if seed is None or int(seed) < 0 else int(seed),
                abc=bool(score),
                score=given,
                music=True,
                fixed_window=True,
                streaming=True,
            )
        )
    except ValueError as error:
        raise gr.Error(str(error)) from error
    yield None, "Loading the models…" if loaded is None else "Starting…", "", given or "", None, None
    from runner import InProcessPipeline

    session = Session(SONGS, options)
    pipeline = InProcessPipeline(models(), session.directory / "logs")
    failure = []

    def run():
        try:
            pipeline.run(session)
        except Exception as error:
            failure.append(error)
        finally:
            pipeline.close()

    worker = Thread(target=run, name="acemusic-song", daemon=True)
    worker.start()
    try:
        sent = 0
        seen = 0
        plan = ""
        abc = given or ""
        status = "Writing the plan…"
        while True:
            finished = not worker.is_alive()
            with session.lock:
                events = session.events[seen:]
                seen += len(events)
            for event in events:
                kind = event["event"]
                if kind in ("metadata", "metadata_preview"):
                    plan = describe(event.get("metadata")) or plan
                    status = "Writing the score…" if options["abc"] else "Writing the music…"
                elif kind == "abc":
                    abc = event.get("text", abc)
                elif kind == "stage_end" and event.get("stage") == "abc":
                    status = "Writing the music…"
                elif kind == "first_pcm":
                    status = "Playing while the rest is made…"
            audio = committed_pcm(session.pcm)
            chunk = None
            if len(audio) > sent:
                # Plain 16-bit samples: the master's loudness and soft clip need the whole song.
                chunk = (SAMPLE_RATE, (np.clip(audio[sent:], -1, 1) * 32767).astype(np.int16))
                sent = len(audio)
            if chunk is not None or events:
                yield chunk, f"{status} {sent / SAMPLE_RATE:.0f} s", plan, abc, None, None
            if finished:
                break
            time.sleep(0.25)
    finally:
        if worker.is_alive():
            # The generator was closed: the visitor left, and ZeroGPU closes it in the GPU
            # process, which it keeps for the next call. Stop the song before this call
            # ends, so that it never runs beside the next song on the same models.
            session.request_cancel()
            worker.join(timeout=CANCEL_SECONDS)
            log.info(
                "song {} cancelled: the page closed; {}",
                session.id[:8],
                "it stopped" if not worker.is_alive() else f"still running after {CANCEL_SECONDS} s",
            )
    worker.join()
    if failure or session.status != "complete":
        message = str(failure[0]) if failure else next(
            (event.get("message", "") for event in reversed(session.events) if event["event"] == "error"), ""
        )
        raise gr.Error(f"The song stopped: {message or session.status}")
    seconds = session.timeline.committed / SAMPLE_RATE
    yield None, f"Writing the file: {seconds:.0f} s, seed {options['seed']}…", plan, abc, None, str(session.directory)


def master(song):
    """The downloads, with the service's loudness and soft clip, written on the CPU: a
    constant 320 kbit/s MP3 (about 2.4 MB a minute) and a 24-bit FLAC (about 11 MB a minute)."""
    if not song:
        return None, gr.skip()
    folder = Path(song)
    seed = json.loads((folder / "events.jsonl").read_text(encoding="utf-8").splitlines()[0]).get("seed", "")
    audio = np.asarray(committed_pcm(folder / "audio.f32"))
    upload_folder = Path(get_upload_folder())
    upload_folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for kind in ("mp3", "flac"):
        fd, filename = tempfile.mkstemp(
            prefix=f"acemusic-{seed}-",
            suffix=f".{kind}",
            dir=upload_folder,
        )
        os.close(fd)
        path = Path(filename)
        try:
            write_audio(audio, path, kind)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        paths.append(str(path))
    return paths, f"Done: {len(audio) / SAMPLE_RATE:.0f} s, seed {seed}"


def example(language):
    """A random description and lyrics from the examples, in a language or any."""
    pool = [item for item in EXAMPLES if language in ("any", item["language"])] or EXAMPLES
    item = random.choice(pool)
    return item["caption"], item["lyrics"]


LANGUAGES = ["any", *sorted({item["language"] for item in EXAMPLES})]

GENRES = [
    "1920s Electro Swing",
    "Traditional Irish Bar Fight Anthem",
    "Tuvan / Mongolian Throat Singing",
    "Horrorbilly",
    "Traditional Bavarian Polka",
    "Mexican Mariachi",
    "Brostep / Heavy Dubstep",
    "Bonham-Style Heavy Blues Drum Solo",
    "Acid Jazz",
    "Afrobeat",
    "Afro-Cuban Son",
    "Ambient Drone",
    "Appalachian Murder Ballad",
    "Arabic Oud Maqam",
    "Argentine Tango",
    "Balkan Brass Band",
    "Baroque Chamber Pop",
    "Bayou Zydeco",
    "Bebop Jazz",
    "Berlin-School Kosmische",
    "Bhangra Dance Pop",
    "Big Beat Breaks",
    "Blackened Bluegrass",
    "Blue-Eyed Soul",
    "Cajun Two-Step",
    "Calypso Steelpan",
    "Celtic Doom Metal",
    "Chamber Folk",
    "Chicago Footwork",
    "Chiptune Punk",
    "Choir Gospel House",
    "Cumbia Sonidera",
    "Dark Cabaret",
    "D-beat Crust Punk",
    "Desert Blues",
    "Detroit Techno",
    "Disco Funk",
    "Doomgaze",
    "Dream Pop",
    "Drum and Bass Jungle",
    "Egyptian Shaabi",
    "Emo Math Rock",
    "Ethereal Wave",
    "Fado",
    "Filipino Kundiman",
    "Flamenco Rumba",
    "French Yé-yé Pop",
    "Gamelan Electronica",
    "Garage Rock Revival",
    "Gqom",
    "Grime",
    "Gypsy Jazz",
    "Haitian Kompa",
    "Hardcore Breakbeat",
    "Hawaiian Slack-Key",
    "Highlife Guitar Band",
    "Hyperpop",
    "Industrial Metal",
    "Iraqi Maqam",
    "Japanese City Pop",
    "Japanese Taiko Rock",
    "Klezmer Punk",
    "Korean Pansori Fusion",
    "Krautrock Motorik",
    "Latin Trap",
    "Lo-fi Boom Bap",
    "Maloya (Réunion Island)",
    "Mandopop Power Ballad",
    "Memphis Phonk",
    "Merengue Tipico",
    "Minimal Wave",
    "Moroccan Gnawa",
    "Neo-Soul",
    "New Orleans Second Line",
    "Nigerian Juju",
    "Norteño Accordion Rock",
    "Nu Metal",
    "Old-Time Fiddle Breakdown",
    "Opera Metal",
    "Orchestral Hip-Hop",
    "Pacific Island Reggae",
    "Persian Tar Improvisation",
    "Philly Soul",
    "Polish Disco Polo",
    "Post-Rock Crescendo",
    "Power Electronics",
    "Queercore Punk",
    "Raga Rock",
    "Rai Dance Pop",
    "Reggaeton Dembow",
    "Salsa Brava",
    "Samba-Reggae",
    "Screamo",
    "Sea Shanty Folk Punk",
    "Shoegaze Wall of Sound",
    "Ska-Punk",
    "Skweee",
    "Sludge Metal",
    "Sufi Qawwali",
    "Surf Rock",
    "Synthwave",
    "Taarab Orchestra",
    "Thai Luk Thung",
    "Tibetan Singing Bowl Ambient",
    "Traditional Bluegrass",
    "Traditional Country Honky-Tonk",
    "Traditional Irish Folk",
    "Traditional Mexican Son Jarocho",
    "Traditional Okinawan Folk",
    "Traditional Sardinian Polyphony",
    "Traditional Turkish Psychedelia",
    "UK Garage 2-Step",
    "Vaporwave",
    "Viking Folk Metal",
    "West African Mbalax",
    "Yodeling Country Swing",
]

WILDCARD_MODIFIERS = [
    "Slammed tape saturation and blown-out cassette hiss",
    "A haunted calliope playing through a broken speaker",
    "Sudden half-time drops and whiplash tempo pivots",
    "A choir of ghosts answering the lead vocal",
    "Fuzzed-out baritone saxophone and metallic percussion",
    "Underwater piano with distant radio transmissions",
    "A carnival organ swallowed by a cathedral reverb",
    "Unstable pitch bends and detuned analog synths",
    "A field-recorded storm used as percussion",
    "Glitch cuts, stutters, and chopped vocal fragments",
    "A huge cinematic brass section over a tiny drum machine",
    "Ritual handclaps and a rising massed choir",
    "Distorted toy instruments in a grand orchestral space",
    "Reverse cymbals and unnerving silence between phrases",
    "A lo-fi vocal booth with a stadium-sized echo",
    "Crunchy breakbeats and a sub-bass pressure wave",
    "A crooked music-box melody over industrial machinery",
    "Explosive final chorus with a sudden stripped-back ending",
] + GENRES

VOCAL_PAIRINGS = [
    "Unhinged Raspy Baritone Rap + Sultry 1920s Soprano Hook",
    "Tuvan Khoomei + Operatic Tenor",
    "Pure Instrumental",
    "Whispered Alto Verse + Gospel Choir Chorus",
    "Gravelly Blues Shouter + Angelic Childlike Backing Vocals",
    "Deadpan Spoken Word + Melismatic Soul Vocal",
    "Androgynous Falsetto + Distorted Gang Shouts",
    "Operatic Soprano + Guttural Metal Growls",
    "Breathy Indie Tenor + Rowdy Pub Choir",
    "Rapid-Fire Grime MC + Velvet Soul Contralto",
    "Yodeling Lead + Low Choral Drone",
    "Intimate Close-Mic Croon + Arena-Sized Group Chant",
    "Fado Vocal + Muted Response Choir",
    "Raw Punk Shout + Sweet Doo-Wop Harmony",
    "Traditional Qawwali Lead + Sufi Call-and-Response",
    "Noisy Radio Dispatch + Wordless Choir",
]

SECTIONS = ["Verse", "Chorus", "Verse", "Bridge", "Chorus", "Outro"]


def randomize_forge():
    """Choose a fresh prompt-forge combination and target tempo."""
    primary, collision = random.sample(GENRES, 2)
    return (
        primary,
        collision,
        random.choice(WILDCARD_MODIFIERS),
        random.choice(VOCAL_PAIRINGS),
        random.randint(40, 220),
    )


def forge_style_prompt(primary, collision, wildcard, vocal, bpm, dynamics):
    """Build the style description from the prompt-forge controls."""
    prompt = (
        f"{primary} colliding with {collision}, infused with {wildcard}. "
        f"{vocal}. Target tempo: {int(bpm)} BPM."
    )
    if dynamics:
        prompt += " Add Bonham-style drum breaks and audio-vertigo dynamics: explosive fills, abrupt drops, and overwhelming crescendos."
    return prompt


def weaponize_lyrics(lyrics, primary, collision):
    """Add alternating genre tags to lyric sections separated by blank lines."""
    sections = [section.strip() for section in re.split(r"\n\s*\n", lyrics or "") if section.strip()]
    if not sections:
        return lyrics or ""
    labels = [primary, collision]
    tagged = []
    for index, section in enumerate(sections):
        section_name = SECTIONS[index] if index < len(SECTIONS) else f"Section {index + 1}"
        genre = labels[index % len(labels)]
        tagged.append(f"[{section_name} - {genre}]\n{section}")
    return "\n\n".join(tagged)


BPM_REFERENCE = """| BPM range | Useful collision directions |
| --- | --- |
| 40–69 | Doom metal, ambient drone, funeral blues, slow gospel |
| 70–99 | Heavy blues, boom bap, country, downtempo electronica |
| 100–129 | Funk, mariachi, electro swing, reggae, pop |
| 130–159 | Breakbeat, punk, polka, house, drum and bass |
| 160–189 | Hardcore, jungle, hyperpop, high-energy folk dance |
| 190–220 | Speed punk, breakcore, frantic bluegrass, extreme rave |"""


TAGS = ["synth pop", "dream pop", "hip hop", "bossa nova", "rock", "ambient", "jazz", "female vocals"]


def add_tag(caption, tag):
    """Append a style tag unless the prompt already includes it."""
    caption = (caption or "").strip()
    if tag.lower() in caption.lower():
        return caption
    return f"{caption}, {tag}" if caption else tag


CUSTOM_CSS = """
:root { color-scheme: dark; }
body, .gradio-container {
  background: #0A0A0A !important;
  color: #39FF14 !important;
  font-family: Consolas, "Liberation Mono", monospace !important;
}
.gradio-container { max-width: 1280px !important; margin: auto !important; }
.gradio-container * { font-family: Consolas, "Liberation Mono", monospace !important; }
.gradio-container h1, .gradio-container h2, .gradio-container h3,
.gradio-container label, .gradio-container p, .gradio-container span,
.gradio-container .prose { color: #39FF14 !important; }
.gradio-container .block, .gradio-container .form,
#prompt-forge, #composer-panel, #output-panel, #session-controls {
  background: #0F0F0F !important;
  border: 2px solid #FF5F1F !important;
  border-radius: 0 !important;
  box-shadow: none !important;
}
.gradio-container textarea, .gradio-container input:not([type="checkbox"]):not([type="range"]),
.gradio-container select {
  background: #0A0A0A !important;
  color: #39FF14 !important;
  border: 1px solid #FF5F1F !important;
  border-radius: 0 !important;
}
.gradio-container textarea::placeholder, .gradio-container input::placeholder { color: #77966f !important; }
.gradio-container button.primary, .gradio-container button[variant="primary"],
#forge-style, #randomize-forge, #weaponize-lyrics, #ace-compose {
  background: #FF007F !important;
  color: #0A0A0A !important;
  border: 2px solid #FF5F1F !important;
  border-radius: 0 !important;
  font-weight: 700 !important;
  text-transform: uppercase;
}
.gradio-container input[type="range"] { accent-color: #FF007F !important; }
.gradio-container input[type="range"]::-webkit-slider-thumb { background: #FF007F !important; }
.gradio-container input[type="range"]::-moz-range-thumb { background: #FF007F !important; border: 0; }
.gradio-container input[type="checkbox"] { accent-color: #FF007F !important; }
.gradio-container a { color: #FF5F1F !important; }
.gradio-container table, .gradio-container th, .gradio-container td { border-color: #FF5F1F !important; }
.gradio-container footer { background: #0A0A0A !important; }
"""

first = example("en")

with gr.Blocks(title="ACE Music V1 Flash — Audio-Vertigo Studio") as demo:
    gr.Markdown("# ACE Music V1 Flash | Audio-Vertigo Studio")
    gr.Markdown("Forge a genre collision, write lyrics, and stream a full song as it is generated.")

    with gr.Accordion("Audio-Vertigo Prompt Forge", open=True, elem_id="prompt-forge"):
        with gr.Row():
            primary_genre = gr.Dropdown(GENRES, value="1920s Electro Swing", label="Primary Genre")
            collision_genre = gr.Dropdown(GENRES, value="Traditional Irish Bar Fight Anthem", label="Collision Genre")
            wildcard_modifier = gr.Dropdown(
                WILDCARD_MODIFIERS,
                value="Slammed tape saturation and blown-out cassette hiss",
                label="Wildcard Modifier",
            )
        with gr.Row():
            vocal_pairing = gr.Dropdown(
                VOCAL_PAIRINGS,
                value=VOCAL_PAIRINGS[0],
                label="Vocal Range & Delivery Pairing",
            )
            target_bpm = gr.Slider(40, 220, value=132, step=1, label="Target BPM")
            bonham_dynamics = gr.Checkbox(
                value=False,
                label="Inject Bonham-style drum breaks and audio-vertigo dynamics",
            )
        with gr.Accordion("BPM-to-Genre Collision Reference", open=False):
            gr.Markdown(BPM_REFERENCE)
        with gr.Row():
            randomize = gr.Button("Randomize", elem_id="randomize-forge")
            forge = gr.Button("Forge Style Prompt", elem_id="forge-style")
            weaponize = gr.Button("Weaponize Lyrics", elem_id="weaponize-lyrics")

    with gr.Row():
        with gr.Column(scale=1, elem_id="composer-panel"):
            caption = gr.Textbox(
                label="Style Prompt",
                value=first[0],
                lines=4,
                max_lines=6,
                placeholder="Describe the genre, instruments, mood and vocal character...",
            )
            lyrics = gr.Textbox(
                label="Lyrics / Song Text",
                value=first[1],
                lines=10,
                max_lines=16,
                placeholder="Write lyrics here, or leave empty for an instrumental",
            )
            with gr.Row():
                shuffle = gr.Button("Surprise me")
                language = gr.Dropdown(LANGUAGES, value="en", label="Example language")
            with gr.Row():
                tags = [gr.Button(tag) for tag in TAGS]
            with gr.Accordion("Reference Audio", open=False):
                cover = gr.Audio(
                    label="Reference audio for melody and chords (optional)",
                    sources=["upload"],
                    type="filepath",
                )
                gr.Markdown(
                    f"A reference cover is transcribed with SheetSage2 and capped at {LONGEST} seconds. "
                    "Its weights are licensed CC BY-NC 4.0, so covers are for non-commercial use."
                )
            with gr.Accordion("Session Settings", open=False, elem_id="session-controls"):
                seconds = gr.Slider(
                    30,
                    LONGEST,
                    value=DEFAULT_SECONDS,
                    step=10,
                    label="Arrangement Length (seconds)",
                )
                seed = gr.Number(value=-1, precision=0, label="Generation Seed (-1: random)")
                score = gr.Checkbox(value=False, label="Compose an ABC score before audio")
            go = gr.Button("Generate Song", variant="primary", elem_id="ace-compose")

        with gr.Column(scale=1, elem_id="output-panel"):
            status = gr.Markdown("Ready to generate.")
            player = gr.Audio(label="Live Audio", streaming=True, autoplay=True, interactive=False)
            plan = gr.Textbox(label="Song Analysis · tempo, key and structure", interactive=False)
            with gr.Accordion("ABC Score", open=False):
                abc = gr.Code(show_label=False, language=None, interactive=False, lines=12, max_lines=12)
            file = gr.File(label="MP3 and FLAC Masters", file_count="multiple", interactive=False)
            gr.Markdown(
                "Reference audio preserves melody and chords. [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) "
                "performs transcription; its CC BY-NC 4.0 weights limit covers to non-commercial use."
            )

    randomize.click(
        randomize_forge,
        outputs=[primary_genre, collision_genre, wildcard_modifier, vocal_pairing, target_bpm],
    )
    forge.click(
        forge_style_prompt,
        inputs=[primary_genre, collision_genre, wildcard_modifier, vocal_pairing, target_bpm, bonham_dynamics],
        outputs=caption,
    )
    weaponize.click(weaponize_lyrics, inputs=[lyrics, primary_genre, collision_genre], outputs=lyrics)
    shuffle.click(example, inputs=language, outputs=[caption, lyrics])
    for button, tag in zip(tags, TAGS):
        button.click(add_tag, inputs=[caption, gr.State(tag)], outputs=caption)

    song = gr.State()
    go.click(
        compose,
        [caption, lyrics, seconds, seed, score, cover],
        [player, status, plan, abc, file, song],
        concurrency_limit=1,
    ).then(master, song, [file, status])

demo.queue(max_size=20)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        css=CUSTOM_CSS,
    )
