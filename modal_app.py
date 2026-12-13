
import os
import sys
import shutil
from pathlib import Path

import modal

APP_NAME = "ispeakmasri"
HF_REPO_ID = "ahmedez10/IspeakMasri"
HF_REVISION = "main"

APP_DIR = Path("/root/ispeakmasri")
CHECKPOINT_DIR = APP_DIR / "checkpoint"

REQUIRED_FILES = [
    "ve.pt",
    "t3_mtl23ls_v2.safetensors",
    "s3gen.pt",
    "grapheme_mtl_merged_expanded_v1.json",
]

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsndfile1", "ffmpeg")
    .pip_install("torch==2.5.1", "torchaudio==2.5.1")
    .pip_install_from_requirements("requirements.txt")
    .pip_install("scipy==1.13.1")
    .add_local_dir(
        ".",
        remote_path=str(APP_DIR),
        ignore=[
            ".git",
            ".github",
            ".venv",
            "venv",
            "__pycache__",
            "checkpoint",
            "checkpoints",
        ],
    )
)


@app.function(
    image=image,
    gpu="T4",
    timeout=900,
    startup_timeout=900,
    scaledown_window=60,
    max_containers=1,
)
@modal.asgi_app()
def serve():

    import os
    import sys
    import shutil
    from pathlib import Path
    from huggingface_hub import snapshot_download

    os.environ.pop("HF_HUB_OFFLINE", None)

    APP_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading Hugging Face repository...")

    snapshot_dir = Path(
        snapshot_download(
            repo_id=HF_REPO_ID,
            revision=HF_REVISION,
            repo_type="model",
            token=os.getenv("HF_TOKEN"),
        )
    )

    print("Searching for checkpoint files...")

    checkpoint_matches = []

    for root, dirs, files in os.walk(snapshot_dir):
        if all(name in files for name in REQUIRED_FILES):
            checkpoint_matches.append(Path(root))

    if not checkpoint_matches:
        raise RuntimeError(
            "Could not find all required checkpoint files "
            "in any folder inside the Hugging Face repository."
        )

    if len(checkpoint_matches) > 1:
        raise RuntimeError(
            "Multiple checkpoint folders found: "
            + ", ".join(
                str(p.relative_to(snapshot_dir))
                for p in checkpoint_matches
            )
        )

    source_checkpoint = checkpoint_matches[0]

    print(
        "Checkpoint found:",
        source_checkpoint.relative_to(snapshot_dir),
    )

    if CHECKPOINT_DIR.is_symlink() or CHECKPOINT_DIR.is_file():
        CHECKPOINT_DIR.unlink()
    elif CHECKPOINT_DIR.exists():
        shutil.rmtree(CHECKPOINT_DIR)

    CHECKPOINT_DIR.symlink_to(
        source_checkpoint,
        target_is_directory=True,
    )

    voice_source = snapshot_dir / "female_voice.wav"

    if voice_source.is_file():
        shutil.copy2(
            voice_source,
            APP_DIR / "female_voice.wav",
        )
        print("Default female voice loaded.")
    else:
        print("Default female voice was not found.")

    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))

    print("Starting IspeakMasri...")

    import app as ispeakmasri_app

    return ispeakmasri_app.app
