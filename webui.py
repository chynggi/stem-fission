"""Local Gradio interface for Stem Fission."""

from pathlib import Path
from tempfile import mkdtemp

import gradio as gr

from stem_fission import StemSeparator, load_audio, save_wav
from stem_fission.models import MODELS

WEIGHTS = Path(__file__).resolve().parent / "weights"
STEMS = {"vocals": "보컬", "drums": "드럼", "bass": "베이스", "other": "기타 악기"}
current_model = None
separator = None


def get_separator(model: str) -> StemSeparator:
    global current_model, separator
    if separator is None or current_model != model:
        separator = None  # Release the previous model before allocating GPU memory.
        spec = MODELS[model]
        files = [spec.encoder_weights, *spec.separator_weights.values()]
        local = all((WEIGHTS / name).is_file() for name in files)
        if model == "v1-Large" and not local:
            raise gr.Error("weights 폴더에 v1-Large 모델 파일 4개가 모두 있는지 확인해 주세요.")
        separator = StemSeparator.from_pretrained(model, weights_dir=WEIGHTS if local else None)
        current_model = model
    return separator


def separate(audio: str | None, model: str, progress=gr.Progress()) -> list[str]:
    if not audio:
        raise gr.Error("먼저 오디오 파일을 올려 주세요.")

    progress(0, desc="오디오 읽는 중")
    try:
        waveform, rate = load_audio(audio)
    except Exception as exc:
        raise gr.Error("파일을 읽을 수 없습니다. WAV 파일로 다시 시도해 주세요.") from exc
    if waveform.shape[0] not in (1, 2):
        raise gr.Error("모노 또는 스테레오 파일을 올려 주세요.")

    progress(0.1, desc=f"{model} 준비 중")
    engine = get_separator(model)
    progress(0.3, desc=f"트랙 분리 중 · {engine.device}")
    tracks = engine.separate(waveform, rate)

    progress(0.9, desc="WAV 저장 중")
    root = Path("separated")
    root.mkdir(exist_ok=True)
    folder = Path(mkdtemp(dir=root, prefix=f"{Path(audio).stem}_"))
    paths = []
    for stem in STEMS:
        path = folder / f"{stem}.wav"
        save_wav(path, tracks[stem], rate)
        paths.append(str(path))
    return paths


with gr.Blocks(title="Stem Fission", analytics_enabled=False) as demo:
    gr.Markdown("# Stem Fission\n모노 또는 스테레오 음원을 네 트랙으로 분리합니다.")
    source = gr.Audio(label="원본 음원", sources=["upload"], type="filepath", format="wav", buttons=[])
    model = gr.Radio([("고음질 · v1-Large", "v1-Large"), ("빠른 분리 · v1-Small", "v1-Small")],
                     value="v1-Large", label="모델")
    run = gr.Button("트랙 분리하기", variant="primary")
    gr.Markdown("### 분리 결과\n각 트랙을 재생하거나 내려받을 수 있습니다. 원본 음원과 같은 샘플레이트의 32비트 WAV로 `separated/`에 저장됩니다.")
    with gr.Row():
        outputs = [
            gr.Audio(label=label, interactive=False, buttons=["download"], min_width=280)
            for label in STEMS.values()
        ]
    source.input(lambda: [None] * len(STEMS), outputs=outputs, queue=False)
    run.click(separate, [source, model], outputs, concurrency_limit=1)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False)
