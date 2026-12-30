"""Local Gradio interface for Stem Fission."""

from pathlib import Path
from tempfile import mkdtemp
from threading import Event
from time import monotonic

import gradio as gr
import torch

from stem_fission import MODELS, QUALITY, StemSeparator, load_audio, save_wav

WEIGHTS = Path(__file__).resolve().parent / "weights"
STEMS = {"vocals": "보컬", "drums": "드럼", "bass": "베이스", "other": "기타 악기"}
current_settings = None
separator = None
running: dict[str | None, Event] = {}


def get_separator(model: str, quality: str, stems: tuple[str, ...]) -> StemSeparator:
    global current_settings, separator
    settings = (model, quality, stems)
    if separator is None or current_settings != settings:
        separator = None  # Release the previous model before allocating GPU memory.
        spec = MODELS[model]
        files = [spec.encoder_weights, *spec.separator_weights.values()]
        local = all((WEIGHTS / name).is_file() for name in files)
        if model == "v1-Large" and not local:
            raise gr.Error("weights 폴더에 v1-Large 모델 파일 4개가 모두 있는지 확인해 주세요.")
        separator = StemSeparator.from_pretrained(
            model, quality=quality, stems=stems, weights_dir=WEIGHTS if local else None
        )
        current_settings = settings
    return separator


def gpu_status(device: torch.device) -> str:
    if device.type != "cuda":
        return str(device)
    free, total = torch.cuda.mem_get_info(device)
    return f"{torch.cuda.get_device_name(device)} · VRAM {(total - free) / 2**30:.1f}/{total / 2**30:.1f} GiB"


def stop(request: gr.Request):
    event = running.get(request.session_hash)
    if event is None:
        gr.Info("진행 중인 분리 작업이 없습니다.")
    else:
        event.set()
        gr.Info("중단을 요청했습니다. 처리 중인 청크가 끝나면 멈춥니다.")


def separate(audio, model, quality, selected, request: gr.Request, progress=gr.Progress()):
    if not audio:
        raise gr.Error("먼저 오디오 파일을 올려 주세요.")
    stems = tuple(name for name in STEMS if name in selected)
    if not stems:
        raise gr.Error("분리할 트랙을 하나 이상 선택해 주세요.")

    cancel = Event()
    running[request.session_hash] = cancel
    try:
        return process(audio, model, quality, stems, cancel, progress)
    except InterruptedError:
        return ["분리를 중단했습니다. 새 파일은 저장하지 않았습니다.", *([None] * len(STEMS))]
    finally:
        del running[request.session_hash]


def process(audio, model, quality, stems, cancel, progress):
    started = monotonic()
    progress(0, desc="오디오 읽는 중")
    try:
        waveform, rate = load_audio(audio)
    except Exception as exc:
        raise gr.Error("파일을 읽을 수 없습니다. WAV 파일로 다시 시도해 주세요.") from exc
    if waveform.shape[0] not in (1, 2):
        raise gr.Error("모노 또는 스테레오 파일을 올려 주세요.")
    if cancel.is_set():
        raise InterruptedError

    progress(0, desc=f"{model} 준비 중")
    engine = get_separator(model, quality, stems)
    duration = waveform.shape[-1] / rate
    inference = monotonic()

    def report(done, total):
        if cancel.is_set():
            raise InterruptedError
        detail = "속도 측정 중"
        if done:
            elapsed = monotonic() - inference
            remaining = round(elapsed * (total - done) / done)
            speed = duration * done / total / elapsed
            detail = f"약 {remaining // 60}분 {remaining % 60}초 남음 · {speed:.2f}배속"
        progress(done / total, desc=f"청크 {done}/{total} · {detail} · {gpu_status(engine.device)}")

    tracks = engine.separate(waveform, rate, progress=report)
    if cancel.is_set():
        raise InterruptedError

    progress(1, desc="WAV 저장 중")
    root = Path("separated")
    root.mkdir(exist_ok=True)
    folder = Path(mkdtemp(dir=root, prefix=f"{Path(audio).stem}_{model}_{quality}_"))
    paths = {}
    for stem in stems:
        path = folder / f"{stem}.wav"
        save_wav(path, tracks[stem], rate)
        paths[stem] = str(path)
    elapsed = monotonic() - started
    summary = (
        f"**{model} · {quality}** 완료 · 총 {elapsed:.1f}초 · {duration / elapsed:.2f}배속 · "
        f"{gpu_status(engine.device)}\n\n저장 위치 `{folder}`"
    )
    return [summary, *(paths.get(name) for name in STEMS)]


with gr.Blocks(title="Stem Fission", analytics_enabled=False) as demo:
    gr.Markdown("# Stem Fission\n모노 또는 스테레오 음원에서 원하는 트랙을 추출합니다.")
    source = gr.Audio(label="원본 음원", sources=["upload"], type="filepath", format="wav", buttons=[])
    with gr.Row():
        model = gr.Radio(
            [("빠른 분리 · v1-Small", "v1-Small"), ("고음질 · v1-Large", "v1-Large")],
            value="v1-Small", label="모델",
        )
        quality = gr.Radio(
            list(QUALITY), value="medium", label="품질", info="Small은 medium과 high의 처리 방식이 같습니다."
        )
    selected = gr.CheckboxGroup(
        [(label, name) for name, label in STEMS.items()], value=list(STEMS),
        label="분리할 트랙", info="Large에서 기타 악기를 선택하면 나머지 세 트랙도 계산합니다.",
    )
    with gr.Row():
        run = gr.Button("트랙 분리하기", variant="primary", scale=3)
        cancel = gr.Button("중단", variant="stop", scale=1)
    status = gr.Markdown("대기 중 · 분리를 시작하면 청크 진행률과 예상 남은 시간이 표시됩니다.")
    gr.Markdown("### 분리 결과\n선택한 트랙을 원본과 같은 샘플레이트의 32비트 WAV로 `separated/`에 저장합니다.")
    with gr.Row():
        outputs = [
            gr.Audio(label=label, interactive=False, buttons=["download"], min_width=280)
            for label in STEMS.values()
        ]
    model.input(lambda name: MODELS[name].default_quality, model, quality, queue=False)
    source.input(lambda: ["대기 중", *([None] * len(STEMS))], outputs=[status, *outputs], queue=False)
    run.click(
        separate, [source, model, quality, selected], [status, *outputs], concurrency_limit=1, show_progress_on=status
    )
    cancel.click(stop, queue=False)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False)
