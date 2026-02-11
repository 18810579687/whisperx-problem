import argparse
import json
import os
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _configure_torch_safe_unpickling_for_pyannote() -> None:
    try:
        import collections
        import torch
        import typing
        from omegaconf import DictConfig, ListConfig
        from omegaconf.base import ContainerMetadata, Metadata
        from omegaconf.nodes import (
            AnyNode,
            BooleanNode,
            FloatNode,
            IntegerNode,
            StringNode,
            ValueNode,
        )
        from pyannote.audio.core.model import Introspection
        from pyannote.audio.core.task import Problem, Resolution, Specifications
        from torch.torch_version import TorchVersion

        if hasattr(torch, "serialization") and hasattr(torch.serialization, "add_safe_globals"):
            torch.serialization.add_safe_globals(
                [
                    DictConfig,
                    ListConfig,
                    ContainerMetadata,
                    Metadata,
                    typing.Any,
                    list,
                    dict,
                    tuple,
                    set,
                    collections.defaultdict,
                    int,
                    float,
                    str,
                    bool,
                    type(None),
                    ValueNode,
                    AnyNode,
                    StringNode,
                    IntegerNode,
                    FloatNode,
                    BooleanNode,
                    TorchVersion,
                    Introspection,
                    Specifications,
                    Problem,
                    Resolution,
                ]
            )
    except Exception:
        return


def _format_srt_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    td = timedelta(seconds=float(seconds))
    total_seconds = int(td.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    milliseconds = int(round((float(seconds) - total_seconds) * 1000.0))
    if milliseconds >= 1000:
        milliseconds = 999
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def _segments_to_srt(segments: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    idx = 1
    for seg in segments:
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", 0.0))
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        lines.append(str(idx))
        lines.append(f"{_format_srt_timestamp(start)} --> {_format_srt_timestamp(end)}")
        lines.append(text)
        lines.append("")
        idx += 1
    return "\n".join(lines).strip() + "\n"


def _to_jsonable(obj: Any) -> Any:
    if obj is None:
        return None

    if isinstance(obj, (str, int, float, bool)):
        return obj

    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]

    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}

    if isinstance(obj, Path):
        return str(obj)

    try:
        import numpy as np

        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass

    try:
        from pyannote.core import Segment, Timeline

        if isinstance(obj, Segment):
            return {"start": float(obj.start), "end": float(obj.end)}
        if isinstance(obj, Timeline):
            return [_to_jsonable(s) for s in obj]
    except Exception:
        pass

    try:
        import torch

        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
    except Exception:
        pass

    try:
        import pandas as pd

        if isinstance(obj, pd.DataFrame):
            return _to_jsonable(obj.to_dict(orient="records"))
        if isinstance(obj, pd.Series):
            return _to_jsonable(obj.to_dict())
    except Exception:
        pass

    if hasattr(obj, "to_dict"):
        try:
            return _to_jsonable(obj.to_dict())
        except Exception:
            pass

    return repr(obj)


def _remap_speaker_labels(result: Dict[str, Any], diarize_segments: Any) -> Tuple[Dict[str, Any], Any]:
    mapping: Dict[str, str] = {}
    counter = 1

    def _map_one(label: Any) -> Any:
        nonlocal counter
        if label is None:
            return None
        s = str(label)
        if not s:
            return label
        if s not in mapping:
            mapping[s] = f"SPEAKER_{counter:02d}"
            counter += 1
        return mapping[s]

    for seg in result.get("segments") or []:
        if "speaker" in seg:
            seg["speaker"] = _map_one(seg.get("speaker"))
        for w in seg.get("words") or []:
            if "speaker" in w:
                w["speaker"] = _map_one(w.get("speaker"))

    for w in result.get("word_segments") or []:
        if "speaker" in w:
            w["speaker"] = _map_one(w.get("speaker"))

    if isinstance(diarize_segments, list):
        for d in diarize_segments:
            if isinstance(d, dict) and "speaker" in d:
                d["speaker"] = _map_one(d.get("speaker"))

    return result, diarize_segments


def _pick_audio_file_gui() -> Optional[str]:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        file_path = filedialog.askopenfilename(
            title="Select an audio file",
            filetypes=[
                ("Audio files", "*.wav *.mp3 *.m4a *.flac *.aac *.ogg *.wma *.mp4"),
                ("All files", "*.*"),
            ],
        )
        root.destroy()
        return file_path or None
    except Exception:
        return None


def run(
    audio_path: str,
    output_path: str,
    device: str,
    compute_type: str,
    batch_size: int,
    hf_token: Optional[str],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
) -> Dict[str, Any]:
    _configure_torch_safe_unpickling_for_pyannote()
    import whisperx
    from whisperx.diarize import DiarizationPipeline

    audio = whisperx.load_audio(audio_path)

    model = whisperx.load_model("large-v3", device, compute_type=compute_type)
    result = model.transcribe(audio, batch_size=batch_size)

    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    result = whisperx.align(
        result["segments"],
        model_a,
        metadata,
        audio,
        device,
        return_char_alignments=False,
    )

    diarize_model = DiarizationPipeline(use_auth_token=hf_token, device=device)
    if min_speakers is not None or max_speakers is not None:
        diarize_segments = diarize_model(audio, min_speakers=min_speakers, max_speakers=max_speakers)
    else:
        diarize_segments = diarize_model(audio)

    result = whisperx.assign_word_speakers(diarize_segments, result)
    result, diarize_segments = _remap_speaker_labels(result, diarize_segments)

    srt_text = _segments_to_srt(result.get("segments", []))

    payload: Dict[str, Any] = {
        "audio_path": str(audio_path),
        "output_path": str(output_path),
        "whisperx": {
            "model": "large-v3",
            "device": device,
            "compute_type": compute_type,
            "batch_size": batch_size,
        },
        "language": result.get("language"),
        "segments": _to_jsonable(result.get("segments")),
        "word_segments": _to_jsonable(result.get("word_segments")),
        "diarize_segments": _to_jsonable(diarize_segments),
        "srt": srt_text,
        "raw": _to_jsonable(result),
    }

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", type=str, default=None, help="Path to audio file. If omitted, a file picker will open.")
    parser.add_argument("--out", type=str, default=None, help="Output JSON path. Default: <audio>.whisperx.large-v3.json")
    parser.add_argument("--device", type=str, default="cuda", help="cuda/cpu")
    parser.add_argument("--compute_type", type=str, default="float16", help="float16/int8")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--hf_token", type=str, default=None, help="HuggingFace token for pyannote diarization. Can also use env HF_TOKEN.")
    parser.add_argument("--min_speakers", type=int, default=None)
    parser.add_argument("--max_speakers", type=int, default=None)

    args = parser.parse_args()

    audio_path = args.audio
    if not audio_path:
        audio_path = _pick_audio_file_gui()
    if not audio_path:
        raise SystemExit("No audio file selected.")

    audio_path = str(Path(audio_path).resolve())

    out_path = args.out
    if not out_path:
        out_path = str(Path(audio_path).with_suffix("")) + ".whisperx.large-v3.json"

    hf_token = args.hf_token or os.environ.get("HF_TOKEN")

    run(
        audio_path=audio_path,
        output_path=out_path,
        device=args.device,
        compute_type=args.compute_type,
        batch_size=args.batch_size,
        hf_token=hf_token,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
    )


if __name__ == "__main__":
    main()
