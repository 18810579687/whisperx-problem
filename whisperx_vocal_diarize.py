import argparse
import json
import os
import time
from datetime import timedelta
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional


def _configure_local_model_cache_dir() -> Path:
    model_root = (Path.cwd() / "model").resolve()
    model_root.mkdir(parents=True, exist_ok=True)

    hf_home = model_root / "hf"
    hf_cache = hf_home / "hub"
    hf_assets = hf_home / "assets"
    torch_home = model_root / "torch"
    xdg_cache = model_root / "xdg"
    pyannote_cache = model_root / "pyannote"

    for p in (hf_home, hf_cache, hf_assets, torch_home, xdg_cache, pyannote_cache):
        p.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(hf_home)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_cache)
    os.environ["HF_HUB_CACHE"] = str(hf_cache)
    os.environ["HF_ASSETS_CACHE"] = str(hf_assets)
    os.environ["TORCH_HOME"] = str(torch_home)
    os.environ["XDG_CACHE_HOME"] = str(xdg_cache)
    os.environ["TRANSFORMERS_CACHE"] = str(model_root / "transformers")
    os.environ["HF_DATASETS_CACHE"] = str(model_root / "datasets")
    os.environ["PYANNOTE_CACHE"] = str(pyannote_cache)

    return model_root


def _configure_torch_safe_unpickling_for_pyannote() -> None:
    try:
        import collections
        import typing

        import torch
        from omegaconf import DictConfig, ListConfig
        from omegaconf.base import ContainerMetadata, Metadata
        from omegaconf.nodes import AnyNode, BooleanNode, FloatNode, IntegerNode, StringNode, ValueNode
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
        speaker = seg.get("speaker")
        if speaker:
            text = f"[{speaker}]: {text}"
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


def _diarize_df_to_rttm(diarize_segments: Any, uri: str = "audio") -> str:
    try:
        import pandas as pd

        if not isinstance(diarize_segments, pd.DataFrame):
            return ""

        lines: List[str] = []
        for _, row in diarize_segments.iterrows():
            start = float(row["start"])
            end = float(row["end"])
            dur = max(0.0, end - start)
            spk = str(row["speaker"])
            lines.append(f"SPEAKER {uri} 1 {start:.3f} {dur:.3f} <NA> <NA> {spk} <NA> <NA>")
        return "\n".join(lines) + ("\n" if lines else "")
    except Exception:
        return ""


def _assign_speakers_from_annotation(annotation: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    try:
        from pyannote.core import Segment
    except Exception:
        return result

    def best_speaker(start: float, end: float) -> Optional[str]:
        scores: Dict[str, float] = {}
        try:
            focus = Segment(float(start), float(end))
            for seg, _, label in annotation.itertracks(yield_label=True):
                overlap = max(0.0, min(focus.end, seg.end) - max(focus.start, seg.start))
                if overlap <= 0:
                    continue
                scores[str(label)] = scores.get(str(label), 0.0) + float(overlap)
        except Exception:
            return None
        if not scores:
            return None
        return max(scores.items(), key=lambda kv: kv[1])[0]

    segments = result.get("segments") or []
    for seg in segments:
        words = seg.get("words") or []
        seg_scores: Dict[str, float] = {}
        for w in words:
            if w.get("start") is None or w.get("end") is None:
                continue
            spk = best_speaker(float(w["start"]), float(w["end"]))
            if spk is None:
                continue
            w["speaker"] = spk
            seg_scores[spk] = seg_scores.get(spk, 0.0) + max(0.0, float(w["end"]) - float(w["start"]))
        if seg_scores:
            seg["speaker"] = max(seg_scores.items(), key=lambda kv: kv[1])[0]
    return result


def _assign_speakers_from_segments(segments: List[Dict[str, Any]], result: Dict[str, Any]) -> Dict[str, Any]:
    def best_speaker(start: float, end: float) -> Optional[str]:
        scores: Dict[str, float] = {}
        for seg in segments:
            s0 = float(seg["start"])
            s1 = float(seg["end"])
            overlap = max(0.0, min(end, s1) - max(start, s0))
            if overlap <= 0:
                continue
            spk = str(seg["speaker"])
            scores[spk] = scores.get(spk, 0.0) + overlap
        if not scores:
            return None
        return max(scores.items(), key=lambda kv: kv[1])[0]

    out_segments = result.get("segments") or []
    for seg in out_segments:
        words = seg.get("words") or []
        seg_scores: Dict[str, float] = {}
        for w in words:
            if w.get("start") is None or w.get("end") is None:
                continue
            spk = best_speaker(float(w["start"]), float(w["end"]))
            if spk is None:
                continue
            w["speaker"] = spk
            seg_scores[spk] = seg_scores.get(spk, 0.0) + max(0.0, float(w["end"]) - float(w["start"]))
        if seg_scores:
            seg["speaker"] = max(seg_scores.items(), key=lambda kv: kv[1])[0]
    return result


def _read_rttm_segments(path: Path) -> List[Dict[str, Any]]:
    segments: List[Dict[str, Any]] = []
    if not path.exists():
        return segments
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 9 or parts[0] != "SPEAKER":
            continue
        start = float(parts[3])
        dur = float(parts[4])
        speaker = parts[7]
        segments.append({"start": start, "end": start + dur, "speaker": speaker})
    segments.sort(key=lambda x: (x["start"], x["end"], x["speaker"]))
    return segments


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", default="./vocals.wav", type=str)
    parser.add_argument("--output_dir", default="./output", type=str)
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--compute_type", default="float16", type=str)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--min_speakers", default=None, type=int)
    parser.add_argument("--max_speakers", default=None, type=int)
    parser.add_argument("--model", default="large-v3", type=str)
    parser.add_argument(
        "--diarize_model",
        default="pyannote/speaker-diarization-community-1",
        type=str,
        help="pyannote diarization pipeline id (e.g. pyannote/speaker-diarization-3.1)",
    )
    parser.add_argument(
        "--pyannote4_python",
        default=".\\.venv_pyannote4\\Scripts\\python.exe",
        type=str,
        help="Python executable for pyannote.audio 4.x environment (used for community-1).",
    )
    parser.add_argument("--community1_clustering_threshold", default=None, type=float)
    parser.add_argument("--community1_clustering_Fa", default=None, type=float)
    parser.add_argument("--community1_clustering_Fb", default=None, type=float)
    parser.add_argument("--community1_segmentation_threshold", default=None, type=float)
    parser.add_argument("--community1_segmentation_min_duration_off", default=None, type=float)
    parser.add_argument("--community1_embedding_exclude_overlap", default=None, type=int)
    parser.add_argument(
        "--clustering_threshold",
        default=None,
        type=float,
        help="Optional clustering threshold override. Lower -> more splits (less merging).",
    )
    parser.add_argument(
        "--clustering_min_cluster_size",
        default=None,
        type=int,
        help="Optional clustering min_cluster_size override. Lower -> keep small clusters (less merging).",
    )
    parser.add_argument(
        "--clustering_method",
        default=None,
        type=str,
        help="Optional clustering method override (e.g. centroid, average, complete).",
    )
    parser.add_argument(
        "--segmentation_threshold",
        default=None,
        type=float,
        help="Optional segmentation threshold override. Lower -> more sensitive segmentation.",
    )
    parser.add_argument(
        "--segmentation_min_duration_off",
        default=None,
        type=float,
        help="Optional segmentation min_duration_off override.",
    )
    parser.add_argument(
        "--embedding_exclude_overlap",
        default=None,
        type=int,
        help="Optional override for embedding_exclude_overlap (1/0). 0 can help when many short turns are treated as overlap.",
    )

    args = parser.parse_args()

    model_root = _configure_local_model_cache_dir()
    _configure_torch_safe_unpickling_for_pyannote()

    audio_path = str(Path(args.audio).resolve())
    if not Path(audio_path).exists():
        raise SystemExit(f"Audio not found: {audio_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN env var is required for speaker-diarization-3.1")
    token = token.strip()
    if not token:
        raise SystemExit("HF_TOKEN env var is empty after stripping whitespace")

    import torch
    import whisperx

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=args.diarize_model,
            token=token,
            cache_dir=os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE"),
            max_workers=1,
            resume_download=True,
        )
    except Exception as e:
        raise SystemExit(f"Failed to access/download {args.diarize_model} with HF_TOKEN: {e}")

    audio = whisperx.load_audio(audio_path)

    try:
        asr_model = whisperx.load_model(args.model, args.device, compute_type=args.compute_type, download_root=str(model_root))
    except TypeError:
        asr_model = whisperx.load_model(args.model, args.device, compute_type=args.compute_type)

    result = asr_model.transcribe(audio, batch_size=int(args.batch_size))

    align_model, metadata = whisperx.load_align_model(language_code=result["language"], device=args.device)
    result = whisperx.align(
        result["segments"],
        align_model,
        metadata,
        audio,
        args.device,
        return_char_alignments=False,
    )

    diarization_segments: Optional[List[Dict[str, Any]]] = None
    diarization = None

    if args.diarize_model == "pyannote/speaker-diarization-community-1":
        out_rttm_tmp = out_dir / f"{Path(audio_path).stem}.community-1.rttm"
        cmd = [
            args.pyannote4_python,
            str(Path.cwd() / "run_pyannote4_diarize.py"),
            "--audio",
            audio_path,
            "--model",
            args.diarize_model,
            "--device",
            args.device,
            "--out_rttm",
            str(out_rttm_tmp),
        ]
        if args.community1_clustering_threshold is not None:
            cmd += ["--clustering_threshold", str(float(args.community1_clustering_threshold))]
        if args.community1_clustering_Fa is not None:
            cmd += ["--clustering_Fa", str(float(args.community1_clustering_Fa))]
        if args.community1_clustering_Fb is not None:
            cmd += ["--clustering_Fb", str(float(args.community1_clustering_Fb))]
        if args.community1_segmentation_threshold is not None:
            cmd += ["--segmentation_threshold", str(float(args.community1_segmentation_threshold))]
        if args.community1_segmentation_min_duration_off is not None:
            cmd += ["--segmentation_min_duration_off", str(float(args.community1_segmentation_min_duration_off))]
        if args.community1_embedding_exclude_overlap is not None:
            cmd += ["--embedding_exclude_overlap", str(int(args.community1_embedding_exclude_overlap))]
        env = os.environ.copy()
        env["HF_TOKEN"] = token
        subprocess.run(cmd, check=True, env=env)
        diarization_segments = _read_rttm_segments(out_rttm_tmp)
        result = _assign_speakers_from_segments(diarization_segments, result)
    else:
        from pyannote.audio import Pipeline

        try:
            pipeline = Pipeline.from_pretrained(args.diarize_model, use_auth_token=token)
        except TypeError:
            pipeline = Pipeline.from_pretrained(args.diarize_model, token=token)
        pipeline.to(torch.device(args.device))
        if (
            args.clustering_threshold is not None
            or args.clustering_min_cluster_size is not None
            or args.clustering_method is not None
            or args.segmentation_threshold is not None
            or args.segmentation_min_duration_off is not None
            or args.embedding_exclude_overlap is not None
        ):
            try:
                inst: Dict[str, Any] = {}

                clustering: Dict[str, Any] = {}
                if args.clustering_threshold is not None:
                    clustering["threshold"] = float(args.clustering_threshold)
                if args.clustering_min_cluster_size is not None:
                    clustering["min_cluster_size"] = int(args.clustering_min_cluster_size)
                if args.clustering_method is not None:
                    clustering["method"] = str(args.clustering_method)
                if clustering:
                    inst["clustering"] = clustering

                segmentation: Dict[str, Any] = {}
                if args.segmentation_threshold is not None:
                    segmentation["threshold"] = float(args.segmentation_threshold)
                if args.segmentation_min_duration_off is not None:
                    segmentation["min_duration_off"] = float(args.segmentation_min_duration_off)
                if segmentation:
                    inst["segmentation"] = segmentation

                if args.embedding_exclude_overlap is not None:
                    inst["embedding_exclude_overlap"] = bool(int(args.embedding_exclude_overlap))

                if inst:
                    pipeline.instantiate(inst)
            except Exception:
                pass

        diarization = pipeline(audio_path)
        if args.min_speakers is not None or args.max_speakers is not None:
            diarization = pipeline(
                audio_path,
                min_speakers=int(args.min_speakers) if args.min_speakers is not None else None,
                max_speakers=int(args.max_speakers) if args.max_speakers is not None else None,
            )
        result = _assign_speakers_from_annotation(diarization, result)

    srt_text = _segments_to_srt(result.get("segments", []))
    try:
        from io import StringIO

        if diarization is not None:
            sio = StringIO()
            diarization.write_rttm(sio)
            rttm_text = sio.getvalue()
        elif diarization_segments is not None:
            lines: List[str] = []
            uri = Path(audio_path).stem
            for seg in diarization_segments:
                start = float(seg["start"])
                dur = max(0.0, float(seg["end"]) - start)
                spk = str(seg["speaker"])
                lines.append(f"SPEAKER {uri} 1 {start:.3f} {dur:.3f} <NA> <NA> {spk} <NA> <NA>")
            rttm_text = "\n".join(lines) + ("\n" if lines else "")
        else:
            rttm_text = ""
    except Exception:
        rttm_text = ""

    out_json = out_dir / f"{Path(audio_path).stem}.whisperx.json"
    out_srt = out_dir / f"{Path(audio_path).stem}.whisperx.srt"
    diarize_tag = args.diarize_model.replace("/", "--")
    out_rttm = out_dir / f"{Path(audio_path).stem}.diarization.{diarize_tag}.rttm"

    payload: Dict[str, Any] = {
        "audio": audio_path,
        "output_dir": str(out_dir.resolve()),
        "cache": {
            "model_root": str(model_root),
            "HF_HOME": os.environ.get("HF_HOME"),
            "HF_HUB_CACHE": os.environ.get("HF_HUB_CACHE"),
            "TORCH_HOME": os.environ.get("TORCH_HOME"),
            "PYANNOTE_CACHE": os.environ.get("PYANNOTE_CACHE"),
        },
        "whisperx": {
            "model": args.model,
            "device": args.device,
            "compute_type": args.compute_type,
            "batch_size": int(args.batch_size),
            "language": result.get("language"),
        },
        "segments": _to_jsonable(result.get("segments")),
        "word_segments": _to_jsonable(result.get("word_segments")),
        "diarization": {
            "model": args.diarize_model,
            "clustering_threshold": args.clustering_threshold,
            "community1": {
                "clustering_threshold": args.community1_clustering_threshold,
                "clustering_Fa": args.community1_clustering_Fa,
                "clustering_Fb": args.community1_clustering_Fb,
                "segmentation_threshold": args.community1_segmentation_threshold,
                "segmentation_min_duration_off": args.community1_segmentation_min_duration_off,
                "embedding_exclude_overlap": args.community1_embedding_exclude_overlap,
            },
        },
    }

    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_srt.write_text(srt_text, encoding="utf-8")
    if rttm_text:
        out_rttm.write_text(rttm_text, encoding="utf-8")

    print(f"Wrote: {out_json}")
    print(f"Wrote: {out_srt}")
    if rttm_text:
        print(f"Wrote: {out_rttm}")
    print(f"Cache root: {model_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
