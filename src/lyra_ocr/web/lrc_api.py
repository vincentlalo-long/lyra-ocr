"""LRC generation, cue inspection, and download endpoints."""

from __future__ import annotations

import json
import logging
import mimetypes
import re
from http import HTTPStatus
from pathlib import Path
from typing import Any

from lyra_ocr.lyric.build import build_lrc_from_artifacts, build_lrc_from_video
from lyra_ocr.lyric.export import (
    cue_words_match_text,
    format_lrc_timestamp,
    write_cues_json,
    write_lrc,
    write_lrc_layers,
)

from lyra_ocr.lyric.models import LrcMetadata, LyricCue, ReferenceConfig
from lyra_ocr.web.base import _safe_resolve

logger = logging.getLogger(__name__)

_ALLOWED_MEDIA_SUFFIXES = frozenset({
    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v",
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus",
})


def _safe_layer_lrc_text(raw_path: str, root: Path) -> tuple[str, str]:
    """Resolve layer path inside workspace before reading LRC text."""
    if not raw_path:
        return "", ""
    resolved = _safe_resolve(raw_path, root)
    if resolved is None:
        return "", ""
    l_text = ""
    if resolved.is_file():
        try:
            l_text = resolved.read_text(encoding="utf-8")
        except Exception:
            l_text = ""
    return str(resolved), l_text


def _resolve_cues_json_for_lrc(target: Path) -> Path:
    direct = target.with_suffix(".cues.json")
    if direct.is_file():
        return direct
    base_stem = re.sub(r"\.[A-Za-z]{2,3}(?:-[A-Za-z0-9]+)?(?:-\d+)?$", "", target.stem)
    if base_stem and base_stem != target.stem:
        candidate = target.parent / f"{base_stem}.cues.json"
        if candidate.is_file():
            return candidate
    candidates = list(target.parent.glob("*.cues.json"))
    if len(candidates) == 1:
        return candidates[0]
    return direct


class LrcAPIMixin:
    """API endpoints for LRC Studio."""

    def _handle_post_lrc_generate(self) -> None:
        content_len = int(self.headers.get("Content-Length", 0))
        if content_len == 0:
            self._send_error("Empty request body", 400)
            return

        body_raw = self.rfile.read(content_len).decode("utf-8")
        try:
            payload = json.loads(body_raw)
        except json.JSONDecodeError:
            self._send_error("Invalid JSON body", 400)
            return
        if not isinstance(payload, dict):
            self._send_error("Invalid JSON body: expected an object", 400)
            return

        enable_asr = payload.get("enable_asr", ReferenceConfig.enable_asr)
        enable_audio_align = payload.get("enable_audio_align", ReferenceConfig.enable_audio_align)
        for option, value in (("enable_asr", enable_asr), ("enable_audio_align", enable_audio_align)):
            if not isinstance(value, bool):
                self._send_error(f"{option} must be a JSON boolean", 400)
                return

        video_path = str(payload.get("video_path", "")).strip()
        art_dir_str = str(payload.get("artifact_dir", "")).strip()
        out_lrc_str = str(payload.get("out_lrc", "")).strip()

        fps = float(payload.get("fps", 1.0))
        tracker = str(payload.get("tracker", "bytetrack")).strip()
        correct_method = str(payload.get("correct_method", "consensus")).strip()
        include_review = bool(payload.get("include_review", False))
        refine = bool(payload.get("refine", False))
        offset_ms = int(payload.get("offset_ms", 0))
        title = str(payload.get("title", "")).strip()
        artist = str(payload.get("artist", "")).strip()
        force = bool(payload.get("force", False))
        use_reference = bool(payload.get("use_reference", False))
        no_caption_fallback = bool(payload.get("no_caption_fallback", False))
        enhanced = bool(payload.get("enhanced", False))
        use_ml_structured = bool(payload.get("use_ml_structured", False))
        use_vlm_hybrid = bool(payload.get("use_vlm_hybrid", False))
        reference_config = ReferenceConfig(
            enable_asr=enable_asr,
            enable_audio_align=enable_audio_align,
            vocal_lang=str(payload.get("vocal_lang") or "").strip() or "auto",
        )
        reference_path_str = str(payload.get("reference_path", "")).strip()

        source_url = str(payload.get("source_url", "")).strip()

        root = self._workspace_root()

        reference_text = ""
        if reference_path_str:
            ref_target = _safe_resolve(reference_path_str, root)
            if not ref_target or not ref_target.is_file():
                self._send_error(f"Reference lyrics file not found: {reference_path_str}", 404)
                return
            reference_text = ref_target.read_text(encoding="utf-8", errors="replace")

        try:
            # Case 1: Build from existing artifacts
            if art_dir_str:
                resolved_art = _safe_resolve(art_dir_str, root)
                if not resolved_art or not resolved_art.is_dir():
                    self._send_error(f"Artifact directory not found: {art_dir_str}", 404)
                    return
                if not out_lrc_str:
                    out_lrc = resolved_art / f"{resolved_art.name}.lrc"
                else:
                    out_lrc = _safe_resolve(out_lrc_str, root)
                    if out_lrc is None:
                        self._send_error(f"Invalid output path outside workspace: {out_lrc_str}", 400)
                        return

                result = build_lrc_from_artifacts(
                    resolved_art,
                    out_lrc,
                    include_review=include_review,
                    correct_method=correct_method,
                    offset_ms=offset_ms,
                    refine=refine,
                    title=title,
                    artist=artist,
                    video_path=video_path or None,
                    force=force,
                    reference_text=reference_text or None,
                    use_online_reference=use_reference,
                    no_caption_fallback=no_caption_fallback,
                    reference_config=reference_config,
                    source_url=source_url or None,
                    enhanced=enhanced,
                    use_ml_structured=use_ml_structured,
                    use_vlm_hybrid=use_vlm_hybrid,
                )
            # Case 2: Build from video path or URL
            elif video_path:
                if video_path.startswith(("http://", "https://")):
                    source_url = source_url or video_path
                    from lyra_ocr.video.downloader import download_video

                    dl_dir = root / "outputs" / "downloads"
                    dl_dir.mkdir(parents=True, exist_ok=True)
                    logger.info("Downloading video from URL: %s", video_path)
                    dl_info = download_video(video_path, str(dl_dir), max_height=1080)
                    if not isinstance(dl_info, dict) or not dl_info.get("video_path"):
                        raise RuntimeError("Video download did not return a file path")
                    resolved_vid = Path(dl_info["video_path"])
                    if not title and dl_info.get("title"):
                        title = dl_info["title"]
                else:
                    resolved_vid = _safe_resolve(video_path, root)
                    if not resolved_vid or not resolved_vid.is_file():
                        self._send_error(f"Video file not found: {video_path}", 404)
                        return
                if not out_lrc_str:
                    out_dir = root / "outputs" / resolved_vid.stem
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_lrc = out_dir / f"{resolved_vid.stem}.lrc"
                else:
                    out_lrc = _safe_resolve(out_lrc_str, root)
                    if out_lrc is None:
                        self._send_error(f"Invalid output path outside workspace: {out_lrc_str}", 400)
                        return

                result = build_lrc_from_video(
                    resolved_vid,
                    out_lrc,
                    artifacts_dir=out_lrc.parent,
                    fps=fps,
                    tracker=tracker,
                    include_review=include_review,
                    correct_method=correct_method,
                    offset_ms=offset_ms,
                    refine=refine,
                    title=title,
                    artist=artist,
                    force=force,
                    reference_text=reference_text or None,
                    use_online_reference=use_reference,
                    no_caption_fallback=no_caption_fallback,
                    reference_config=reference_config,
                    source_url=source_url or None,
                    enhanced=enhanced,
                    use_ml_structured=use_ml_structured,
                    use_vlm_hybrid=use_vlm_hybrid,
                )
            else:
                self._send_error("Either 'video_path' or 'artifact_dir' is required", 400)
                return

            # Read back generated files
            out_lrc_path = Path(result["out_lrc"])
            lrc_text = out_lrc_path.read_text(encoding="utf-8") if out_lrc_path.is_file() else ""
            cues_json_path = Path(result["out_cues_json"])
            cues_data = json.loads(cues_json_path.read_text(encoding="utf-8")) if cues_json_path.is_file() else {}

            raw_layers = cues_data.get("layers") or result.get("layers", [])
            primary_lang = cues_data.get("primary_lang") or result.get("primary_lang", "")
            layers_with_text: list[dict[str, Any]] = []
            for l in raw_layers:
                l_path_str, l_text = _safe_layer_lrc_text(str(l.get("path", "")), root)
                layers_with_text.append({
                    "layer_id": l.get("layer_id"),
                    "lang": l.get("lang", "und"),
                    "path": l_path_str,
                    "n_cues": l.get("n_cues", 0),
                    "lrc_text": l_text,
                })

            self._send_json({
                "ok": True,
                "video_id": result.get("video_id", ""),
                "out_lrc": str(out_lrc_path),
                "out_cues_json": str(cues_json_path),
                "video_path": result.get("video_path", ""),
                "lrc_text": lrc_text,
                "cues": cues_data.get("cues", []),
                "metadata": cues_data.get("metadata", {}),
                "n_cues": result.get("n_cues", 0),
                "n_skipped": result.get("n_skipped", 0),
                "review_required": result.get("review_required", 0),
                "reference_source": result.get("reference_source", ""),
                "n_reference_matches": result.get("n_reference_matches", 0),
                "n_reference_gap_fills": result.get("n_reference_gap_fills", 0),
                "reference_warnings": result.get("reference_warnings", []),
                "layers": layers_with_text,
                "primary_lang": primary_lang,
                "cached": bool(result.get("cached", False)),
                "skipped": result.get("skipped", []),
                "ml_structured_metrics": result.get("ml_structured_metrics"),
                "vlm_hybrid": result.get("vlm_hybrid"),
            })

        except Exception as exc:
            logger.exception("Error generating LRC")
            self._send_error(f"LRC generation failed: {exc}", 500)

    def _handle_get_lrc(self, path_str: str) -> None:
        root = self._workspace_root()
        target = _safe_resolve(path_str, root)
        if not target or not target.is_file():
            self._send_error(f"File not found: {path_str}", 404)
            return

        if target.suffix == ".lrc":
            text = target.read_text(encoding="utf-8")
            cues_json = _resolve_cues_json_for_lrc(target)
            cues_data = json.loads(cues_json.read_text(encoding="utf-8")) if cues_json.is_file() else {}
            raw_layers = cues_data.get("layers", [])
            primary_lang = cues_data.get("primary_lang", "")
            layers_with_text = []
            selected_layer_id = None
            for l in raw_layers:
                l_path_str, l_text = _safe_layer_lrc_text(str(l.get("path", "")), root)
                l_path = Path(l_path_str) if l_path_str else None
                if l_path is not None and (
                    target.name == l_path.name
                    or (target.is_file() and l_path.is_file() and target.resolve() == l_path.resolve())
                ):
                    selected_layer_id = l.get("layer_id")
                layers_with_text.append({
                    "layer_id": l.get("layer_id"),
                    "lang": l.get("lang", "und"),
                    "path": l_path_str,
                    "n_cues": l.get("n_cues", 0),
                    "lrc_text": l_text,
                })
            self._send_json({
                "path": str(target),
                "lrc_text": text,
                "cues": cues_data.get("cues", []),
                "metadata": cues_data.get("metadata", {}),
                "video_path": cues_data.get("video_path", ""),
                "layers": layers_with_text,
                "primary_lang": primary_lang,
                "selected_layer_id": selected_layer_id,
            })
        elif target.name.endswith(".cues.json"):
            cues_data = json.loads(target.read_text(encoding="utf-8"))
            lrc_file = target.with_suffix("").with_suffix(".lrc")
            lrc_text = lrc_file.read_text(encoding="utf-8") if lrc_file.is_file() else ""
            raw_layers = cues_data.get("layers", [])
            primary_lang = cues_data.get("primary_lang", "")
            layers_with_text = []
            for l in raw_layers:
                l_path_str, l_text = _safe_layer_lrc_text(str(l.get("path", "")), root)
                layers_with_text.append({
                    "layer_id": l.get("layer_id"),
                    "lang": l.get("lang", "und"),
                    "path": l_path_str,
                    "n_cues": l.get("n_cues", 0),
                    "lrc_text": l_text,
                })
            self._send_json({
                "path": str(target),
                "lrc_text": lrc_text,
                "cues": cues_data.get("cues", []),
                "metadata": cues_data.get("metadata", {}),
                "video_path": cues_data.get("video_path", ""),
                "layers": layers_with_text,
                "primary_lang": primary_lang,
            })

        else:
            self._send_error("Expected .lrc or .cues.json file", 400)

    def _handle_get_media(self, path_str: str) -> None:
        """Stream a local media file with HTTP Range support for <video>."""
        root = self._workspace_root()
        target = _safe_resolve(path_str, root)
        if not target or not target.is_file():
            self._send_error(f"Media not found: {path_str}", 404)
            return
        if target.suffix.lower() not in _ALLOWED_MEDIA_SUFFIXES:
            self._send_error(f"Forbidden media type: {target.suffix}", 403)
            return

        mime_type, _ = mimetypes.guess_type(str(target))
        mime_type = mime_type or "application/octet-stream"
        size = target.stat().st_size
        if size == 0:
            self.send_response(200)
            self.send_header("Content-Type", mime_type)
            self.send_header("Content-Length", "0")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        start, end = 0, size - 1
        status = 200

        range_match = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range", "").strip())
        if range_match and size > 0:
            raw_start, raw_end = range_match.group(1), range_match.group(2)
            if raw_start:
                start = int(raw_start)
                if raw_end:
                    end = min(int(raw_end), size - 1)
            elif raw_end:
                start = max(0, size - int(raw_end))
            if start > end or start >= size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status = 206

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", mime_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()

        with open(target, "rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining > 0:
                chunk = handle.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                remaining -= len(chunk)

    def _handle_post_lrc_save(self) -> None:
        content_len = int(self.headers.get("Content-Length", 0))
        if content_len == 0:
            self._send_error("Empty request body", 400)
            return

        body_raw = self.rfile.read(content_len).decode("utf-8")
        try:
            payload = json.loads(body_raw)
        except json.JSONDecodeError:
            self._send_error("Invalid JSON body", 400)
            return
        if not isinstance(payload, dict):
            self._send_error("Invalid JSON body: expected an object", 400)
            return

        lrc_path_str = str(payload.get("out_lrc", "")).strip()
        if not lrc_path_str:
            self._send_error("Missing 'out_lrc' filepath", 400)
            return

        root = self._workspace_root()
        out_lrc = _safe_resolve(lrc_path_str, root)
        if out_lrc is None:
            self._send_error(f"Invalid output path outside workspace: {lrc_path_str}", 400)
            return
        lrc_text = payload.get("lrc_text")
        raw_cues = payload.get("cues")

        try:
            # If no cue list was sent, the raw text is the source of truth for out_lrc.
            if lrc_text is not None and not isinstance(raw_cues, list):
                out_lrc.parent.mkdir(parents=True, exist_ok=True)
                out_lrc.write_text(str(lrc_text), encoding="utf-8")

            # If cues list provided, rebuild and update .cues.json and .lrc
            if isinstance(raw_cues, list):
                cues: list[LyricCue] = []
                for c in raw_cues:
                    if not isinstance(c, dict):
                        continue
                    cue = LyricCue.from_dict(c)
                    if cue.words and (not cue.words_fit_span() or not cue_words_match_text(cue.text, cue.words)):
                        cue.words = []
                        cue.qa_flags = [flag for flag in cue.qa_flags if flag != "asr_word_aligned"]
                    if cue.timing.get("final_ms", cue.start_ms) != cue.start_ms or (
                        cue.timing.get("final_end_ms", cue.end_ms) != cue.end_ms
                    ):
                        cue.timing_source = "manual"
                    cues.append(cue)
                meta_dict = payload.get("metadata") or {}
                meta = LrcMetadata(
                    title=str(meta_dict.get("title", "")),
                    artist=str(meta_dict.get("artist", "")),
                    album=str(meta_dict.get("album", "")),
                    by=str(meta_dict.get("by", "Lyra OCR")),
                    offset_ms=int(meta_dict.get("offset_ms", 0)),
                )
                cues_json_path = _resolve_cues_json_for_lrc(out_lrc)
                existing_cues_data: dict[str, Any] = {}
                if cues_json_path.is_file():
                    try:
                        existing_cues_data = json.loads(cues_json_path.read_text(encoding="utf-8"))
                    except Exception:
                        pass

                if "enhanced" in payload and payload["enhanced"] is not None:
                    enhanced = bool(payload["enhanced"])
                elif existing_cues_data.get("enhanced") is not None:
                    enhanced = bool(existing_cues_data["enhanced"])
                else:
                    enhanced = bool((existing_cues_data.get("options") or {}).get("enhanced", False))
                preferred_lang = (
                    str(payload.get("preferred_lang") or "").strip()
                    or str(existing_cues_data.get("preferred_lang") or "").strip()
                )
                if not preferred_lang and isinstance(existing_cues_data.get("options"), dict):
                    cached_rc = existing_cues_data["options"].get("reference_config")
                    if isinstance(cached_rc, dict):
                        preferred_lang = str(cached_rc.get("vocal_lang") or "").strip()
                preferred_lang = preferred_lang or "auto"
                export_res = write_lrc_layers(
                    out_lrc,
                    cues,
                    meta,
                    enhanced=enhanced,
                    preferred_lang=preferred_lang,
                    consolidate=False,
                )
                exported_cues = export_res.get("cues", cues)
                layers_meta = export_res.get("layers", [])
                primary_lang = export_res.get("primary", {}).get("lang", "")

                video_path = str(payload.get("video_path") or existing_cues_data.get("video_path", ""))
                duration_ms = int(payload.get("duration_ms") or existing_cues_data.get("duration_ms", 0))
                tracker = str(payload.get("tracker") or existing_cues_data.get("tracker", ""))
                skipped = [s for s in (payload.get("skipped") or existing_cues_data.get("skipped") or []) if isinstance(s, dict)]
                options = dict(payload.get("options") or existing_cues_data.get("options") or {})
                options["enhanced"] = enhanced
                has_labels = bool(existing_cues_data.get("has_labels", False))
                reference_source = str(existing_cues_data.get("reference_source") or "")
                n_reference_matches = int(existing_cues_data.get("n_reference_matches") or 0)
                n_reference_gap_fills = int(existing_cues_data.get("n_reference_gap_fills") or 0)
                reference_warnings = list(existing_cues_data.get("reference_warnings") or [])

                write_cues_json(
                    cues_json_path,
                    exported_cues,
                    meta,
                    video_id=str(payload.get("video_id", existing_cues_data.get("video_id", out_lrc.stem))),
                    video_path=video_path,
                    duration_ms=duration_ms,
                    tracker=tracker,
                    skipped=skipped,
                    options=options,
                    has_labels=has_labels,
                    reference_source=reference_source,
                    n_reference_matches=n_reference_matches,
                    n_reference_gap_fills=n_reference_gap_fills,
                    reference_warnings=reference_warnings,
                    layers=layers_meta,
                    primary_lang=primary_lang,
                    enhanced=enhanced,
                    preferred_lang=preferred_lang,
                )

            self._send_json({"ok": True, "saved_to": str(out_lrc)})
        except Exception as exc:
            logger.exception("Error saving LRC")
            self._send_error(f"Failed to save LRC: {exc}", 500)
