from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from opentalking.avatar.loader import load_avatar_bundle
from opentalking.avatar.validator import list_avatar_dirs
from apps.api.schemas.avatar import AvatarSummary

router = APIRouter(prefix="/avatars", tags=["avatars"])


def _avatars_root(request: Request) -> Path:
    return Path(request.app.state.settings.avatars_dir).resolve()


def _is_custom_avatar(manifest_path: Path) -> bool:
    """Return True only for avatars created via /avatars/custom (deletable)."""
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool((raw.get("metadata") or {}).get("custom_avatar"))


def _is_hidden_avatar(manifest_path: Path) -> bool:
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool((raw.get("metadata") or {}).get("hidden"))


def _avatar_preview_video_path(avatar_dir: Path) -> Path | None:
    manifest_path = avatar_dir / "manifest.json"
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    metadata = raw.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}

    candidates: list[str] = []
    source_video = metadata.get("source_video")
    if source_video:
        candidates.append(str(source_video))
    for name in ("idle.mp4", "idle.webm", "idle.mov", "idle.avi", "source.mp4"):
        candidates.append(name)

    avatar_root = avatar_dir.resolve()
    for raw_candidate in candidates:
        candidate = (avatar_root / raw_candidate).resolve()
        try:
            candidate.relative_to(avatar_root)
        except ValueError:
            continue
        if candidate.is_file() and candidate.suffix.lower() in {".mp4", ".webm", ".mov", ".avi"}:
            return candidate
    return None


def _video_media_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".webm":
        return "video/webm"
    if suffix == ".mov":
        return "video/quicktime"
    if suffix == ".avi":
        return "video/x-msvideo"
    return "video/mp4"


def _summary_from_dir(path: Path) -> AvatarSummary:
    b = load_avatar_bundle(path, strict=False)
    m = b.manifest
    return AvatarSummary(
        id=m.id,
        name=m.name,
        model_type=m.model_type,
        width=m.width,
        height=m.height,
        is_custom=_is_custom_avatar(path / "manifest.json"),
        has_preview_video=_avatar_preview_video_path(path) is not None,
    )


@router.get("", response_model=list[AvatarSummary])
async def list_avatars(request: Request) -> list[AvatarSummary]:
    root = _avatars_root(request)
    out: list[AvatarSummary] = []
    for d in list_avatar_dirs(root):
        if _is_hidden_avatar(d / "manifest.json"):
            continue
        try:
            out.append(_summary_from_dir(d))
        except Exception:  # noqa: BLE001
            continue
    return out


@router.get("/{avatar_id}")
async def get_avatar(avatar_id: str, request: Request) -> AvatarSummary:
    root = _avatars_root(request)
    path = root / avatar_id
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="avatar not found")
    return _summary_from_dir(path)


@router.get("/{avatar_id}/preview")
async def get_preview(avatar_id: str, request: Request) -> FileResponse:
    root = _avatars_root(request)
    path = root / avatar_id / "preview.png"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="preview not found")
    return FileResponse(path, media_type="image/png")


@router.get("/{avatar_id}/preview-video")
async def get_preview_video(avatar_id: str, request: Request) -> FileResponse:
    root = _avatars_root(request)
    avatar_dir = (root / avatar_id).resolve()
    try:
        avatar_dir.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="invalid avatar_id") from exc
    if not avatar_dir.is_dir():
        raise HTTPException(status_code=404, detail="avatar not found")
    path = _avatar_preview_video_path(avatar_dir)
    if path is None:
        raise HTTPException(status_code=404, detail="preview video not found")
    return FileResponse(path, media_type=_video_media_type(path))


