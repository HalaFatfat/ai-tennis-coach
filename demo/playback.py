"""Optional playback proxy, published only after source timeline verification."""

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

from demo.annotation_session import probe_video, source_sha256


def prepare_preview(video, stage, ffprobe, ffmpeg=None):
    """Return preview provenance or an explanation for using the original."""
    probe = str(ffprobe)
    path = stage / "preview.mp4"
    try:
        stream = json.loads(subprocess.check_output(
            [probe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=codec_name,pix_fmt,time_base:format=format_name", "-of", "json", str(video)],
            text=True, timeout=30))
        info = stream["streams"][0]
        codec = info["codec_name"]
        if codec == "h264" and info.get("pix_fmt") == "yuv420p" and Path(video).suffix.lower() in {".mp4", ".m4v"}:
            return dict(status="original_compatible", source_codec=codec)
        sibling = Path(probe).with_name("ffmpeg" + Path(probe).suffix)
        executable = shutil.which(str(ffmpeg)) if ffmpeg else (
            str(sibling) if sibling.is_file() else shutil.which("ffmpeg"))
        if executable is None:
            raise FileNotFoundError("FFmpeg executable unavailable")
        source = probe_video(video, probe)
        timescale = Fraction(info["time_base"]).denominator
        args = ["-nostdin", "-v", "error", "-n", "-copyts", "-i", str(video), "-map", "0:v:0",
                "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "0", "-fps_mode", "passthrough",
                "-enc_time_base", "demux", "-video_track_timescale", str(timescale), "-movflags", "+faststart"]
        subprocess.run([executable, *args, str(path)], check=True, capture_output=True, text=True, timeout=900)
        preview = probe_video(path, probe)
        if preview.fingerprint != source.fingerprint:
            raise ValueError("Preview frame PTS, stream start or terminal boundary differs from source")
        return dict(status="verified", path=path.name, sha256=source_sha256(path), source_codec=codec,
                    frame_count=len(source.timestamps), timeline_fingerprint=source.fingerprint,
                    executable=executable, arguments=args, codec="h264", audio=False)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as error:
        path.unlink(missing_ok=True)
        diagnostic = getattr(error, "stderr", None)
        return dict(status="unavailable", reason=(diagnostic or str(error)).strip())
