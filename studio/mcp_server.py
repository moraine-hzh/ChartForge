"""Local MCP plugin. The client supplies its own model, no second AI call."""
from __future__ import annotations

import argparse
import json
import secrets
from pathlib import Path, PureWindowsPath
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from .arrange import EXT, Difficulty, Phrase, Recipe, Tier, analyze_file, brief, create_chart
from .offline import make_preview

mcp = FastMCP("邦多利谱面生成器", instructions=(
    "Only analyze user-selected audio in the configured music directory. "
    "Use analyze_audio first, arrange each section from its returned features, "
    "then call generate_chart with the project ID and your arrangements."))
music: Path
current = {}


def safe_source(filename: str) -> Path:
    # Reject absolute paths, Windows device/UNC paths and parent traversal
    # before touching the filesystem. Only allow local, ordinary audio files.
    win = PureWindowsPath(filename)
    if (not filename or len(filename)>1024 or win.anchor or ":" in filename or
            ".." in win.parts or "\x00" in filename):
        raise ValueError("请使用音乐目录内的相对文件名。")
    cursor = music
    for part in Path(filename).parts:
        cursor /= part
        if cursor.is_symlink() or getattr(cursor,"is_junction",lambda:False)():
            raise ValueError("音乐目录内不支持链接。")
    path = (music / filename).resolve()
    if not path.is_relative_to(music) or not path.is_file() or path.suffix.lower() not in EXT:
        raise ValueError("请指定授权音乐目录中的音频文件。")
    return path


@mcp.tool()
def analyze_audio(filename: str, bpm: Annotated[float, Field(ge=60,le=250)] | None = None) -> dict:
    """Analyze a file relative to the selected music directory. No cloud upload.
    bpm is an optional manual override. Replaces the current session's prior analysis.
    Each section has seconds, onset rate, pitched and sustained fractions, and eight
    relative eighth-note accent strengths (0-9). Use these to plan the chart.
    """
    source = safe_source(filename)
    track = analyze_file(source, bpm)
    project = secrets.token_hex(12)
    current.clear()
    current[project] = (source, track)
    return {"project_id":project, **brief(track)}


@mcp.tool()
def generate_chart(project_id: str, difficulty: Difficulty, sections: list[Phrase] | None = None,
                   tier: Tier | None = None) -> dict:
    """Write a Bestdori JSON array. Use low/mid/high tier only for EXPERT or SPECIAL.
    Omit sections to use the built-in local model. For a custom arrangement,
    make one section per id. Choose focus rhythm/melody/sustain/balanced, density
    0.75 to 1.25 and an eight-character binary pattern of preferred eighth-note
    accents, e.g. 10101010. The engine aligns to detected onsets and checks both hands.
    """
    if project_id not in current:
        raise ValueError("先调用 analyze_audio 分析这首歌。")
    source, track = current[project_id]
    sections = sections or []
    if sections and {p.id for p in sections} != set(range(len(brief(track)["sections"]))):
        raise ValueError("请为分析结果中的每一段提供编排。")
    recipe = Recipe(difficulty=difficulty, tier=tier, sections=sections)
    data = create_chart(track, recipe)
    folder = music / "ChartForge-output"
    if folder.is_symlink() or getattr(folder,"is_junction",lambda:False)():
        raise ValueError("请使用普通输出目录。")
    folder = folder.resolve()
    if not folder.is_relative_to(music):
        raise ValueError("输出目录必须位于音乐目录内。")
    folder.mkdir(exist_ok=True)
    name = "-".join(filter(None,["ChartForge", difficulty, tier, secrets.token_hex(4)]))
    out = folder / (name + ".bestdori.json")
    preview = folder / (name + ".html")
    offline_page = make_preview(data)
    with out.open("x", encoding="utf-8") as f:
        json.dump(data["bestdori"], f, ensure_ascii=False, allow_nan=False)
    with preview.open("x", encoding="utf-8") as f:
        f.write(offline_page)
    current.clear()
    return {"file":out.relative_to(music).as_posix(),
            "offline_preview":preview.relative_to(music).as_posix(), **data["meta"]}


def main():
    global music
    p = argparse.ArgumentParser()
    p.add_argument("--music-dir", type=Path, required=True)
    base = p.parse_args().music_dir
    if str(base).startswith(("\\\\","//")):
        p.error("请选择本机上的普通音乐文件夹。")
    music = base.resolve(strict=True)
    if not music.is_dir() or music.parent == music or music == Path.home().resolve():
        p.error("请选择具体的音乐文件夹。")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
