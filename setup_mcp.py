"""Local installation helper. Writes only inside the plugin folder."""
from pathlib import Path
import json, os, subprocess, sys, venv

base = Path(__file__).resolve().parent
def main():
    if sys.version_info < (3,11):
        raise SystemExit("Python 3.11 or 3.12 required.")
    chosen = input("输入单独的本机音乐目录，回车使用插件内 Music 文件夹\n> ").strip().strip('"')
    if chosen.startswith(("//","\\\\")):
        raise SystemExit("不支持网络路径。")
    folder = Path(chosen).expanduser() if chosen else base/"Music"
    if not chosen:
        folder.mkdir(exist_ok=True)
    folder = folder.resolve(strict=True)
    if not folder.is_dir() or folder == Path.home().resolve() or folder == folder.parent:
        raise SystemExit("请使用单独的音乐目录。")
    env=base/".venv"
    python=env/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    if not python.is_file():
        venv.EnvBuilder(with_pip=True).create(env)
    subprocess.run([str(python),"-m","pip","install","--disable-pip-version-check",
                    "-r",str(base/"studio/mcp-requirements.txt")],check=True)
    config={"mcpServers":{"chartforge":{"command":str(python),
          "args":[str(base/"run_mcp.py"),"--music-dir",str(folder)]}}}
    text=json.dumps(config,indent=2,ensure_ascii=False)
    path=base/"chartforge-config.json"
    path.write_text(text,encoding="utf-8")
    print("\n配置片段已生成，请合并到 AI 客户端的 MCP 配置。\n",path,"\n",text)
    print("把音频放在",folder,"，示例指令为「请用邦多利谱面生成器分析 demo.mp3，生成中档粉谱」。")

if __name__=="__main__":
    main()
