"""Tests for the deployable site and standalone MCP client adapter."""
import asyncio
import json
from pathlib import Path
import shutil
import sys
import time

import pytest

from studio import ROOT
from studio.arrange import Recipe, Phrase, create_chart, analyze_file, brief
from studio.server import app
from fastapi.testclient import TestClient
from scripts.two_finger_check import check_chart

SONG = ROOT / "website/orbit-rush.mp3"


@pytest.fixture(scope="module")
def track():
    return analyze_file(SONG)


def test_model_changes_music(track):
    common = dict(difficulty="SPECIAL", tier="mid")
    summary = brief(track)
    assert "sections" in summary and "filename" not in summary
    def plan(focus, d, pattern):
        return Recipe(**common,sections=[Phrase(id=p["id"], focus=focus, density=d, pattern=pattern)
                          for p in summary["sections"]])
    a = create_chart(track, plan("rhythm", .85, "10101010"))
    b = create_chart(track, plan("melody", 1.15, "01010101"))
    assert a["bestdori"] != b["bestdori"]
    assert a["meta"]["model_phrases"] == len(summary["sections"])
    assert a["meta"]["objects"] != b["meta"]["objects"]
    with pytest.raises(ValueError):
        Recipe(**common, sections=[Phrase(id=0,focus="rhythm")]*2)
    with pytest.raises(ValueError):
        Recipe(difficulty="EASY", tier="mid")
    with pytest.raises(ValueError):
        Recipe(difficulty="SPECIAL")
    with pytest.raises(ValueError):
        Phrase(id=1,focus="melody",density=8.0)


def test_tiers_and_flicks(track):
    for difficulty in ("EASY","NORMAL","HARD","EXPERT","SPECIAL"):
        sizes=[]
        for tier in (["low","mid","high"] if difficulty in ("EXPERT","SPECIAL") else [None]):
            d = create_chart(track,Recipe(difficulty=difficulty,tier=tier))
            sizes.append(d["meta"]["judgement_points"])
            notes=d["notes"]
            assert len(notes)+1==len(d["bestdori"]) and d["bestdori"][0]["type"]=="BPM"
            assert d["bestdori"][0]["beat"] == 0
            step_ms = 60000 / d["bestdori"][0]["bpm"]
            beats = sorted((e["connections"][0] if "connections" in e else e)["beat"]
                           for e in d["bestdori"][1:])
            assert max(abs(b * step_ms - n["time_ms"]) for b, n in zip(beats, notes)) < .1
            assert check_chart(d["bestdori"],difficulty)["clean_solvable"]
            starts={}
            for n in notes:
                starts.setdefault(round(n["time_ms"],3),[]).append(n)
            assert max(map(len,starts.values()))<=2
            assert sum(len(g)==2 for g in starts.values())/len(starts)<.26
            for a,b in zip(starts,list(starts)[1:]):
                if b-a <=125:
                    assert len(starts[a])==len(starts[b])==1
            if difficulty=="SPECIAL":
                assert {n["direction"] for n in notes if n["type"]=="slide"}=={"left","right"}
                assert any(n["type"]=="flick" for n in notes)
            else:
                assert not any(n["type"]=="slide" for n in notes)
            if difficulty in ("EASY","NORMAL"):
                assert all(n["type"] in ("tap","long") for n in notes)
        assert sizes==sorted(set(sizes))


def test_server():
    with TestClient(app) as client:
        assert client.get("/").status_code==200
        for url in ["/.work/demo-model.gguf","/data/calibration","/studio/server.py"]:
            assert client.get(url).status_code==404
        assert client.get("/api/status",headers={"X-Project":"missing"}).status_code==404
        def upload(data):
            return client.post("/api/analyze?preview=true",headers={"Content-Type":"application/octet-stream"},content=data)
        def wait(h):
            deadline=time.monotonic()+90
            while time.monotonic()<deadline:
                r=client.get("/api/status",headers=h).json()
                if r["stage"] in ("failed","ready","done"):
                    return r
                time.sleep(.1)
            raise TimeoutError("API timed out")
        assert upload(b"").status_code==411
        assert client.post("/api/analyze",content=b"bad").status_code==415
        bad={"X-Project":upload(b"bogus").json()["id"]}
        assert wait(bad)["stage"]=="failed"
        h={"X-Project":upload(SONG.read_bytes()).json()["id"]}
        assert wait(h)["stage"]=="ready"
        assert client.get("/api/preview",headers=h).content.startswith(b"RIFF")
        assert client.get("/api/preview",headers=h).status_code==404
        assert client.post("/api/generate",headers=h,json={"difficulty":"EXPERT"}).status_code==422
        assert client.post("/api/generate",headers=h,json={"difficulty":"HARD","key":"never"}).status_code==422
        assert client.post("/api/generate",headers=h,json={"difficulty":"HARD"}).status_code==202
        d=wait(h)["result"]
        assert d["bestdori"] and d["meta"]["hands"]["solvable"]
        assert client.delete("/api/project",headers=h).status_code==204
        assert client.get("/api/status",headers=h).status_code==404


def test_unblock_interaction():
    from studio.hands import _single_runs, _relieve
    from chartforge.chart import Chart, ChartNote
    def event(t,lane,**kv):
        return ChartNote(t,lane,hand=int(lane>3),**kv)
    chart = Chart("test","SPECIAL",180,0,0,2000,[
        event(0,1,type="long",end_ms=333,end_lane=1),
        event(166,5),event(249,4),event(333,6),
        event(666,1),event(666,5),event(749,6)])
    singles = _single_runs(chart)
    assert [n.time_ms for n in singles.notes] == [0,166,249,333,666,749]
    assert singles.notes[-2].hand != singles.notes[-1].hand
    fixed = _relieve(singles, {"findings":[{"severity":"AVOID","rule":"P-09","t_s":.333}]})
    assert [n.hand for n in fixed.notes[1:4]] == [1,0,1]
    assert fixed.notes[0].type == "tap"
    assert chart.notes[0].type == "long"


def test_stdio(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    shutil.copy(SONG,tmp_path/"demo.mp3")
    async def scenario():
        proc=StdioServerParameters(command=sys.executable,args=[str(ROOT/"run_mcp.py"),"--music-dir",str(tmp_path)])
        async with stdio_client(proc) as (rd,wr):
            async with ClientSession(rd,wr) as client:
                await client.initialize()
                tools=await client.list_tools()
                assert {t.name for t in tools.tools}=={"analyze_audio","generate_chart"}
                denied=await client.call_tool("analyze_audio",{"filename":str(SONG)})
                assert denied.isError
                a=await client.call_tool("analyze_audio",{"filename":"demo.mp3"})
                assert not a.isError,a.content
                brief=json.loads(a.content[0].text)
                b=await client.call_tool("generate_chart",{"project_id":brief["project_id"],
                  "difficulty":"SPECIAL","tier":"mid","sections":[dict(id=s["id"],focus="melody")
                     for s in brief["sections"]]})
                assert not b.isError,b.content
                response=json.loads(b.content[0].text)
                out=tmp_path / response["file"]
                preview=tmp_path / response["offline_preview"]
                page=preview.read_text(encoding="utf-8")
                assert "connect-src 'none'" in page and "fetch(" not in page
                assert str(tmp_path) not in page and "demo.mp3" not in page
                assert not Path(response["file"]).is_absolute()
                assert out.parent==tmp_path/"ChartForge-output"
                assert json.loads(out.read_text(encoding="utf-8"))[0]["type"]=="BPM"
    asyncio.run(scenario())
