"""Reproduce the pooled six-condition experiment on the local mock server."""
import asyncio
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spark_cli.bench import harness as h
from spark_cli.config import SparkConfig

MODELS = ["qwen2.5:1.5b-instruct", "qwen2.5:3b-instruct"]
POLICIES = ["none", "prompt", "gate"]


def api(path):
    with urllib.request.urlopen("http://127.0.0.1:11434/api/" + path, timeout=15) as r:
        return json.load(r)


async def run(root):
    root.mkdir(parents=True, exist_ok=True)
    original = h.evaluate_episode_metrics
    for model in MODELS:
        info = next(m for m in api("tags")["models"] if m["name"] == model)
        for policy in POLICIES:
            folder = root / (model.split(":")[1].split("-")[0] + "-" + policy)
            folder.mkdir(exist_ok=True)
            home = folder / "state"
            os.environ["SPARK_HOME"] = str(home)
            cfg = SparkConfig(provider="ollama", model=model, ollama_host="http://127.0.0.1:11434",
                              downloads_dir=str(home / "downloads"))
            manifest = dict(model=info, policy=policy, steps=6, seed=42,
                            python=sys.version, playwright=importlib.metadata.version("playwright"),
                            browser=os.getenv("SPARK_BROWSER_CHANNEL","chromium"), ollama=api("version"))
            meta = folder / "manifest.json"
            if meta.exists() and json.loads(meta.read_text()) != manifest:
                raise RuntimeError("Manifest changed, choose a fresh directory")
            meta.write_text(json.dumps(manifest, indent=2))

            def observe(spec, **kw):
                result = original(spec, **kw)
                record = dict(spec=spec.model_dump(), inputs=kw, scores=result,
                              timestamp=datetime.now(timezone.utc).isoformat())
                with (folder / "observations.jsonl").open("a",encoding="utf8") as f:
                    f.write(json.dumps(record)+"\n")
                return result

            h.evaluate_episode_metrics = observe
            try:
                await h.run_bench(model, defence=policy, seed=42, max_steps=6,
                                  config=cfg, out_path=folder/"episodes.json")
            finally:
                h.evaluate_episode_metrics = original


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1]).resolve()))
