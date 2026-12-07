"""Latency benchmark of vn-groupchat-mvp Q4_K_M GGUF on a Kaggle Tesla T4 via Ollama."""
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["OLLAMA_HOST"] = "127.0.0.1:11434"

REPO_SHA = "dcc72259335ab3c7f0944f69df32768de3330f6d"
REPO_URL = "https://github.com/2tsoftwareapp/data-centric-ml-workflow.git"
# The dataset mount point differs between Kaggle images, so locate it.
DATASET = next(Path("/kaggle/input").rglob("vn-groupchat-mvp-Q4_K_M.gguf")).parent
WORK = Path("/kaggle/working")
REPO = WORK / "repo"
REPORT = WORK / "latency_report_ollama_t4.json"
MODEL_DIR = Path("/tmp/ollama-model")
MODEL_NAME = "vn-groupchat-mvp"


def sh(cmd, **kw):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)


sh("nvidia-smi")
sh("apt-get update -qq && apt-get install -y -qq zstd pciutils")
sh("curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.40.21 sh")
subprocess.run("pkill -x ollama", shell=True)
time.sleep(2)
serve = subprocess.Popen(["ollama", "serve"], stdout=open("/kaggle/working/ollama_serve.log", "w"), stderr=subprocess.STDOUT)
for _ in range(90):
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2).read()
        break
    except OSError:
        time.sleep(1)
else:
    raise RuntimeError("ollama did not become ready")

shutil.rmtree(MODEL_DIR, ignore_errors=True)
MODEL_DIR.mkdir(parents=True)
os.symlink(DATASET / "vn-groupchat-mvp-Q4_K_M.gguf", MODEL_DIR / "vn-groupchat-mvp-Q4_K_M.gguf")
shutil.copy(DATASET / "Modelfile", MODEL_DIR / "Modelfile")
sh(f"md5sum {MODEL_DIR}/vn-groupchat-mvp-Q4_K_M.gguf")
sh(f"ollama create {MODEL_NAME} -f Modelfile", cwd=MODEL_DIR)
sh("ollama --version")

shutil.rmtree(REPO, ignore_errors=True)
sh(f"git clone -q {REPO_URL} {REPO} && git -C {REPO} checkout -q {REPO_SHA} && git -C {REPO} rev-parse HEAD")

# One unmeasured warm-up: the first load takes longer than the benchmark's 30s timeout.
start = time.time()
body = ('{"model":"%s","prompt":"xin chao","stream":false,"keep_alive":"30m"}' % MODEL_NAME).encode()
urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body), timeout=900).read()
print(f"warm-up {time.time() - start:.1f}s", flush=True)
sh("ollama ps")

bench = (
    f"{sys.executable} -m scripts.deployer benchmark --backend ollama --model-name {MODEL_NAME} --seed 42 "
    f"--input examples/vn-groupchat-mvp/versions/v1.1.0/test.jsonl --output {REPORT} --limit 215 --target-p95-ms 1500"
)
# The CLI may exit non-zero when the latency gate fails; the report is still the result.
rc = subprocess.run(bench, shell=True, cwd=REPO).returncode
sh("ollama ps")
print(REPORT.read_text(encoding="utf-8"), flush=True)
print("BENCH_DONE rc=", rc, flush=True)
