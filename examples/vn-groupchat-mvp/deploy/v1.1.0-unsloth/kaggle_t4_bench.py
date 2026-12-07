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
GGUF_MD5 = "e1be072ff9b6447c39aa8e2874350e7b"
# Loopback requests must not go through HTTP(S)_PROXY.
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def sh(cmd, **kw):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)


sh("nvidia-smi")
sh("apt-get update -qq && apt-get install -y -qq zstd pciutils")
sh("curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.40.21 sh")
subprocess.run("pkill -x ollama", shell=True)
time.sleep(2)
# Left running after the cell; the Kaggle session owns the process.
subprocess.Popen(["ollama", "serve"], stdout=open("/kaggle/working/ollama_serve.log", "w"), stderr=subprocess.STDOUT)
for _ in range(90):
    try:
        LOCAL.open("http://127.0.0.1:11434/api/tags", timeout=2).read()
        break
    except OSError:
        time.sleep(1)
else:
    raise RuntimeError("ollama did not become ready")

shutil.rmtree(MODEL_DIR, ignore_errors=True)
MODEL_DIR.mkdir(parents=True)
os.symlink(DATASET / "vn-groupchat-mvp-Q4_K_M.gguf", MODEL_DIR / "vn-groupchat-mvp-Q4_K_M.gguf")
shutil.copy(DATASET / "Modelfile", MODEL_DIR / "Modelfile")
md5 = subprocess.check_output(["md5sum", str(DATASET / "vn-groupchat-mvp-Q4_K_M.gguf")], text=True).split()[0]
if md5 != GGUF_MD5:
    raise RuntimeError(f"GGUF md5 {md5} != {GGUF_MD5}")
print("md5 ok", md5, flush=True)
sh(f"ollama create {MODEL_NAME} -f Modelfile", cwd=MODEL_DIR)
sh("ollama --version")

shutil.rmtree(REPO, ignore_errors=True)
sh(f"git clone -q {REPO_URL} {REPO} && git -C {REPO} checkout -q {REPO_SHA} && git -C {REPO} rev-parse HEAD")

# Preload: the cold load exceeds the benchmark's 30s request timeout. The benchmark
# adds its own warm-up query, so two requests in total are unmeasured.
start = time.time()
body = ('{"model":"%s","prompt":"xin chao","stream":false,"keep_alive":"30m"}' % MODEL_NAME).encode()
LOCAL.open(urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body), timeout=900).read()
print(f"warm-up {time.time() - start:.1f}s", flush=True)
ps = subprocess.check_output(["ollama", "ps"], text=True)
print(ps, flush=True)
if "100% GPU" not in ps:
    raise RuntimeError("model is not fully on the GPU")

bench = (
    f"{sys.executable} -m scripts.deployer benchmark --backend ollama --model-name {MODEL_NAME} --seed 42 "
    f"--input examples/vn-groupchat-mvp/versions/v1.1.0/test.jsonl --output {REPORT} --limit 215 --target-p95-ms 1500"
)
REPORT.unlink(missing_ok=True)
sh(bench, cwd=REPO)  # exits 0 even when the gate fails; see passed_gate
sh("ollama ps")
print(REPORT.read_text(encoding="utf-8"), flush=True)
print("BENCH_DONE", flush=True)
