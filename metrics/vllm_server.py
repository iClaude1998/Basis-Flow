"""A vLLM server on this machine, for the two judges that are vision-language models."""
from __future__ import annotations

import atexit
import ctypes
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from metrics.common import model


def start(repo, args, options, environment):
    """Serve a pinned model on a free local port and wait until it answers.  -> the API's base URL.

    The server is stopped when this process ends, also by Ctrl-C or ``kill``."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    command = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model(repo),
               "--served-model-name", repo, "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16",
               "--max-model-len", "8192", "--max-num-batched-tokens", "8192", "--enable-prefix-caching",
               "--gpu-memory-utilization", str(args.memory_fraction), "--seed", "42",
               "--disable-log-requests", *options]
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1"
    environment = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
                   "HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", **environment}
    log = Path(args.logs, f"vllm_{repo.split('/')[-1]}_{args.worker}.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))                 # run the exit handlers
    libc = ctypes.CDLL("libc.so.6")       # prctl(PR_SET_PDEATHSIG): stop a running server even if this process is
                                          # killed with -9; only a server that is still loading would then stay
    with open(log, "wb") as f:
        server = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL, stdout=f,
                                  stderr=subprocess.STDOUT, start_new_session=True,
                                  preexec_fn=lambda: libc.prctl(1, signal.SIGTERM))
    atexit.register(stop, server)
    print(f"[vllm] loading {repo} (log: {log})", flush=True)
    while True:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10):
                return f"http://127.0.0.1:{port}/v1"
        except OSError:                                   # not listening yet
            if server.poll() is not None:
                raise SystemExit(f"the vLLM server of {repo} stopped; see {log}") from None
            time.sleep(3)


def stop(server):
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, signal.SIG_IGN)                # the driver may repeat the request to stop
    for sig in (signal.SIGTERM, signal.SIGKILL):          # a server that is still loading ignores the first
        if server.poll() is None:
            os.killpg(server.pid, sig)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
