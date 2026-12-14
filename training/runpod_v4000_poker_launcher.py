#!/usr/bin/env python3
"""
RunPod Zero-Idle GPU Launcher for AxiomWeave v4000 Poker Mastery
================================================================
Packages `v4000_poker_gpu_worker.py`, provisions a single RunPod GPU pod
(RTX 4090 preferred), runs CUDA training, downloads `.pt`, `.npz`, and
`v4000_poker_outputs.json`, and ALWAYS terminates the pod in `finally:`.
"""

import json
import os
import subprocess
import tarfile
import time
from pathlib import Path
import requests

OUT_DIR = Path(r"C:\Users\svillalobosgonzalez1\.gemini\antigravity\scratch\v4000_poker_coach_app\training")
SSH_KEY = Path.home() / ".ssh" / "google_compute_engine"


def load_runpod_key() -> str:
    env_val = os.environ.get("RUNPOD_API_KEY", "").strip()
    if env_val:
        return env_val
    for ep in (
        Path(r"C:\Users\svillalobosgonzalez1\.gemini\antigravity-ide\scratch\.env"),
        Path(r"C:\Users\svillalobosgonzalez1\.gemini\antigravity\scratch\.env"),
        Path(r"C:\Users\svillalobosgonzalez1\Documents\GitHub\automated-businesses\.env"),
    ):
        if ep.exists():
            for line in ep.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip().startswith("RUNPOD_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("RUNPOD_API_KEY not found.")


def graphql_telemetry(api_key: str) -> dict:
    q = "{ myself { id email clientBalance currentSpendPerHr pods { id name desiredStatus } } }"
    r = requests.post(f"https://api.runpod.io/graphql?api_key={api_key}", json={"query": q}, timeout=12).json()
    m = r.get("data", {}).get("myself", {})
    pods = m.get("pods") or []
    return {
        "user_id": m.get("id"),
        "email": m.get("email"),
        "client_balance_usd": round(float(m.get("clientBalance", 0.0)), 4),
        "active_pods": len(pods),
        "zero_idle_verified": len(pods) == 0,
    }


def run_ssh(ip: str, port: int, cmd: str, timeout: int = 300):
    return subprocess.run(
        [
            "ssh", "-i", str(SSH_KEY), "-p", str(port),
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=15", f"root@{ip}", cmd,
        ],
        capture_output=True, text=True, timeout=timeout,
    )


def main():
    import runpod
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    api_key = load_runpod_key()
    runpod.api_key = api_key

    tel_before = graphql_telemetry(api_key)
    print("[RunPod Telemetry Before]", json.dumps(tel_before), flush=True)

    bundle = OUT_DIR / "_v4000_poker_bundle.tar.gz"
    with tarfile.open(bundle, "w:gz") as tf:
        tf.add(OUT_DIR / "v4000_poker_gpu_worker.py", arcname="v4000_poker_gpu_worker.py")

    pod_id = None
    t_start = time.perf_counter()
    selected_gpu = ""
    gpu_hw = ""
    try:
        candidates = [
            "NVIDIA GeForce RTX 4090",
            "NVIDIA GeForce RTX 3090",
            "NVIDIA RTX A5000",
            "NVIDIA RTX A4000",
            "NVIDIA L4",
        ]
        pod = None
        for gtype in candidates:
            for ctype in ("SECURE", "COMMUNITY"):
                try:
                    pod = runpod.create_pod(
                        name="aw-v4000-poker-mastery",
                        image_name="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
                        gpu_type_id=gtype,
                        cloud_type=ctype,
                        gpu_count=1,
                        container_disk_in_gb=20,
                        volume_in_gb=0,
                        ports="22/tcp",
                        start_ssh=True,
                    )
                    if pod and pod.get("id"):
                        selected_gpu = f"{gtype} ({ctype})"
                        print(f"[RunPod] Allocated {selected_gpu} id={pod['id']}", flush=True)
                        break
                except Exception as e:
                    print(f"[RunPod] Skip {gtype}/{ctype}: {e}", flush=True)
            if pod and pod.get("id"):
                break
        if not pod or not pod.get("id"):
            raise RuntimeError("No RunPod GPU pod available.")
        pod_id = pod["id"]

        ip, port = None, None
        for _ in range(60):
            info = runpod.get_pod(pod_id)
            ports = ((info or {}).get("runtime") or {}).get("ports") or []
            ssh_p = next((p for p in ports if p.get("privatePort") == 22), None)
            if ssh_p and ssh_p.get("ip"):
                ip, port = ssh_p["ip"], int(ssh_p["publicPort"])
                probe = run_ssh(ip, port, "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", timeout=30)
                if probe.returncode == 0:
                    gpu_hw = probe.stdout.strip()
                    print(f"[RunPod] GPU Ready ({ip}:{port}): {gpu_hw}", flush=True)
                    break
            time.sleep(5)
        else:
            raise TimeoutError(f"Pod {pod_id} SSH timeout")

        subprocess.run(
            [
                "scp", "-i", str(SSH_KEY), "-P", str(port),
                "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                str(bundle), f"root@{ip}:/workspace/bundle.tar.gz",
            ],
            check=True, capture_output=True, text=True, timeout=120,
        )
        res = run_ssh(
            ip, port,
            "cd /workspace && tar -xzf bundle.tar.gz && python3 v4000_poker_gpu_worker.py",
            timeout=300,
        )
        print("[Remote STDOUT]\n" + res.stdout, flush=True)
        if res.stderr:
            print("[Remote STDERR]\n" + res.stderr, flush=True)
        if res.returncode != 0:
            raise RuntimeError(f"Remote execution failed with code {res.returncode}")

        for fn in ["v4000_poker_outputs.json", "v4000_poker_weights.pt", "v4000_poker_weights.npz"]:
            subprocess.run(
                [
                    "scp", "-i", str(SSH_KEY), "-P", str(port),
                    "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                    f"root@{ip}:/workspace/{fn}", str(OUT_DIR / fn),
                ],
                check=True, capture_output=True, text=True, timeout=120,
            )
        print("[RunPod] Downloaded poker outputs cleanly.", flush=True)
    finally:
        if pod_id:
            try:
                runpod.terminate_pod(pod_id)
                print(f"[RunPod] Terminated pod {pod_id}", flush=True)
            except Exception as e:
                print(f"[RunPod WARN] terminate_pod failed ({pod_id}): {e}", flush=True)
                requests.post(
                    f"https://api.runpod.io/graphql?api_key={api_key}",
                    json={"query": f'mutation {{ podTerminate(input: {{podId: "{pod_id}"}}) }}'},
                    timeout=15,
                )
        bundle.unlink(missing_ok=True)

    time.sleep(3)
    tel_after = graphql_telemetry(api_key)
    elapsed_wall = round(time.perf_counter() - t_start, 2)
    receipt = {
        "pod_id": pod_id,
        "selected_gpu": selected_gpu,
        "gpu_hardware": gpu_hw,
        "wall_seconds": elapsed_wall,
        "telemetry_before": tel_before,
        "telemetry_after": tel_after,
    }
    (OUT_DIR / "runpod_v4000_poker_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("[RunPod Telemetry After]", json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
