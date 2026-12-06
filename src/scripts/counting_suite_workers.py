"""Run a fixed four-rank experiment on the allocated ACP H100 nodes."""

import fcntl
import ipaddress
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(os.environ.get("TD_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
RESULT = ROOT / "results/final_suite"
SCRIPTS = ROOT / "src/scripts"
ALLOWED = {
    "counting_suite_workers.py",
    "train_counting.py",
    "score_counting_geneval.py",
    "score_counting_audit.py",
    "counting_public_geneval.py",
}
ENV_KEYS = (
    "PYTHONPATH",
    "LD_LIBRARY_PATH",
    "HPS_ROOT",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "TMPDIR",
    "XDG_CACHE_HOME",
    "HF_HOME",
    "TORCH_HOME",
    "TRITON_CACHE_DIR",
    "CUDA_CACHE_PATH",
    "MPLCONFIGDIR",
    "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION",
    "TOKENIZERS_PARALLELISM",
    "OMP_NUM_THREADS",
    "PYTHONDONTWRITEBYTECODE",
    "WANDB_MODE",
)


def write(path, value):
    temporary = path.with_suffix(".writing")
    temporary.write_text(json.dumps(value) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text())


def run_group(spec, rank, nodes, workspace, address):
    python = Path(spec["python"])
    script = Path(spec["script"])
    if python not in (ROOT / "runtime/td-train/bin/python", ROOT / "runtime/td-geneval/bin/python"):
        raise ValueError("Unknown experiment environment")
    if script.parent != SCRIPTS or script.name not in ALLOWED:
        raise ValueError("Unknown experiment entry point")
    env = os.environ.copy()
    env.update({k: spec["env"][k] for k in ENV_KEYS if k in spec["env"]})
    if workspace is not None:
        env.update(TD_SUITE_CONTROL=str(workspace), TD_SUITE_MASTER_ADDR=address)
    env.update(
        NCCL_ALGO="Ring",
        NCCL_PROTO="Simple",
        NCCL_MIN_NCHANNELS="1",
        NCCL_MAX_NCHANNELS="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        TD_SUITE_NODES=str(nodes),
    )
    if nodes == 1:
        rendezvous = ["--standalone"]
    else:
        env["NCCL_IB_DISABLE"] = "1"
        rendezvous = [
            f"--nnodes={nodes}",
            f"--node-rank={rank}",
            f"--master-addr={address}",
            f"--master-port={spec['port']}",
            "--rdzv-conf=timeout=300",
        ]
    cmd = [
        str(python),
        "-m",
        "torch.distributed.run",
        *rendezvous,
        f"--nproc-per-node={4 // nodes}",
        "--",
        str(script),
        *spec["args"],
    ]
    return subprocess.run(cmd, env=env, cwd=ROOT / "runtime").returncode


def launch(python, script, args, env=None):
    env = os.environ if env is None else env
    nodes = int(os.environ.get("TD_SUITE_NODES", "1"))
    workspace = Path(os.environ["TD_SUITE_CONTROL"]) if "TD_SUITE_CONTROL" in os.environ else None
    seq = len(list(workspace.glob("command-*.json"))) if workspace else 0
    spec = dict(
        python=str(python),
        script=str(script),
        args=list(map(str, args)),
        port=24850 + seq,
        env={k: env[k] for k in ENV_KEYS if k in env},
    )
    address = os.environ.get("TD_SUITE_MASTER_ADDR", "127.0.0.1")
    if nodes > 1:
        write(workspace / f"command-{seq:04d}.json", spec)
    status = run_group(spec, 0, nodes, workspace, address)
    if status:
        raise subprocess.CalledProcessError(status, str(script))
    if nodes > 1:
        deadline = time.monotonic() + 180
        for node in range(1, nodes):
            ack = workspace / f"done-{seq:04d}-{node}.json"
            while not ack.is_file():
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Worker {node} did not finish {script}")
                time.sleep(1)
            if read(ack)["exit_code"]:
                raise RuntimeError(f"Worker {node} failed {script}")


def follow(workspace, rank, nodes):
    seq = 0
    while True:
        if (workspace / "finished.json").is_file():
            return read(workspace / "finished.json")["exit_code"]
        path = workspace / f"command-{seq:04d}.json"
        if path.is_file():
            address = read(workspace / "master.json")["address"]
            status = run_group(read(path), rank, nodes, workspace, address)
            write(workspace / f"done-{seq:04d}-{rank}.json", {"exit_code": status})
            if status:
                return status
            seq += 1
        else:
            time.sleep(1)


def verify():
    import torch
    import torch.distributed as dist

    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    nodes = int(os.environ.get("TD_SUITE_NODES", "1"))
    assert dist.get_world_size() == 4 and torch.cuda.device_count() == 4 // nodes
    props = torch.cuda.get_device_properties(local)
    assert "H100" in props.name and props.total_memory > 70 * 2**30
    value = torch.tensor(float(dist.get_rank() + 1), device=f"cuda:{local}")
    dist.all_reduce(value)
    assert value.item() == 10
    member = (socket.gethostname(), local, props.name, str(torch.__version__), torch.version.cuda)
    members = [None] * 4
    dist.all_gather_object(members, member)
    assert len({(v[0], v[1]) for v in members}) == 4 and len({v[0] for v in members}) == nodes
    assert len({v[2:] for v in members}) == 1
    layout = dict(
        nodes=nodes,
        gpus_per_node=4 // nodes,
        world_size=4,
        gpu=props.name,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        nccl=list(torch.cuda.nccl.version()),
        algorithm="Ring",
        protocol="Simple",
        channels=1,
    )
    if dist.get_rank() == 0:
        path = RESULT / "topology.json"
        if path.is_file():
            assert read(path) == layout, "Resume requires the originally selected four-rank topology"
        else:
            write(path, layout)
        control = Path(os.environ["TD_SUITE_CONTROL"])
        write(control / "four-ranks.json", dict(members=members, layout=layout))
        print("FOUR_H100_VERIFIED", layout, members, flush=True)
    dist.destroy_process_group()


def worker():
    nodes = int(os.getenv("TD_SUITE_NODES", "1"))
    assert nodes in (1, 2, 4)
    host = socket.gethostname()
    if nodes == 1:
        rank, prefix = 0, host
    else:
        prefix, sep, tail = host.rpartition("-master-")
        if sep:
            assert tail == "0"
            rank = 0
        else:
            prefix, sep, tail = host.rpartition("-worker-")
            assert sep and tail.isdigit()
            rank = int(tail) + 1
        assert rank < nodes
    workspace = RESULT / "workers" / prefix
    workspace.mkdir(parents=True, exist_ok=True)
    if (RESULT / "completed.json").is_file():
        return 0
    write(workspace / f"joined-{rank}.json", {"host": host})
    if rank:
        return follow(workspace, rank, nodes)
    status = 1
    try:
        deadline = time.monotonic() + 600
        while not all((workspace / f"joined-{n}.json").is_file() for n in range(nodes)):
            known = RESULT / "topology.json"
            if known.is_file() and read(known)["nodes"] != nodes:
                status = 0
                return status
            if time.monotonic() > deadline:
                raise TimeoutError("The other allocated H100 node did not join")
            time.sleep(2)
        with (RESULT / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                status = 0
                return status
            known = RESULT / "topology.json"
            if (known.is_file() and read(known)["nodes"] != nodes) or (
                nodes != 1 and not known.exists() and (RESULT / "e1/training_config.json").is_file()
            ):
                status = 0
                return status
            address = socket.gethostbyname(host)
            if nodes > 1:
                alternatives = [address, *subprocess.check_output(["hostname", "-I"], text=True).split()]
                address = next(a for a in alternatives if ipaddress.ip_address(a).version==4
                               and not ipaddress.ip_address(a).is_loopback)
            write(workspace / "master.json", dict(address=address, nodes=nodes, host=host))
            env = dict(
                os.environ,
                TD_SUITE_CONTROL=str(workspace),
                TD_SUITE_MASTER_ADDR=address,
                TD_SUITE_NODES=str(nodes),
            )
            script = SCRIPTS / "single_node/counting_final_suite.sh"
            status = subprocess.run(["bash", str(script)], env=env).returncode
            return status
    finally:
        write(workspace / "finished.json", {"exit_code": status})


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "worker":
        sys.exit(worker())
    elif action == "verify":
        verify()
    elif action == "launch":
        launch(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        raise ValueError(action)
