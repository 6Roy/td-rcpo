"""Atomic four-rank checkpoints for the counting experiments."""
import json
import os
import random
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def adapters(model):
    return {name: value for name, value in model.named_parameters() if ".lora_" in name}


def write_checkpoint(run, step, interval, model, optimizer, dual, gardo, records, config, device):
    rank = dist.get_rank()
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state(device))
    states = [None] * dist.get_world_size() if rank == 0 else None
    dist.gather_object(rng, states, dst=0)
    if rank == 0:
        snapshot = dict(completed_steps=step, method=config["method"], seed=config["seed"], config=config,
                        gpu=torch.cuda.get_device_name(device), torch_version=str(torch.__version__),
                        cuda=torch.version.cuda, optimizer=optimizer.state_dict(), dual=asdict(dual),
                        adapters={k: v.detach().cpu() for k, v in adapters(model).items()},
                        rng=states, records=records, gardo=None)
        if gardo is not None:
            snapshot["gardo"] = dict(risk=vars(gardo.risk).copy(), reset=gardo.reset, last_reset=gardo.last_reset,
                                     ema=gardo.ema.state_dict())
        if step % interval == 0:
            destination = run / f"step_{step}"
            with tempfile.TemporaryDirectory(dir=run, prefix=".checkpoint-") as temp:
                path = Path(temp) / "checkpoint"
                active = [v for group in optimizer.param_groups for v in group["params"]]
                if gardo is not None:
                    gardo.ema.copy_ema_to(active)
                try:
                    model.save_pretrained(path, selected_adapters=["default"])
                finally:
                    if gardo is not None:
                        gardo.ema.copy_temp_to(active)
                torch.save(snapshot, path / "training_state.pt")
                (path / "complete.json").write_text(json.dumps({"completed_steps": step})+"\n")
                path.rename(destination)
            (run / "resume.pt").unlink(missing_ok=True)
        else:
            torch.save(snapshot, run / "resume.tmp")
            os.replace(run / "resume.tmp", run / "resume.pt")
    dist.barrier()


def restore(run, model, optimizer, dual, gardo, config, device):
    candidates = [(int(p.name[5:]), p / "training_state.pt") for p in run.glob("step_[0-9]*")
                  if (p / "complete.json").is_file()]
    rolling = run / "resume.pt"
    path = max(candidates, default=(0, None))[1]
    state = torch.load(rolling, map_location="cpu", weights_only=False) if rolling.is_file() else None
    if path is not None and (state is None or state["completed_steps"] < max(candidates)[0]):
        state = torch.load(path, map_location="cpu", weights_only=False)
    records = []
    if state is not None:
        assert state["config"] == config and state["gpu"] == torch.cuda.get_device_name(device)
        assert state["torch_version"] == str(torch.__version__) and state["cuda"] == torch.version.cuda
        values = adapters(model)
        assert values.keys() == state["adapters"].keys()
        with torch.no_grad():
            for name, value in values.items():
                value.copy_(state["adapters"][name])
        optimizer.load_state_dict(state["optimizer"])
        vars(dual).update(state["dual"])
        if gardo is not None:
            saved = state["gardo"]
            vars(gardo.risk).update(saved["risk"])
            gardo.reset, gardo.last_reset = saved["reset"], saved["last_reset"]
            gardo.ema.load_state_dict(saved["ema"])
        py, numpy, cpu, cuda = state["rng"][dist.get_rank()]
        random.setstate(py)
        np.random.set_state(numpy)
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(cuda, device)
        records = state["records"]
        assert [r["step"] for r in records] == list(range(1, state["completed_steps"] + 1))
    if dist.get_rank() == 0:
        path = run / "steps.jsonl"
        temp = run / "steps.recovered"
        temp.write_text("".join(json.dumps(row, allow_nan=False)+"\n" for row in records))
        temp.replace(path)
        print("RESTORED_STEPS", len(records), flush=True)
    dist.barrier()
    return records
