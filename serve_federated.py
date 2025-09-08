# serve_federated.py
import os
import time
import signal
import threading
from typing import Optional, List, Tuple

import torch
import ray
from ray import serve
from ray.serve.handle import DeploymentHandle
from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------- Config ----------------
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt2")
MAX_NEW = int(os.environ.get("MAX_NEW_TOKENS_LIMIT", "64"))
RAY_HEAD = os.environ.get("RAY_HEAD", "auto")
TRUST_REMOTE_CODE = bool(int(os.environ.get("TRUST_REMOTE_CODE", "0")))
SERVE_PORT = int(os.environ.get("SERVE_PORT", "8000"))

if not ray.is_initialized():
    ray.init(address=RAY_HEAD, ignore_reinit_error=True)

# ---------------- Schemas ----------------
class PrefillRequest(BaseModel):
    prompt: str

class DecodeRequest(BaseModel):
    pkv_key: str
    last_token_id: int
    max_new_tokens: int = 32
    eos_token_id: Optional[int] = None

# --------------- Helpers ----------------
def _to_device(x, device: torch.device):
    return x.to(device) if isinstance(x, torch.Tensor) else x

def move_pkv_device(
    pkv: Tuple[Tuple[torch.Tensor, ...], ...], device: torch.device
) -> Tuple[Tuple[torch.Tensor, ...], ...]:
    return tuple(tuple(_to_device(t, device) for t in layer) for layer in pkv)

def move_pkv_cpu(pkv):
    return move_pkv_device(pkv, torch.device("cpu"))

def load_model(model_name: str, device: torch.device, trust: bool = False):
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    mdl = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype, trust_remote_code=trust
    ).to(device).eval()
    return tok, mdl

def resolve_maybe_ref(x):
    """Return value if already materialized, or ray.get(ObjectRef)."""
    try:
        if isinstance(x, ray.ObjectRef):
            return ray.get(x)
    except Exception:
        pass
    try:
        from ray._raylet import ObjectRef as _ObjRef  # type: ignore
        if isinstance(x, _ObjRef):
            return ray.get(x)
    except Exception:
        pass
    return x

# --------------- Registry ----------------
@ray.remote
class KVRegistry:
    def __init__(self):
        self._store = {}

    def put(self, key: str, ref):
        self._store[key] = ref
        return True

    def get(self, key: str):
        return self._store.get(key)

def get_registry_actor():
    name = "kv_registry"
    try:
        return ray.get_actor(name)
    except Exception:
        return KVRegistry.options(name=name, lifetime="detached").remote()

_REGISTRY = get_registry_actor()

def registry_put(ref) -> str:
    import uuid
    key = str(uuid.uuid4())
    ray.get(_REGISTRY.put.remote(key, ref))
    return key

def registry_get(key: str):
    return ray.get(_REGISTRY.get.remote(key))

# ------------- Deployments --------------
@serve.deployment(
    name="prefill_service",
    route_prefix=None,
    ray_actor_options={"num_gpus": 1, "num_cpus": 1, "resources": {"GPU_PREFILL": 0.001}},
    autoscaling_config={"min_replicas": 1, "max_replicas": 1},
)
class PrefillService:
    def __init__(self):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.tok, self.model = load_model(MODEL_NAME, self.device, TRUST_REMOTE_CODE)

    async def __call__(self, req: PrefillRequest) -> dict:
        with torch.inference_mode():
            ids = self.tok(req.prompt, return_tensors="pt").input_ids.to(self.device)
            out = self.model(input_ids=ids, use_cache=True)
            pkv_ref = ray.put(move_pkv_cpu(out.past_key_values))
            pkv_key = registry_put(pkv_ref)
            return {"last_token_id": int(ids[0, -1]), "pkv_key": pkv_key}

@serve.deployment(
    name="decode_service",
    route_prefix=None,
    ray_actor_options={"num_gpus": 1, "num_cpus": 1, "resources": {"GPU_DECODE": 0.001}},
    autoscaling_config={"min_replicas": 1, "max_replicas": 1},
)
class DecodeService:
    def __init__(self):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.tok, self.model = load_model(MODEL_NAME, self.device, TRUST_REMOTE_CODE)

    async def __call__(self, req: DecodeRequest) -> dict:
        max_new = int(max(0, min(req.max_new_tokens, MAX_NEW)))
        eos_id = req.eos_token_id if req.eos_token_id is not None else self.tok.eos_token_id

        pkv_ref_or_val = registry_get(req.pkv_key)
        pkv_cpu = resolve_maybe_ref(pkv_ref_or_val)
        pkv = move_pkv_device(pkv_cpu, self.device)

        gen: List[int] = [int(req.last_token_id)]
        cur = torch.tensor([[int(req.last_token_id)]], device=self.device)

        with torch.inference_mode():
            for _ in range(max_new):
                out = self.model(input_ids=cur, past_key_values=pkv, use_cache=True)
                nxt = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
                gen.append(nxt)
                if eos_id is not None and nxt == eos_id:
                    break
                pkv = out.past_key_values
                cur = torch.tensor([[nxt]], device=self.device)

        return {"output_ids": gen, "text": self.tok.decode(gen, skip_special_tokens=True)}

# --------------- Ingress ----------------
app = FastAPI()

@app.get("/healthz")
def healthz():
    return {"ok": True, "model": MODEL_NAME}

@serve.deployment(route_prefix="/")
@serve.ingress(app)
class Ingress:
    def __init__(self, pf_handle: DeploymentHandle, dec_handle: DeploymentHandle):
        self.pf = pf_handle
        self.dec = dec_handle

    @app.post("/prefill")
    async def prefill(self, body: PrefillRequest):
        try:
            result = await self.pf.remote(body)
            return JSONResponse(content=jsonable_encoder(result))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"prefill error: {e}")

    @app.post("/decode")
    async def decode(self, body: DecodeRequest):
        try:
            result = await self.dec.remote(body)
            return JSONResponse(content=jsonable_encoder(result))
        except KeyError as ke:
            raise HTTPException(status_code=404, detail=str(ke))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"decode error: {e}")

# --------------- Entrypoint ----------------
graph = Ingress.bind(PrefillService.bind(), DecodeService.bind())

if __name__ == "__main__":
    serve.start(http_options={"host": "0.0.0.0", "port": SERVE_PORT})
    serve.run(graph)

    print(f"Ray Serve listening on 0.0.0.0:{SERVE_PORT}. Blocking…")
    stop = threading.Event()
    def _stop(*_): stop.set()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _stop)
        except Exception:
            pass
    while not stop.is_set():
        time.sleep(1)
