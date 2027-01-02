"""Run one tensor's math on the GPU when it fits, otherwise on the CPU."""
import json

import torch

# Below this a CPU pass is as fast as the transfer.
MIN_GPU_ELEMENTS = 1 << 20


class TensorDevice:
    """Per-tensor device choice. Any GPU failure is retried on the CPU, which decides."""

    def __init__(self, payload=None):
        payload = payload or {}
        self.requested = str(payload.get("merge_device") or "auto").strip().lower()
        if self.requested not in {"auto", "cpu", "cuda"}:
            raise ValueError("merge_device must be auto, cpu, or cuda")
        raw = str(payload.get("cuda_device") or "cuda:0")
        self.cuda_device = "cuda:0" if raw == "cuda" else raw if raw.startswith("cuda:") else "cuda:" + raw
        self.headroom = max(0, int(payload.get("vram_headroom_mb") or 1024)) * 1024**2
        self.counts = dict(cuda=0, cpu=0, small=0, cuda_unavailable=0, insufficient_vram=0, cuda_error=0)

    def _free_bytes(self):
        """Free VRAM including what this process only caches; None without a usable GPU."""
        try:
            if not torch.cuda.is_available():
                return None
            free, _ = torch.cuda.mem_get_info(self.cuda_device)
            return free + torch.cuda.memory_reserved(self.cuda_device) - torch.cuda.memory_allocated(self.cuda_device)
        except Exception:
            return None

    def run(self, operation, elements, bytes_per_element):
        """Call operation(device), which must return CPU results."""
        if self.requested != "cpu":
            if elements < MIN_GPU_ELEMENTS:
                self.counts["small"] += 1
                return operation("cpu")
            free = self._free_bytes()
            if free is None:
                self.counts["cuda_unavailable"] += 1
            elif free < self.headroom + elements * bytes_per_element:
                self.counts["insufficient_vram"] += 1
            else:
                try:
                    result = operation(self.cuda_device)
                except RuntimeError:  # includes out-of-memory and failed decompositions
                    self.counts["cuda_error"] += 1
                else:
                    self.counts["cuda"] += 1
                    return result
                # Outside except: the traceback no longer holds GPU tensors.
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass  # Cleanup must not prevent the CPU retry.
        self.counts["cpu"] += 1
        return operation("cpu")

    def log(self):
        return "Device summary: " + json.dumps(
            {"requested": self.requested, "cuda_device": self.cuda_device, **self.counts}) + "\n"

    def label(self):
        """Short form for recipes: GPU and CPU results can differ in the last bits."""
        return f"device=cuda:{self.counts['cuda']},cpu:{self.counts['cpu'] + self.counts['small']}"
