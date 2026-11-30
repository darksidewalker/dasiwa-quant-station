"""Tests for the batch wrapper around single-input adapter engines."""

import unittest

from core.batch_runner import run_batch


def fake_engine(payload):
    yield {"type": "log", "text": f"processing {payload['input_path']}\n"}
    if payload["input_path"].endswith("bad.safetensors"):
        raise RuntimeError("boom")
    if payload.get("output_name"):
        yield {"type": "log", "text": f"Wrote normalized LoRA: /out/{payload['output_name']}\n"}
    yield {"type": "status", "status": "engine complete"}
    yield {"type": "done", "status": "finished"}


class BatchRunnerTests(unittest.TestCase):
    def test_single_input_keeps_explicit_output_name(self):
        events = list(run_batch(fake_engine, {"input_path": "/in/one.safetensors", "output_name": "custom.safetensors"}))
        types = [e["type"] for e in events]
        self.assertEqual(types.count("done"), 1, "exactly one batch-level done event")
        self.assertNotIn("status", types, "engine status events are swallowed")
        self.assertIn("item_start", types)
        self.assertIn("item_done", types)
        self.assertEqual(events[-1]["status"], "finished")
        # single input keeps the caller-provided output name
        self.assertIn("custom.safetensors", "".join(e.get("text", "") for e in events))

    def test_output_name_appends_suffix_to_the_input_name(self):
        events = list(run_batch(fake_engine, {"input_path": "/in/My Lora.safetensors"}))
        text = "".join(e.get("text", "") for e in events)
        self.assertIn("My Lora_norm.safetensors", text)
        events = list(run_batch(fake_engine, {"input_paths": ["/in/A.safetensors", "/in/B.safetensors"]}, suffix="fused"))
        text = "".join(e.get("text", "") for e in events)
        self.assertIn("A_fused.safetensors", text)
        self.assertIn("B_fused.safetensors", text)

    def test_batch_isolates_failures_and_derives_names(self):
        payload = {"input_paths": ["/in/good.safetensors", "/in/bad.safetensors", "/in/other.safetensors"]}
        events = list(run_batch(fake_engine, payload, suffix="normalized"))
        starts = [e for e in events if e["type"] == "item_start"]
        dones = [e for e in events if e["type"] == "item_done"]
        errors = [e for e in events if e["type"] == "item_error"]
        summary = next(e for e in events if e["type"] == "batch_done")
        self.assertEqual(len(starts), 3)
        self.assertEqual(len(dones), 2)
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["data"]["index"], 1)
        self.assertEqual(errors[0]["data"]["error"], "boom")
        self.assertEqual((summary["data"]["done"], summary["data"]["failed"]), (2, 1))
        self.assertEqual(events[-1]["status"], "finished with failures")
        self.assertIn("good_normalized.safetensors", "".join(e.get("text", "") for e in events))
        self.assertIn("other_normalized.safetensors", "".join(e.get("text", "") for e in events))

    def test_all_failures_still_terminates_with_one_done(self):
        events = list(run_batch(fake_engine, {"input_paths": ["/x/bad.safetensors"]}))
        self.assertEqual(sum(1 for e in events if e["type"] == "done"), 1)
        self.assertEqual(events[-1]["status"], "failed")

    def test_empty_input_list_rejects(self):
        with self.assertRaises(ValueError):
            list(run_batch(fake_engine, {"input_paths": []}))


if __name__ == "__main__":
    unittest.main()
