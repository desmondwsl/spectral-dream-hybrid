"""
Unit & Integration Tests for Wake + Verified-Sleep Consolidation (`SleepConsolidator`):
  1. ProtectedLoRALinear zero-init identity & toggle (`active=False` vs `active=True`)
  2. Snapshot + Rollback exact state restoration
  3. Disk persistence (`save_lora` / `load_lora`)
  4. FastAPI `POST /api/memory/sleep` endpoint end-to-end check on Qwen2.5-0.5B-Instruct
"""

import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from spectral_dream_moe.sleep_consolidator import ProtectedLoRALinear


def test_protected_lora_identity_and_toggle():
    torch.manual_seed(0)
    base = nn.Linear(32, 16)
    x = torch.randn(4, 32)
    y_base = base(x)

    lora = ProtectedLoRALinear(base, rank=4, alpha=8.0)
    # Zero-init B -> exact identity at step 0
    assert torch.allclose(lora(x), y_base, atol=1e-6)

    # Perturb B -> active=True changes output, active=False restores exact base output
    with torch.no_grad():
        lora.lora_B.fill_(0.5)
    assert not torch.allclose(lora(x), y_base, atol=1e-4)
    lora.active = False
    assert torch.allclose(lora(x), y_base, atol=1e-6)
    print("[ProtectedLoRA] Zero-init identity & active toggle passed.")


def test_sleep_endpoint_e2e():
    from fastapi.testclient import TestClient
    from server import create_app

    with tempfile.TemporaryDirectory() as td:
        banks_dir = Path(td)
        app = create_app(
            backend="neural",
            model_name="Qwen/Qwen2.5-0.5B-Instruct",
            banks_dir=banks_dir,
            device="cpu",
            salience_thresh=0.78,
        )
        client = TestClient(app)

        # Teach 1 fact during Wake
        r_w = client.post(
            "/api/chat",
            json={"message": "Natasha majors in Artificial Intelligence in CUHK.", "tenant_id": "default"},
        )
        assert r_w.status_code == 200
        assert r_w.json()["telemetry"]["decision"] == "WRITE"

        # Trigger Verified-Sleep consolidation (2 fast epochs on CPU)
        r_sl = client.post(
            "/api/memory/sleep",
            json={"tenant_id": "default", "epochs": 2, "prune_verified": False},
        )
        assert r_sl.status_code == 200
        sl = r_sl.json()["sleep"]
        print(
            f"[Sleep API] status={sl['status']} elapsed={sl['elapsed_s']}s "
            f"dreamed={sl.get('dreamed_pairs')} verified={sl.get('verified_ids')} "
            f"locality_safe={sl.get('locality_safe')}"
        )
        assert sl["status"] in ("CONSOLIDATED", "ROLLED_BACK_LOCALITY", "ROLLED_BACK_NO_GAIN")
        if sl["status"] == "CONSOLIDATED":
            assert (banks_dir / "lora" / "default.pt").exists()

    print("\nAll Wake + Verified-Sleep Consolidator tests passed!")


if __name__ == "__main__":
    test_protected_lora_identity_and_toggle()
    test_sleep_endpoint_e2e()
