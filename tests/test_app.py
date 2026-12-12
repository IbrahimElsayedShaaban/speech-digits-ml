import io
import pytest
import soundfile as sf
from asr.config import MODEL_PATH, ROOT

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="شغّل scripts/train.py الأول")


def test_api_transcribes_demo_file():
    import importlib.util
    spec = importlib.util.spec_from_file_location("server", ROOT / "app" / "server.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    c = mod.app.test_client()
    wav = (ROOT / "examples" / "demo_sequence.wav").read_bytes()
    r = c.post("/api/transcribe", data={"audio": (io.BytesIO(wav), "a.wav")}, content_type="multipart/form-data")
    j = r.get_json()
    assert r.status_code == 200 and j["segments"] and len(j["peaks"]) == 200
    assert c.post("/api/transcribe", data=b"junk").status_code == 400
    assert c.get("/").status_code == 200
