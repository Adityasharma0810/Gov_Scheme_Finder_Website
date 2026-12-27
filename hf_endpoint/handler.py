"""Custom Hugging Face Inference Endpoint for the SchemeSetu HQQ export."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Lock


class EndpointHandler:
    def __init__(self, path=""):
        folder = Path(path or ".").resolve()
        # The Hub repository has a flat layout. Locally the weights are in models/.
        source = folder / "patram_runtime.py"
        if not source.is_file():
            source = Path(__file__).resolve().parents[1] / "patram_runtime.py"
        spec = spec_from_file_location("patram_runtime", source)
        runtime = module_from_spec(spec)
        spec.loader.exec_module(runtime)
        self.model = runtime.Patram(folder)
        self.lock = Lock()

    def __call__(self, data):
        if not isinstance(data, dict):
            raise ValueError("Expected an inputs string and optional parameters")
        text = data.get("inputs")
        if not isinstance(text, str) or not text.strip() or len(text) > 8000:
            raise ValueError("Expected 1 to 8000 characters")
        params = data.get("parameters", {})
        if not isinstance(params, dict):
            raise ValueError("Invalid generation parameters")
        limit = params.get("max_new_tokens", 112)
        if type(limit) is not int or not 1 <= limit <= 112:
            raise ValueError("max_new_tokens must be an integer from 1 to 112")
        # Keep only one generation cache in GPU memory per process.
        with self.lock:
            return {"generated_text": self.model.generate(text, limit)}
