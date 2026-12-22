"""Run one local vision model at a time through llama.cpp."""

import atexit
import base64
import subprocess
import threading
import time
from pathlib import Path

import httpx

LOCAL = "127.0.0.1"
REQUEST_TIMEOUT_S = 300
MIN_IMAGE_TOKENS = 1024


class ModelUnavailable(Exception):
    pass


class Runner:
    def __init__(self, settings: dict, root: Path):
        self.models = settings["models"]
        self.config = settings["runner"]
        self.root = root
        self.log_path = root / settings["data_dir"] / "llama-server.log"
        self.url = f"http://{LOCAL}:{self.config['port']}"
        self.process: subprocess.Popen | None = None
        self.loaded: str | None = None
        self.lock = threading.Lock()
        atexit.register(self.stop)

    def path(self, value: str) -> Path:
        return self.root / Path(value).expanduser()

    def available(self, name: str) -> bool:
        model = self.models[name]
        return self.path(model["file"]).exists() and self.path(model["projector"]).exists()

    def version(self, name: str) -> str:
        return f"{self.models[name]['sha256']}+{self.models[name]['projector_sha256']}"

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = self.loaded = None

    def load(self, name: str) -> None:
        with self.lock:
            if self.loaded == name and self.process and self.process.poll() is None:
                return
            self.stop()
            if not self.available(name):
                raise ModelUnavailable(f"{name}: model files not found, see settings.toml")
            slots = self.config["parallel"]
            command = [
                self.config["command"], "-m", str(self.path(self.models[name]["file"])),
                "--mmproj", str(self.path(self.models[name]["projector"])),
                "--host", LOCAL, "--port", str(self.config["port"]), "-np", str(slots),
                "-c", str(slots * self.config["context_per_slot"]), "-ngl", "99", "--jinja",
                "--reasoning-budget", "0", "--image-min-tokens", str(MIN_IMAGE_TOKENS)]
            with self.log_path.open("w") as log:
                self.process = subprocess.Popen(command, stdout=log, stderr=log)
            deadline = time.monotonic() + self.config["start_timeout_s"]
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise ModelUnavailable(f"{name}: not runnable here, see {self.log_path}")
                try:
                    if httpx.get(f"{self.url}/health", timeout=2).is_success:
                        self.loaded = name
                        return
                except httpx.TransportError:
                    pass
                time.sleep(0.3)
            self.stop()
            raise ModelUnavailable(f"{name}: did not start in time, see {self.log_path}")

    def ask(self, image: bytes, prompt: str, schema: dict, max_tokens: int) -> dict:
        encoded = base64.b64encode(image).decode()
        response = httpx.post(f"{self.url}/v1/chat/completions", timeout=REQUEST_TIMEOUT_S, json={
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
                {"type": "text", "text": prompt}]}],
            "temperature": 0, "max_tokens": max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}})
        response.raise_for_status()
        return response.json()
