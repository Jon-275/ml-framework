"""Docker-compatible local runtime; subprocess arguments never pass through a shell."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Annotated, Self

from ml_contracts import Contract
from pydantic import Field, model_validator

Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.-]{0,127}$")]


class ContainerConfig(Contract):
    image: str = "ml-platform:local"
    data_volume: Name = "ml-platform-data"
    lock_volume: Name = "ml-platform-locks"
    context: Name | None = None
    cpus: Annotated[float, Field(gt=0, le=8)] = 2.0
    memory_mb: Annotated[int, Field(ge=1024, le=32768)] = 3072
    input_directory: Path | None = None
    network: bool = False

    @model_validator(mode="after")
    def valid_runtime(self) -> Self:
        if not self.image or self.image.startswith("-") or any(c.isspace() for c in self.image):
            raise ValueError("image must be a single Docker image reference")
        if self.data_volume == self.lock_volume:
            raise ValueError("data and shared lock volumes must be distinct")
        if self.input_directory is not None:
            if not self.input_directory.is_absolute() or "," in str(self.input_directory):
                raise ValueError("input directory must be absolute and contain no comma")
            if not self.input_directory.is_dir():
                raise ValueError("input directory does not exist")
        return self


class DockerRuntime:
    def __init__(self, config: ContainerConfig, binary: str = "docker"):
        self.config = ContainerConfig.model_validate_json(config.model_dump_json())
        self.binary = binary

    def prefix(self) -> list[str]:
        result = [self.binary]
        if self.config.context:
            result.extend(["--context", self.config.context])
        return result

    def available(self) -> bool:
        if shutil.which(self.binary) is None:
            return False
        try:
            result = subprocess.run(
                [*self.prefix(), "info", "--format", "{{.OSType}}"],
                text=True,
                capture_output=True,
                timeout=15,
            )
            return result.returncode == 0 and result.stdout.strip() == "linux"
        except (OSError, subprocess.TimeoutExpired):
            return False

    def command(
        self,
        args: list[str],
        *,
        name: str | None = None,
        entrypoint: str | None = None,
        detached: bool = False,
        remove: bool = True,
    ) -> list[str]:
        from pydantic import TypeAdapter

        config = self.config
        result = [
            *self.prefix(),
            "run",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--cpus",
            str(config.cpus),
            "--memory",
            f"{config.memory_mb}m",
            "--pids-limit",
            "512",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,size=536870912,mode=1777",  # nosec B108 - in-container tmpfs
            "--mount",
            f"type=volume,source={config.data_volume},target=/workspace",
            "--mount",
            f"type=volume,source={config.lock_volume},target=/locks",
            "--network",
            "bridge" if config.network else "none",
        ]
        if remove:
            result.append("--rm")
        if detached:
            result.append("--detach")
        if name:
            result.extend(["--name", TypeAdapter(Name).validate_python(name)])
        if entrypoint:
            result.extend(["--entrypoint", entrypoint])
        if config.input_directory is not None:
            result.extend(
                ["--mount", f"type=bind,source={config.input_directory},target=/inputs,readonly"]
            )
        result.extend([config.image, *args])
        return result

    def run(self, args: list[str], *, entrypoint: str | None = None, timeout: float = 600) -> str:
        result = subprocess.run(
            self.command(args, entrypoint=entrypoint),
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        if result.returncode:
            raise RuntimeError(
                f"container command failed ({result.returncode}): {result.stderr[-6000:]}"
            )
        return result.stdout
