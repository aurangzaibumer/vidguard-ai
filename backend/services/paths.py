from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StoragePaths:
    backend_dir: Path

    @property
    def storage_dir(self) -> Path:
        return self.backend_dir / "storage"

    @property
    def videos_dir(self) -> Path:
        return self.storage_dir / "videos"

    @property
    def frames_dir(self) -> Path:
        return self.storage_dir / "frames"

    @property
    def clips_dir(self) -> Path:
        return self.storage_dir / "clips"

