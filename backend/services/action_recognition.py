from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np


CLIP_FRAMES = 16


def _softmax_np(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


class ActionRecognizer:
    """R3D-18 (Kinetics-400) action recognition on 16-frame clips."""

    def __init__(self) -> None:
        self._device = os.environ.get("VIDGUARD_TORCH_DEVICE", "cpu")
        self._model = None
        self._categories: list[str] | None = None
        self._load_model()

    def _load_model(self) -> None:
        ckpt = os.environ.get("VIDGUARD_R3D_CHECKPOINT")
        try:
            import torch
            from torchvision.models.video import r3d_18, R3D_18_Weights

            weights = R3D_18_Weights.DEFAULT
            self._model = r3d_18(weights=weights)
            self._model.eval()
            self._model.to(self._device)
            meta = weights.meta
            self._categories = list(meta.get("categories", []))
            if ckpt:
                try:
                    state = torch.load(ckpt, map_location=self._device, weights_only=False)
                except TypeError:
                    state = torch.load(ckpt, map_location=self._device)
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                self._model.load_state_dict(state, strict=False)
        except Exception:
            self._model = None
            self._categories = None

    def predict(self, bgr_frames: list[np.ndarray]) -> dict[str, Any]:
        """
        Args:
            bgr_frames: exactly 16 BGR crops of shape HxWx3.

        Returns:
            dict with keys: action (str), confidence (float), top_labels (list[str])
        """
        if len(bgr_frames) != CLIP_FRAMES:
            raise ValueError(f"Need {CLIP_FRAMES} frames, got {len(bgr_frames)}")

        if self._model is None:
            return {
                "action": "walking",
                "confidence": 0.35,
                "top_labels": ["walking (stub)"],
                "note": "torch/torchvision unavailable or failed to load R3D-18",
            }

        import torch
        import torch.nn.functional as F

        tensors: list[torch.Tensor] = []
        for f in bgr_frames:
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            t = F.interpolate(t.unsqueeze(0), size=(112, 112), mode="bilinear", align_corners=False).squeeze(0)
            tensors.append(t)
        video = torch.stack(tensors, dim=1).unsqueeze(0).to(self._device)

        mean = torch.tensor([0.43216, 0.394666, 0.376045], device=self._device).view(1, 3, 1, 1, 1)
        std = torch.tensor([0.22803, 0.22145, 0.216989], device=self._device).view(1, 3, 1, 1, 1)
        video = (video - mean) / std

        with torch.no_grad():
            logits = self._model(video)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            top_idx = int(np.argmax(probs))
            confidence = float(probs[top_idx])

        cat = self._categories or []
        raw = cat[top_idx] if top_idx < len(cat) else f"class_{top_idx}"
        top_labels = []
        top5 = np.argsort(probs)[-5:][::-1]
        for i in top5:
            name = cat[int(i)] if int(i) < len(cat) else str(int(i))
            top_labels.append(f"{name}:{float(probs[int(i)]):.3f}")

        return {"action": raw, "confidence": confidence, "top_labels": top_labels}
