"""
axen/image/adapter.py
=====================
Adapter for the preserved local image generation system (image_brain.py).

Features:
- Preserves local SD-Turbo / SD 1.5 pipelines
- Lazy initialization to save GPU VRAM
- Connects directly to image_brain.ImageBrain
"""

import logging
from typing import Optional, Dict, Any
from axen.tools.registry import ToolResult, default_registry

logger = logging.getLogger("ImageAdapter")


class ImageGenerationAdapter:
    """Adapter connecting AEXN AI engine to existing local ImageBrain."""

    def __init__(self):
        self._brain = None

    def _get_brain(self):
        if self._brain is None:
            try:
                import image_brain
                self._brain = image_brain.ImageBrain()
            except ImportError as e:
                logger.error("Could not import image_brain: %s", e)
                raise
        return self._brain

    def is_available(self) -> bool:
        """Check if image generation dependencies and local models are present."""
        try:
            import image_brain
            import diffusers
            return True
        except Exception:
            return False

    def generate(
        self,
        prompt: str,
        preset: str = "turbo",
        seed: Optional[int] = None,
        enhance: bool = False,
    ) -> Dict[str, Any]:
        """Generate image using local diffusion pipeline."""
        brain = self._get_brain()
        import image_brain
        # Switch preset if different from active engine
        if preset in image_brain.PRESETS and getattr(brain, "preset_name", "") != preset:
            self._brain = image_brain.ImageBrain(preset=preset)
            brain = self._brain

        # ImageBrain.generate signature: (idea, enhance, seed, n) -> {"prompt": str, "paths": list}
        res = brain.generate(idea=prompt, enhance=enhance, seed=seed)
        paths = res.get("paths", [])
        first_file = paths[0] if paths else ""
        return {
            "prompt": res.get("prompt", prompt),
            "paths": paths,
            "file": first_file,
        }

    def tool_handler(self, prompt: str, **kwargs) -> ToolResult:
        """Handler for tool registry invocation."""
        try:
            res = self.generate(prompt=prompt, **kwargs)
            return ToolResult(
                success=True,
                output=f"Image generated successfully: {res.get('file', '')}",
                data=res,
            )
        except Exception as e:
            return ToolResult(
                success=False,
                output=f"Image generation failed: {e}",
                error=str(e),
            )


# Global adapter instance
image_adapter = ImageGenerationAdapter()

default_registry.register(
    name="generate_image",
    description="Generate high quality images using local diffusion pipeline.",
    handler=image_adapter.tool_handler,
    permissions=["gpu", "filesystem"],
)
