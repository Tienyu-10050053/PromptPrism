"""Allow running PromptPrism via ``python -m prompt_prism``."""

from .api import main

if __name__ == "__main__":
    raise SystemExit(main())
