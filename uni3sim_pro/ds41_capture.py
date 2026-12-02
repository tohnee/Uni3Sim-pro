"""DeepSeek-V4.1-Flash-1017 synchronous serving trace collector."""

from . import ds41_model
from .glm_capture import main

if __name__ == "__main__":
    main(ds41_model, "ds41")
