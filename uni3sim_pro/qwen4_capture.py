"""Qwen4-35B-A3B synchronous serving trace collector."""

from . import qwen4_model
from .glm_capture import main

if __name__ == "__main__":
    main(qwen4_model, "qwen4")
