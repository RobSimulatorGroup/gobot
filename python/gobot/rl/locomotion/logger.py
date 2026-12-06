"""Compatibility re-exports for CPU logger bookkeeping (relocated to gobot.rl.training.logging)."""
from gobot.rl.training.logging import (
    _cpu_log_mapping,
    _cpu_log_value,
    _cpu_tensor,
    _install_cpu_logger_bookkeeping,
    install_cpu_logger_bookkeeping,
)

__all__ = ["install_cpu_logger_bookkeeping", "_install_cpu_logger_bookkeeping"]
