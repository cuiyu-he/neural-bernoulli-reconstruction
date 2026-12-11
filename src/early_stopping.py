import numpy as np


class PlateauEarlyStopping:
    def __init__(self, es_config):
        if es_config is None:
            es_config = {}
        self.enabled = es_config.get("enabled", False)
        self.min_epochs = es_config.get("min_epochs", 500)
        self.plateau_enabled = es_config.get("plateau_enabled", True)
        self.monitor = es_config.get("monitor", "total")
        self.window_size = es_config.get("window_size", 100)
        self.threshold = es_config.get("threshold", 0.003)
        self.no_improvement_enabled = es_config.get("no_improvement_enabled", False)
        self.no_improvement_monitor = es_config.get("no_improvement_monitor", self.monitor)
        self.no_improvement_window_size = es_config.get("no_improvement_window_size", self.window_size)
        self.no_improvement_min_delta = es_config.get("no_improvement_min_delta", 0.0)
        self.quality_enabled = es_config.get("quality_enabled", es_config.get("d_free_enabled", False))
        self.quality_monitor = es_config.get("quality_monitor", "D_free")
        self.quality_max = es_config.get("quality_max", es_config.get("D_free_max", 0.0001))
        self.combination_mode = es_config.get("combination_mode", "and").lower()

    def __call__(self, epoch, history):
        if not self.enabled or epoch < self.min_epochs:
            return False

        plateau_triggered = self._has_plateaued(history)
        no_improvement_triggered = self._has_no_improvement(history)
        stagnation_triggered = plateau_triggered or no_improvement_triggered
        quality_triggered = self._has_satisfied_quality(history)

        stagnation_enabled = self.plateau_enabled or self.no_improvement_enabled

        if stagnation_enabled and self.quality_enabled:
            if self.combination_mode == "or":
                return stagnation_triggered or quality_triggered
            return stagnation_triggered and quality_triggered

        if stagnation_enabled:
            return stagnation_triggered

        if self.quality_enabled:
            return quality_triggered

        return False

    def status(self, epoch, history):
        plateau_value = None
        plateau_ready = False
        plateau_triggered = False
        metric_values = history.get(self.monitor, [])
        monitor_value = metric_values[-1] if metric_values else None

        if self.plateau_enabled and len(metric_values) >= self.window_size:
            plateau_ready = True
            plateau_value = self._relative_window_change(metric_values)
            plateau_triggered = plateau_value < self.threshold

        no_improvement_values = history.get(self.no_improvement_monitor, [])
        no_improvement_value = no_improvement_values[-1] if no_improvement_values else None
        no_improvement_ready = (
            self.no_improvement_enabled
            and len(no_improvement_values) > self.no_improvement_window_size
        )
        no_improvement_triggered = (
            no_improvement_ready
            and self._has_no_improvement(history)
        )

        quality_history = history.get(self.quality_monitor, [])
        quality_value = quality_history[-1] if quality_history else None
        quality_triggered = (
            self.quality_enabled
            and quality_value is not None
            and quality_value <= self.quality_max
        )

        return {
            "enabled": self.enabled,
            "epoch": epoch,
            "min_epochs": self.min_epochs,
            "eligible": self.enabled and epoch >= self.min_epochs,
            "plateau_enabled": self.plateau_enabled,
            "monitor": self.monitor,
            "monitor_value": monitor_value,
            "window_size": self.window_size,
            "plateau_ready": plateau_ready,
            "plateau_rel_change": plateau_value,
            "plateau_threshold": self.threshold,
            "plateau_triggered": plateau_triggered,
            "no_improvement_enabled": self.no_improvement_enabled,
            "no_improvement_monitor": self.no_improvement_monitor,
            "no_improvement_value": no_improvement_value,
            "no_improvement_window_size": self.no_improvement_window_size,
            "no_improvement_min_delta": self.no_improvement_min_delta,
            "no_improvement_ready": no_improvement_ready,
            "no_improvement_triggered": no_improvement_triggered,
            "stagnation_triggered": plateau_triggered or no_improvement_triggered,
            "quality_enabled": self.quality_enabled,
            "quality_monitor": self.quality_monitor,
            "quality_value": quality_value,
            "quality_max": self.quality_max,
            "quality_triggered": quality_triggered,
            "combination_mode": self.combination_mode,
            "rule": self._rule_label(stagnation_enabled=self.plateau_enabled or self.no_improvement_enabled),
        }

    def _rule_label(self, stagnation_enabled):
        if stagnation_enabled and self.quality_enabled:
            operator = "or" if self.combination_mode == "or" else "and"
            return f"(A or B) {operator} C"
        if stagnation_enabled:
            return "A or B"
        if self.quality_enabled:
            return "C"
        return "disabled"

    def _has_plateaued(self, history):
        if not self.plateau_enabled:
            return False

        metric_values = history.get(self.monitor, [])
        if len(metric_values) < self.window_size:
            return False

        rel_change = self._relative_window_change(metric_values)
        return rel_change < self.threshold

    def _has_no_improvement(self, history):
        if not self.no_improvement_enabled:
            return False

        metric_values = history.get(self.no_improvement_monitor, [])
        if len(metric_values) <= self.no_improvement_window_size:
            return False

        values = np.array(metric_values, dtype=float)
        current_best = np.min(values)
        previous_best = np.min(values[:-self.no_improvement_window_size])
        # no_improvement_min_delta is relative: 0.01 requires a 1% new-best improvement.
        required_best = previous_best - abs(previous_best) * self.no_improvement_min_delta
        return current_best >= required_best

    def _has_satisfied_quality(self, history):
        if not self.quality_enabled:
            return False

        quality_history = history.get(self.quality_monitor, [])
        return bool(quality_history and quality_history[-1] <= self.quality_max)

    def _relative_window_change(self, metric_values):
        window_losses = np.array(metric_values[-self.window_size:])
        mean_val = np.mean(window_losses)
        std_val = np.std(window_losses)
        return std_val / (mean_val + 1e-8)
