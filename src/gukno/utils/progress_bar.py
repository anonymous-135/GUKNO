from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    SpinnerColumn,
    ProgressColumn,
)
from collections import deque
import time

from rich.console import ConsoleRenderable, Group, RichCast
from rich.table import Table

from rich.panel import Panel
from rich.columns import Columns

import psutil
from rich.text import Text

import jax

from gukno.utils.logging_utils import get_console

# For GPU usage

if jax.default_backend() == "gpu":
    import pynvml
    pynvml.nvmlInit()
    GPU_AVAILABLE = True
else:
    GPU_AVAILABLE = False

class CPUUsageColumn(TextColumn):
    """Custom Rich column for CPU usage."""
    def __init__(self):
        super().__init__("[bold blue]{task.fields[cpu]}[/]%")

    def render(self, task):
        cpu_percent = psutil.cpu_percent(interval=None)
        task.fields["cpu"] = f"CPU: {cpu_percent:5.1f}"
        return super().render(task)

class GPUUsageColumn(TextColumn):
    """Custom Rich column for GPU usage (NVIDIA only, via pynvml)."""
    def __init__(self):
        super().__init__("[bold magenta]{task.fields[gpu]}[/]%")

    def render(self, task):
        if GPU_AVAILABLE:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            gpu_util = util.gpu
            task.fields["gpu"] = f"GPU: {gpu_util:3d}"
        else:
            task.fields["gpu"] = "GPU: N/A"
        return super().render(task)

class MemoryUsageColumn(ProgressColumn):
    """Custom column that displays current memory usage in MB."""
    def __init__(self):
        self.process = psutil.Process()

    def render(self, task):
        mem_mb = self.process.memory_info().rss / (1024 ** 2)
        return Text(f"{mem_mb:6.1f} MB", style="bold cyan")

class ResourcePanels:
    """Create panels for CPU, RAM, and GPU usage"""
    def __init__(self, refresh_seconds: float = 2.0):
        self.cpu_percent = 0
        self.ram_percent = 0
        self.gpu_percent = 0
        self.refresh_seconds = refresh_seconds
        self.last_update = 0.0
        self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0) if GPU_AVAILABLE else None

    def update(self):
        """Update current usage values"""
        now = time.monotonic()
        if now - self.last_update < self.refresh_seconds:
            return
        self.last_update = now
        self.cpu_percent = psutil.cpu_percent(interval=None)
        self.ram_percent = psutil.virtual_memory().percent
        if self.gpu_handle is not None:
            util = pynvml.nvmlDeviceGetUtilizationRates(self.gpu_handle)
            self.gpu_percent = util.gpu
        else:
            self.gpu_percent = None

    def render(self):
        """Return a Columns object with panels"""
        panels = [
            Panel(f"{self.cpu_percent:.0f}%", title="CPU", style="bold green"),
            Panel(f"{self.ram_percent:.0f}%", title="RAM", style="bold magenta"),
        ]
        if self.gpu_percent is not None:
            panels.append(Panel(f"{self.gpu_percent:.0f}%", title="GPU", style="bold yellow"))
        return Columns(panels)

class ProgressWithTable(Progress):
    def __init__(
        self,
        table_max_rows: int,
        *,
        mode: str = "full",
        show_resources: bool = True,
        resource_refresh_seconds: float = 2.0,
        **kwargs,
    ) -> None:
        self.mode = mode
        self.show_resources = show_resources and mode != "minimal"
        self.results = deque(maxlen=table_max_rows)
        self.update_table()
        self.resource_panels = (
            ResourcePanels(resource_refresh_seconds) if self.show_resources else None
        )
        super().__init__(TextColumn("[progress.description]{task.description}"),
                        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                        *([] if mode == "minimal" else [SpinnerColumn(spinner_name="runner")]),
                        BarColumn(),
                        MofNCompleteColumn(),
                        TextColumn("•"),
                        TimeElapsedColumn(),
                        TextColumn("•"),
                        TimeRemainingColumn(),
                        **kwargs)

    def update_table(self, result: tuple[str, ...] | None = None):
        if result is not None:
            self.results.append(result)
        table = Table(show_header=True, header_style="bold cyan")
        table.add_column("Train Loss", justify="right", width=22)
        table.add_column("Val Loss", justify="right", width=22)

        for row_cells in self.results:
            table.add_row(*row_cells)

        self.table = table

    def get_renderable(self) -> ConsoleRenderable | RichCast | str:
        renderables = list(self.get_renderables())
        if self.mode == "full":
            renderables.insert(0, self.table)
        if self.show_resources:
            self.resource_panels.update()
            renderables.append(self.resource_panels.render())
        return Group(*renderables)


def _config_get(config, key: str, default):
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)

class CustomProgress:
    def __init__(self, config, train_steps, val_steps, current_step=0):
        self.enabled = config["enabled"]
        self.type = config["type"]
        self.mode = _config_get(config, "mode", "full")
        self.show_resources = _config_get(config, "show_resources", True)
        self.resource_refresh_seconds = _config_get(config, "resource_refresh_seconds", 2.0)
        self.refresh_per_second = _config_get(config, "refresh_per_second", 2)
        self.transient = _config_get(config, "transient", False)

        if not self.enabled:
            self.update_train = self.update_val = self.update_epochs = self.reset_train = self.reset_val = lambda: None
            self.update_table = lambda result : None
            self.close = lambda : None
            return

        if self.type == "rich":
            self.pbar = ProgressWithTable(
                5,
                console=get_console(),
                refresh_per_second=self.refresh_per_second,
                transient=self.transient,
                mode=self.mode,
                show_resources=self.show_resources,
                resource_refresh_seconds=self.resource_refresh_seconds,
            )
            self.pbar.start()
            # self.epochs_id = self.pbar.add_task("[bold green]Epochs...", total=num_epochs) # Removed
            self.train_id = self.pbar.add_task("[bold cyan]Training", total=train_steps, completed=current_step)
            self.val_id = self.pbar.add_task("[bold magenta]Validating", total=val_steps, visible=False)

            def update_val():
                self.pbar.update(self.val_id, visible=True)
                self.pbar.advance(self.val_id)

            def reset_val():
                self.pbar.reset(self.val_id, visible=False)

            #self.update_epochs = lambda: None # No-op
            self.update_train = lambda: self.pbar.advance(self.train_id)
            self.update_val = update_val
            # self.reset_train = lambda: self.pbar.reset(self.train_id) # Don't reset train, it's cumulative now
            self.reset_val = reset_val
            self.update_table = self.pbar.update_table
            self.close = lambda: self.pbar.stop()

        else:  # Default to tqdm
            from tqdm import tqdm

            # self.pbar_epochs = tqdm(total=num_epochs, desc="Epochs", position=0) # Removed
            self.pbar_train = tqdm(total=train_steps, desc="\033[1;32mTraining\033[0m", position=0, initial=current_step)
            self.pbar_val = tqdm(total=val_steps, desc="\033[1;35mValidating\033[0m", position=1)

            #self.update_epochs = lambda: None
            self.update_train = lambda: self.pbar_train.update(1)
            self.update_val = lambda: self.pbar_val.update(1)
            # self.reset_train = lambda: self.pbar_train.reset()
            self.reset_val = lambda: self.pbar_val.reset()
            self.update_table = lambda result : None
            self.close = lambda : (self.pbar_train.close(), self.pbar_val.close())
