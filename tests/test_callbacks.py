import lightning.pytorch as L
import torch
from torch.utils.data import DataLoader, TensorDataset

from mfai.pytorch.callbacks import MLFlowSystemMonitorCallback


class _Model(L.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.layer = torch.nn.Linear(2, 1)

    def training_step(self, batch: list[torch.Tensor], batch_idx: int) -> torch.Tensor:
        return self.layer(batch[0]).sum()

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.1)


def test_mlflow_system_monitor_with_fast_dev_run() -> None:
    """fast_dev_run disables logging, so the callback must not require MLFlowLogger."""
    trainer = L.Trainer(
        fast_dev_run=True,
        accelerator="cpu",
        callbacks=[MLFlowSystemMonitorCallback()],
    )

    trainer.fit(_Model(), DataLoader(TensorDataset(torch.ones(4, 2)), batch_size=2))

    assert trainer.state.finished
