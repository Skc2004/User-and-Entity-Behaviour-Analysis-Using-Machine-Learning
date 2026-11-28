"""
Deep Autoencoder Anomaly Detection Baseline (PyTorch).

Trains an unlabelled neural bottleneck network to compress and reconstruct normal daily 
activity count vectors. During evaluation, anomalous user-days that deviate from the normal 
multivariate correlation manifold incur high Mean Squared Error (MSE) reconstruction loss:

    Score_DAE(x) = (1 / D) * sum_{j=1}^D (x_j - x_hat_j)^2
"""

from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.baselines.isolation_forest import NUMERICAL_FEATURE_COLS
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class AutoencoderNetwork(nn.Module):
    """
    Symmetric fully-connected bottleneck autoencoder.
    Architecture: Input_D -> 32 -> 16 -> Latent_8 -> 16 -> 32 -> Input_D
    """

    def __init__(self, input_dim: int, latent_dim: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(0.1),
            nn.Linear(16, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(0.1),
            nn.Linear(16, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, input_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return reconstruction


class AutoencoderBaseline:
    """
    Deep Autoencoder anomaly detector with standard scaling and PyTorch training loop.
    """

    def __init__(
        self,
        latent_dim: int = 8,
        learning_rate: float = 1e-3,
        batch_size: int = 64,
        epochs: int = 15,
        device: Optional[str] = None
    ):
        self.latent_dim = latent_dim
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.feature_cols = NUMERICAL_FEATURE_COLS
        self.scaler = StandardScaler()
        self.model: Optional[AutoencoderNetwork] = None
        self._min_loss: float = 0.0
        self._max_loss: float = 1.0
        self.is_fitted: bool = False

    def _extract_and_scale(self, df: pd.DataFrame, fit_scaler: bool = False) -> np.ndarray:
        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = 0
        raw_mat = df[self.feature_cols].fillna(0).to_numpy(dtype=np.float32)
        if fit_scaler:
            return self.scaler.fit_transform(raw_mat)
        return self.scaler.transform(raw_mat)

    def fit(self, train_df: pd.DataFrame) -> "AutoencoderBaseline":
        """
        Trains the Deep Autoencoder strictly on historical training user-days.
        """
        X_scaled = self._extract_and_scale(train_df, fit_scaler=True)
        input_dim = X_scaled.shape[1]

        self.model = AutoencoderNetwork(input_dim=input_dim, latent_dim=self.latent_dim).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        criterion = nn.MSELoss()

        dataset = TensorDataset(torch.tensor(X_scaled, dtype=torch.float32))
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        logger.info("Training Autoencoder on %d user-days (%s) for %d epochs...", len(X_scaled), self.device, self.epochs)
        
        self.model.train()
        for epoch in range(1, self.epochs + 1):
            total_loss = 0.0
            for (batch_x,) in dataloader:
                batch_x = batch_x.to(self.device)
                optimizer.zero_grad()
                reconstructed = self.model(batch_x)
                loss = criterion(reconstructed, batch_x)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch_x)

            if epoch % 5 == 0 or epoch == self.epochs:
                logger.debug("Epoch %d/%d - MSE Loss: %.6f", epoch, self.epochs, total_loss / len(X_scaled))

        # Record baseline reconstruction loss range on training data
        train_losses = self._compute_reconstruction_loss(X_scaled)
        self._min_loss = float(np.min(train_losses))
        self._max_loss = float(np.percentile(train_losses, 99.5))  # Use 99.5th percentile to resist train outliers
        self.is_fitted = True

        return self

    def _compute_reconstruction_loss(self, X_scaled: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            tensor_x = torch.tensor(X_scaled, dtype=torch.float32).to(self.device)
            reconstructed = self.model(tensor_x)
            # Per-sample MSE: (1 / D) * sum( (x - x_hat)^2 )
            mse = torch.mean((tensor_x - reconstructed) ** 2, dim=1)
            return mse.cpu().numpy()

    def predict_anomaly_scores(self, df: pd.DataFrame) -> np.ndarray:
        """
        Computes normalized reconstruction anomaly scores in [0, 1].
        """
        if not self.is_fitted or self.model is None:
            raise RuntimeError("AutoencoderBaseline must be fitted before predict.")

        X_scaled = self._extract_and_scale(df, fit_scaler=False)
        losses = self._compute_reconstruction_loss(X_scaled)

        denom = max(1e-6, self._max_loss - self._min_loss)
        norm_scores = (losses - self._min_loss) / denom
        return np.clip(norm_scores, 0.0, 1.0).astype(np.float32)
