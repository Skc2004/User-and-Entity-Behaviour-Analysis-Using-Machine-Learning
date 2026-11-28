"""
DeepLog-style Recurrent Sequence Baseline (Du et al., ACM CCS 2017; Lu & Wong, 2019).

Models discrete sequences of user activities using an LSTM language model.
Learns the normal sequential syntax of daily enterprise sessions (e.g., Logon -> HTTP -> File -> Logoff).
Anomalies are detected when actual action transitions deviate from the model's top-k predicted 
transitions or incur high cross-entropy surprise:

    Surprise(Seq) = - (1 / K) * sum_{k=1}^K log P(a_{k+1} | a_1, ..., a_k)
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.features.sessionizer import UserSession
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

STANDARD_VOCABULARY = [
    "<PAD>",
    "<UNK>",
    "Logon",
    "Logoff",
    "USB_Connect",
    "USB_Disconnect",
    "File_Access",
    "Email_Internal",
    "Email_External",
    "HTTP_Request"
]


class SequenceDataset(Dataset):
    """Prepares sliding-window input/target sequence pairs for next-token prediction."""

    def __init__(self, sequences: List[List[int]], window_size: int = 5):
        self.inputs = []
        self.targets = []

        for seq in sequences:
            if len(seq) < 2:
                continue
            for i in range(1, len(seq)):
                start_idx = max(0, i - window_size)
                window = seq[start_idx:i]
                # Pad left if window is shorter than window_size
                if len(window) < window_size:
                    window = [0] * (window_size - len(window)) + window
                self.inputs.append(window)
                self.targets.append(seq[i])

        self.inputs = np.array(self.inputs, dtype=np.int64) if self.inputs else np.empty((0, window_size), dtype=np.int64)
        self.targets = np.array(self.targets, dtype=np.int64) if self.targets else np.empty((0,), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.tensor(self.inputs[idx], dtype=torch.long), torch.tensor(self.targets[idx], dtype=torch.long)


class DeepLogLSTMNetwork(nn.Module):
    """Recurrent Next-Action Predictor."""

    def __init__(self, vocab_size: int, embedding_dim: int = 16, hidden_dim: int = 32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        out, (hn, cn) = self.lstm(embedded)
        # Take hidden state from the last sequence step
        logits = self.fc(out[:, -1, :])
        return logits


class DeepLogLstmBaseline:
    """
    DeepLog sequence baseline for action token streams.
    """

    def __init__(
        self,
        window_size: int = 5,
        embedding_dim: int = 16,
        hidden_dim: int = 32,
        learning_rate: float = 2e-3,
        epochs: int = 10,
        batch_size: int = 64,
        device: Optional[str] = None
    ):
        self.window_size = window_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Build vocabulary lookup table
        self.token_to_idx: Dict[str, int] = {token: idx for idx, token in enumerate(STANDARD_VOCABULARY)}
        self.vocab_size = len(STANDARD_VOCABULARY)
        self.model = DeepLogLSTMNetwork(self.vocab_size, self.embedding_dim, self.hidden_dim).to(self.device)
        self.is_fitted = False
        self._max_surprise = 5.0

    def _tokenize(self, tokens: List[str]) -> List[int]:
        """Maps string tokens to vocabulary indices."""
        return [self.token_to_idx.get(t, self.token_to_idx["<UNK>"]) for t in tokens]

    def fit(self, training_sessions: List[UserSession]) -> "DeepLogLstmBaseline":
        """
        Fits LSTM strictly on historical normal sessions.
        """
        token_sequences = [self._tokenize(s.action_tokens) for s in training_sessions if len(s.action_tokens) >= 2]
        dataset = SequenceDataset(token_sequences, window_size=self.window_size)
        if len(dataset) == 0:
            logger.warning("No multi-step sequences provided to DeepLog fit. Skipping training.")
            self.is_fitted = True
            return self

        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss(ignore_index=0)

        logger.info("Training DeepLog LSTM on %d transitions (%s) for %d epochs...", len(dataset), self.device, self.epochs)
        self.model.train()
        for epoch in range(1, self.epochs + 1):
            total_loss = 0.0
            for batch_in, batch_target in dataloader:
                batch_in, batch_target = batch_in.to(self.device), batch_target.to(self.device)
                optimizer.zero_grad()
                logits = self.model(batch_in)
                loss = criterion(logits, batch_target)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch_target)

        self.is_fitted = True
        return self

    def score_session(self, session: UserSession) -> float:
        """
        Computes normalized cross-entropy surprise for a single session.
        Higher surprise indicates unlikely / anomalous action order.
        """
        tokens = self._tokenize(session.action_tokens)
        if len(tokens) < 2:
            return 0.0

        dataset = SequenceDataset([tokens], window_size=self.window_size)
        if len(dataset) == 0:
            return 0.0

        self.model.eval()
        total_nll = 0.0
        with torch.no_grad():
            for inp, tgt in dataset:
                inp_tensor = inp.unsqueeze(0).to(self.device)
                logits = self.model(inp_tensor)
                log_probs = torch.log_softmax(logits, dim=-1)
                nll = -log_probs[0, tgt.item()].item()
                total_nll += nll

        mean_surprise = total_nll / len(dataset)
        # Normalize to [0, 1]
        normalized = min(1.0, max(0.0, mean_surprise / self._max_surprise))
        return float(normalized)

    def score_sessions(self, sessions: List[UserSession]) -> List[float]:
        """Scores a batch of UserSessions."""
        return [self.score_session(s) for s in sessions]
