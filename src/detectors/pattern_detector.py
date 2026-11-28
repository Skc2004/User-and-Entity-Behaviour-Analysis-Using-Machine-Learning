"""
Sub-Detector 3: Contextualized Action-Entity Sequence Transformer.

Mathematical Formulation:
Standard language models applied to log analytics (e.g., vanilla DeepLog) evaluate only 
isolated action names (e.g., 'Logon' -> 'HTTP'), ignoring crucial environmental context.
In enterprise threat hunting, the exact same action sequence may be routine on a user's 
assigned workstation, but highly alarming when executed on an unfamiliar server or 
accompanied by an unregistered USB device.

This module constructs a multi-modal contextual sequence representation:
    x_k = e_{action}(a_k) \oplus e_{entity}(d_k) \oplus e_{role}(r)
where:
    - a_k in A: Action token (Logon, USB_Connect, File_Access, Email_External, HTTP_Request)
    - d_k in D: Entity context token (Known_PC, Novel_PC, USB_Storage)
    - r in R: User role derived from LDAP (e.g., Engineer, Administrator, Analyst)

Passes contextual embeddings through a self-attention encoder layer with residual connections:
    Attention(Q, K, V) = softmax( (Q * K^T) / sqrt(d_k) ) * V

Computes daily transition surprise (negative log-likelihood) and combines it with 
Inverse User Frequency (IUF) entity novelty penalties from EntityNoveltyTracker:
    s_pattern(u, t) = gamma * norm( L_seq ) + (1 - gamma) * norm( s_entity )
"""

from typing import Dict, List, Optional, Tuple
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.features.entity_tracker import EntityNoveltyTracker
from src.features.sessionizer import UserSession
from src.ingestion.ldap_parser import LdapDirectory
from src.utils.logger import setup_logger

logger = setup_logger(__name__)

ACTION_VOCAB = [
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

ENTITY_CONTEXT_VOCAB = [
    "<PAD>",
    "Known_PC",
    "Novel_PC",
    "USB_Device",
    "Shared_PC"
]

ROLE_VOCAB = [
    "<PAD>",
    "<UNK>",
    "Software Engineer",
    "IT Administrator",
    "Recruiter",
    "Executive",
    "Accountant",
    "Sales",
    "Unknown"
]


class ContextualSequenceDataset(Dataset):
    """
    Sliding-window dataset generating tuples of:
    (action_window, entity_window, role_window) -> next_action_target
    """

    def __init__(
        self,
        samples: List[Tuple[List[int], List[int], int]],
        window_size: int = 5
    ):
        self.inputs_action = []
        self.inputs_entity = []
        self.inputs_role = []
        self.targets = []

        for actions, entities, role_idx in samples:
            if len(actions) < 2:
                continue
            for i in range(1, len(actions)):
                start_idx = max(0, i - window_size)
                act_w = actions[start_idx:i]
                ent_w = entities[start_idx:i]

                # Left-pad with 0 (<PAD>) if window is shorter than window_size
                pad_len = window_size - len(act_w)
                if pad_len > 0:
                    act_w = [0] * pad_len + act_w
                    ent_w = [0] * pad_len + ent_w

                self.inputs_action.append(act_w)
                self.inputs_entity.append(ent_w)
                self.inputs_role.append(role_idx)
                self.targets.append(actions[i])

        if self.inputs_action:
            self.inputs_action = np.array(self.inputs_action, dtype=np.int64)
            self.inputs_entity = np.array(self.inputs_entity, dtype=np.int64)
            self.inputs_role = np.array(self.inputs_role, dtype=np.int64)
            self.targets = np.array(self.targets, dtype=np.int64)
        else:
            self.inputs_action = np.empty((0, window_size), dtype=np.int64)
            self.inputs_entity = np.empty((0, window_size), dtype=np.int64)
            self.inputs_role = np.empty((0,), dtype=np.int64)
            self.targets = np.empty((0,), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.inputs_action[idx], dtype=torch.long),
            torch.tensor(self.inputs_entity[idx], dtype=torch.long),
            torch.tensor(self.inputs_role[idx], dtype=torch.long),
            torch.tensor(self.targets[idx], dtype=torch.long)
        )


class ContextualTransformerNetwork(nn.Module):
    """
    Contextual Sequence Neural Network with Self-Attention.
    Concatenates Action, Entity, and Role embeddings before feeding a Transformer Encoder layer.
    """

    def __init__(
        self,
        act_vocab_size: int,
        ent_vocab_size: int,
        role_vocab_size: int,
        act_emb_dim: int = 16,
        ent_emb_dim: int = 8,
        role_emb_dim: int = 8,
        nhead: int = 2,
        dim_feedforward: int = 64,
        dropout: float = 0.1
    ):
        super().__init__()
        self.act_embedding = nn.Embedding(act_vocab_size, act_emb_dim, padding_idx=0)
        self.ent_embedding = nn.Embedding(ent_vocab_size, ent_emb_dim, padding_idx=0)
        self.role_embedding = nn.Embedding(role_vocab_size, role_emb_dim, padding_idx=0)

        self.d_model = act_emb_dim + ent_emb_dim + role_emb_dim

        # Transformer encoder layer with self-attention
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.fc_out = nn.Linear(self.d_model, act_vocab_size)

    def forward(
        self,
        actions: torch.Tensor,
        entities: torch.Tensor,
        roles: torch.Tensor
    ) -> torch.Tensor:
        # actions: (batch, seq_len), entities: (batch, seq_len), roles: (batch,)
        batch_size, seq_len = actions.shape

        e_act = self.act_embedding(actions)      # (batch, seq_len, act_emb_dim)
        e_ent = self.ent_embedding(entities)    # (batch, seq_len, ent_emb_dim)

        if roles.dim() == 0:
            roles = roles.unsqueeze(0)
        e_role = self.role_embedding(roles)     # (batch, role_emb_dim)
        if e_role.dim() == 2:
            e_role = e_role.unsqueeze(1).expand(-1, seq_len, -1)
        elif e_role.dim() == 1:
            e_role = e_role.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1)

        # Concatenate multi-modal context vectors: x = [e_a || e_e || e_r]
        x = torch.cat([e_act, e_ent, e_role], dim=-1)

        # Pass through self-attention
        encoded = self.transformer_encoder(x)

        # Output prediction from the final step's contextual state
        final_state = encoded[:, -1, :]
        logits = self.fc_out(final_state)
        return logits


class PatternAnomalyDetector:
    """
    Sub-Detector 3: Contextualized Action-Entity Sequence Transformer.
    
    Attributes:
        entity_tracker: EntityNoveltyTracker instance for tracking machine novelty and IUF.
        ldap_directory: Optional LdapDirectory for role lookups.
        gamma: Weight balancing sequence surprise vs entity novelty (default 0.6).
        window_size: Context window length for sequential transitions.
    """

    def __init__(
        self,
        entity_tracker: Optional[EntityNoveltyTracker] = None,
        ldap_directory: Optional[LdapDirectory] = None,
        gamma: float = 0.6,
        window_size: int = 5,
        learning_rate: float = 2e-3,
        epochs: int = 10,
        batch_size: int = 64,
        device: Optional[str] = None
    ):
        self.entity_tracker = entity_tracker or EntityNoveltyTracker()
        self.ldap_directory = ldap_directory
        self.gamma = gamma
        self.window_size = window_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.act_to_idx = {token: idx for idx, token in enumerate(ACTION_VOCAB)}
        self.ent_to_idx = {token: idx for idx, token in enumerate(ENTITY_CONTEXT_VOCAB)}
        self.role_to_idx = {token: idx for idx, token in enumerate(ROLE_VOCAB)}

        self.model = ContextualTransformerNetwork(
            act_vocab_size=len(ACTION_VOCAB),
            ent_vocab_size=len(ENTITY_CONTEXT_VOCAB),
            role_vocab_size=len(ROLE_VOCAB)
        ).to(self.device)

        self._max_surprise: float = 4.5
        self.is_fitted: bool = False

    def _resolve_role_idx(self, user_id: str, query_dt) -> int:
        if self.ldap_directory and query_dt:
            rec = self.ldap_directory.get_user_record(user_id, query_dt)
            if rec and rec.role in self.role_to_idx:
                return self.role_to_idx[rec.role]
        return self.role_to_idx["Unknown"]

    def _tokenize_session(self, session: UserSession) -> Tuple[List[int], List[int], int]:
        """Maps a UserSession into indexed token sequences for action, entity context, and role."""
        act_tokens = [self.act_to_idx.get(t, self.act_to_idx["<UNK>"]) for t in session.action_tokens]

        # Resolve entity context
        is_novel = self.entity_tracker.is_first_time_entity(session.user_id, session.pc_id)
        ent_label = "Novel_PC" if is_novel else "Known_PC"
        ent_idx = self.ent_to_idx.get(ent_label, self.ent_to_idx["Known_PC"])
        ent_tokens = [ent_idx] * len(act_tokens)

        role_idx = self._resolve_role_idx(session.user_id, session.start_time)
        return act_tokens, ent_tokens, role_idx

    def fit_historical_sessions(self, training_sessions: List[UserSession]) -> "PatternAnomalyDetector":
        """
        Trains the Contextual Transformer strictly on historical baseline sessions.
        """
        logger.info("Preparing contextual training dataset from %d historical sessions...", len(training_sessions))
        
        samples = []
        for s in training_sessions:
            if len(s.action_tokens) >= 2:
                samples.append(self._tokenize_session(s))
                # Seed entity tracker with normal historical workstation interactions
                if s.pc_id:
                    self.entity_tracker._user_entity_history[s.user_id].add(s.pc_id)
                    self.entity_tracker._entity_user_adoption[s.pc_id].add(s.user_id)

        dataset = ContextualSequenceDataset(samples, window_size=self.window_size)
        if len(dataset) == 0:
            logger.warning("No multi-step sequences provided to PatternDetector fit. Skipping network training.")
            self.is_fitted = True
            return self

        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        criterion = nn.CrossEntropyLoss(ignore_index=0)

        logger.info("Training Contextual Sequence Transformer on %d transitions (%s) for %d epochs...", len(dataset), self.device, self.epochs)
        
        self.model.train()
        for epoch in range(1, self.epochs + 1):
            total_loss = 0.0
            for acts, ents, roles, tgts in dataloader:
                acts, ents, roles, tgts = acts.to(self.device), ents.to(self.device), roles.to(self.device), tgts.to(self.device)
                optimizer.zero_grad()
                logits = self.model(acts, ents, roles)
                loss = criterion(logits, tgts)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(tgts)

        self.is_fitted = True
        return self

    def score_user_day_sessions(
        self,
        user_id: str,
        daily_sessions: List[UserSession]
    ) -> Tuple[float, Optional[str]]:
        """
        Scores pattern anomalies across all sessions conducted by user_id on a given calendar day.
        
        Returns:
            Tuple of:
            - Normalized pattern anomaly score s_pattern in [0, 1]
            - The most anomalous action transition string (for SOC root-cause attribution)
        """
        if not daily_sessions:
            return 0.0, None

        self.model.eval()
        total_surprise = 0.0
        transition_count = 0
        worst_nll = -1.0
        worst_transition_str: Optional[str] = None

        entity_novelty_penalty = 0.0

        for session in daily_sessions:
            # Check entity novelty
            if session.pc_id:
                is_novel = self.entity_tracker.is_first_time_entity(user_id, session.pc_id)
                if is_novel:
                    iuf = self.entity_tracker.compute_inverse_user_frequency(session.pc_id)
                    entity_novelty_penalty = max(entity_novelty_penalty, iuf)

            acts, ents, role_idx = self._tokenize_session(session)
            if len(acts) < 2:
                continue

            session_dataset = ContextualSequenceDataset([(acts, ents, role_idx)], window_size=self.window_size)
            if len(session_dataset) == 0:
                continue

            with torch.no_grad():
                for i_act, i_ent, i_role, tgt in session_dataset:
                    inp_a = i_act.unsqueeze(0).to(self.device)
                    inp_e = i_ent.unsqueeze(0).to(self.device)
                    inp_r = i_role.unsqueeze(0).to(self.device)

                    logits = self.model(inp_a, inp_e, inp_r)
                    log_probs = torch.log_softmax(logits, dim=-1)
                    nll = -log_probs[0, tgt.item()].item()

                    total_surprise += nll
                    transition_count += 1

                    if nll > worst_nll:
                        worst_nll = nll
                        prev_act = ACTION_VOCAB[i_act[-1].item()]
                        next_act = ACTION_VOCAB[tgt.item()]
                        pc_ctx = "Novel_PC" if "Novel_PC" in session.pc_id else session.pc_id
                        worst_transition_str = f"Unusual transition: '{prev_act}' -> '{next_act}' on {pc_ctx}"

        mean_surprise = total_surprise / max(1, transition_count)
        norm_seq = float(np.clip(mean_surprise / self._max_surprise, 0.0, 1.0))

        # Logistic saturation for entity novelty penalty: IUF typically 0 to ~6
        norm_ent = float(2.0 * (1.0 / (1.0 + math.exp(-entity_novelty_penalty / 2.0)) - 0.5))
        norm_ent = max(0.0, min(1.0, norm_ent))

        # Composite pattern score
        composite_score = self.gamma * norm_seq + (1.0 - self.gamma) * norm_ent
        composite_score = float(np.clip(composite_score, 0.0, 1.0))

        return composite_score, worst_transition_str
