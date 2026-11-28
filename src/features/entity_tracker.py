"""
Entity Interaction Graph and First-Time Novelty Tracker.

Maintains the bipartite interaction graph between Users (U) and Entities (D), specifically 
workstations (PC_IDs) and removable USB drives. In enterprise cybersecurity, an attacker or 
compromised credential often logs into a foreign workstation or inserts a rogue flash drive.

This module computes time-aware novelty and Inverse User Frequency (IUF) to penalize access 
to rare, sensitive assets far more heavily than shared common infrastructure.
"""

from collections import defaultdict
from datetime import datetime
import math
from typing import Dict, Optional, Set, Tuple

from src.ingestion.schemas import LogSource, UnifiedEvent
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class EntityNoveltyTracker:
    """
    Time-aware bipartite graph tracker between users and enterprise entities.
    
    Attributes:
        total_enterprise_users: Estimated or known size of user population |U|.
    """

    def __init__(self, total_enterprise_users: int = 1000):
        self.total_users = max(1, total_enterprise_users)
        
        # User history: user_id -> set of entity_ids previously touched
        self._user_entity_history: Dict[str, Set[str]] = defaultdict(set)
        
        # Global entity popularity: entity_id -> set of unique user_ids who have ever used it
        self._entity_user_adoption: Dict[str, Set[str]] = defaultdict(set)

    def is_first_time_entity(self, user_id: str, entity_id: str) -> bool:
        """
        Returns True if user_id has never interacted with entity_id prior to this call.
        """
        if not entity_id or not user_id:
            return False
        return entity_id not in self._user_entity_history[user_id]

    def compute_inverse_user_frequency(self, entity_id: str) -> float:
        """
        Computes the Inverse User Frequency (IUF) of an entity:
        
            IUF(d) = ln( |U| / ( |{u : d in history}| + 1 ) )
            
        High IUF indicates an exclusive, sensitive machine (e.g., Domain Controller).
        Low IUF indicates a widely-shared kiosk, cafeteria terminal, or meeting room PC.
        """
        if not entity_id:
            return 0.0

        adopters_count = len(self._entity_user_adoption[entity_id])
        iuf = math.log(self.total_users / (adopters_count + 1.0))
        return max(0.0, iuf)

    def evaluate_and_update(self, event: UnifiedEvent) -> Tuple[bool, float]:
        """
        Evaluates the entity accessed in the event for novelty, returns the risk score,
        and then records the interaction into the historical baseline.
        
        Returns:
            Tuple of (is_novel_for_user: bool, novelty_risk_score: float)
        """
        entity_id = event.pc_id
        if not entity_id:
            return False, 0.0

        is_novel = self.is_first_time_entity(event.user_id, entity_id)
        iuf = self.compute_inverse_user_frequency(entity_id)

        # Novelty score is weighted by the exclusivity/rarity of the machine
        novelty_score = iuf if is_novel else 0.0

        # Update historical state (chronologically)
        self._user_entity_history[event.user_id].add(entity_id)
        self._entity_user_adoption[entity_id].add(event.user_id)

        return is_novel, novelty_score

    def get_user_known_entities(self, user_id: str) -> Set[str]:
        """Returns the set of all entities historically accessed by this user."""
        return set(self._user_entity_history[user_id])
