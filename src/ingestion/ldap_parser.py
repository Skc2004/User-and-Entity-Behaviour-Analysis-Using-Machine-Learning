"""
LDAP Organizational Hierarchy Parser and Peer-Group Registry.

Parses monthly LDAP snapshot CSVs (e.g., LDAP/2010-01.csv, LDAP/2010-02.csv) from the CERT dataset.
Maintains user-role mappings, department memberships, and builds peer groups for comparative
baseline calculation in Sub-Detectors 1, 2, and 3.
"""

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set
import pandas as pd

from src.ingestion.schemas import LdapUserRecord
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class LdapDirectory:
    """
    In-memory organizational directory holding historical snapshots of user metadata.
    Enables time-aware queries for role, department, and peer-group membership.
    """

    def __init__(self, ldap_dir: Path):
        self.ldap_dir = Path(ldap_dir)
        # Structure: user_id -> sorted list of (snapshot_date, LdapUserRecord)
        self._user_history: Dict[str, List[LdapUserRecord]] = {}
        # Structure: (snapshot_date, role) -> Set of user_ids in that role
        self._role_peers: Dict[tuple, Set[str]] = {}
        # Structure: (snapshot_date, department) -> Set of user_ids in that department
        self._dept_peers: Dict[tuple, Set[str]] = {}
        
        self._load_all_snapshots()

    def _load_all_snapshots(self) -> None:
        """Discovers and parses all monthly LDAP snapshot CSV files."""
        if not self.ldap_dir.exists():
            logger.warning("LDAP directory '%s' does not exist yet. Peer-group baselines will be empty.", self.ldap_dir)
            return

        snapshot_files = sorted(self.ldap_dir.glob("*.csv"))
        if not snapshot_files:
            logger.warning("No CSV files found in LDAP directory '%s'.", self.ldap_dir)
            return

        logger.info("Found %d monthly LDAP snapshot files. Parsing organizational hierarchy...", len(snapshot_files))
        
        for file_path in snapshot_files:
            # Filenames in CERT follow 'YYYY-MM.csv' pattern
            try:
                date_str = file_path.stem  # e.g., '2010-01'
                snapshot_date = datetime.strptime(date_str, "%Y-%m")
            except ValueError:
                logger.debug("Skipping file '%s' as it does not match expected YYYY-MM naming convention.", file_path.name)
                continue

            df = pd.read_csv(file_path)
            # Standard CERT LDAP columns: employee_name, user_id, email, role, projects,
            # business_unit, functional_unit, department, team, supervisor
            for _, row in df.iterrows():
                user_id = str(row.get("user_id", "")).strip()
                if not user_id:
                    continue

                role = str(row.get("role", "Unknown")).strip()
                dept = str(row.get("department", "Unknown")).strip()

                record = LdapUserRecord(
                    user_id=user_id,
                    employee_name=str(row.get("employee_name", "")).strip(),
                    email=str(row.get("email", "")).strip(),
                    role=role,
                    projects=str(row.get("projects", "")).strip(),
                    business_unit=str(row.get("business_unit", "")).strip(),
                    functional_unit=str(row.get("functional_unit", "")).strip(),
                    department=dept,
                    team=str(row.get("team", "")).strip(),
                    supervisor=str(row.get("supervisor", "")).strip(),
                    snapshot_date=snapshot_date
                )

                if user_id not in self._user_history:
                    self._user_history[user_id] = []
                self._user_history[user_id].append(record)

                # Track peer groups by snapshot month
                month_key = (snapshot_date.year, snapshot_date.month)
                role_key = (month_key, role)
                dept_key = (month_key, dept)

                self._role_peers.setdefault(role_key, set()).add(user_id)
                self._dept_peers.setdefault(dept_key, set()).add(user_id)

        # Sort history chronologically for each user
        for user_id in self._user_history:
            self._user_history[user_id].sort(key=lambda r: r.snapshot_date)

        logger.info(
            "LDAP hierarchy built successfully: %d unique employees indexed across %d snapshots.",
            len(self._user_history),
            len(snapshot_files)
        )

    def get_user_record(self, user_id: str, query_date: datetime) -> Optional[LdapUserRecord]:
        """
        Retrieves the employee's active record at a specific point in time.
        Uses the most recent monthly snapshot on or before query_date to avoid future leakage.
        """
        history = self._user_history.get(user_id)
        if not history:
            return None

        # Return the latest snapshot that occurred before or on query_date
        active_record = None
        for record in history:
            if record.snapshot_date <= query_date:
                active_record = record
            else:
                break
        
        # If the query_date is earlier than the first snapshot, fallback to the earliest available
        return active_record if active_record is not None else history[0]

    def get_peer_users(self, user_id: str, query_date: datetime, match_level: str = "role") -> Set[str]:
        """
        Returns the set of colleague user_ids who share the same role or department at query_date.
        
        Args:
            user_id: Target user ID.
            query_date: Point in time for peer evaluation.
            match_level: 'role' (strict) or 'department' (broader).
            
        Returns:
            Set of peer user_ids (excluding the target user_id itself).
        """
        record = self.get_user_record(user_id, query_date)
        if not record:
            return set()

        month_key = (record.snapshot_date.year, record.snapshot_date.month)
        if match_level == "role":
            peers = self._role_peers.get((month_key, record.role), set())
        else:
            peers = self._dept_peers.get((month_key, record.department), set())

        # Exclude the user themselves from their peer set
        return peers - {user_id}
