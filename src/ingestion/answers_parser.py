"""
CERT r4.2 Ground-Truth Answer Key Parser.

Parses CERT insider threat answers/scenarios files into structured,
chronologically indexed ground truth incident records for empirical
evaluation of detection systems.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import csv
import logging

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InsiderIncident:
    """Represents a validated insider threat incident from CERT ground truth."""
    scenario_id: int
    user_id: str
    start_time: datetime
    end_time: datetime
    description: str = ""

    def contains_timestamp(self, dt: datetime) -> bool:
        """Check if a given timestamp falls within this incident window."""
        return self.start_time <= dt <= self.end_time

    def contains_date_str(self, date_str: str) -> bool:
        """Check if a date string (YYYY-MM-DD) overlaps this incident window."""
        target_date = datetime.strptime(date_str, "%Y-%m-%d").date()
        return self.start_time.date() <= target_date <= self.end_time.date()


class CERTAnswersParser:
    """
    Parser for CMU SEI CERT r4.2 ground truth files.
    
    Reads answers/insiders.csv or scenario-specific files and extracts
    precise temporal intervals of malicious activity.
    """

    DATE_FORMATS = [
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
        "%m/%d/%Y",
    ]

    def __init__(self, answers_dir_or_file: Optional[Path] = None):
        self.incidents: List[InsiderIncident] = []
        self._user_incident_map: Dict[str, List[InsiderIncident]] = {}
        self._malicious_users: Set[str] = set()

        if answers_dir_or_file and Path(answers_dir_or_file).exists():
            self.load(Path(answers_dir_or_file))

    def _parse_datetime(self, dt_str: str) -> datetime:
        """Attempt parsing a timestamp string using standard CERT date formats."""
        cleaned = dt_str.strip()
        for fmt in self.DATE_FORMATS:
            try:
                return datetime.strptime(cleaned, fmt)
            except ValueError:
                continue
        raise ValueError(f"Unable to parse timestamp '{dt_str}' with known CERT formats.")

    def load(self, path: Path) -> int:
        """
        Load ground truth incidents from a file or directory.
        
        Args:
            path: Path to insiders.csv or directory containing answer files.
            
        Returns:
            Number of parsed incidents.
        """
        path = Path(path)
        if path.is_file():
            self._parse_insiders_file(path)
        elif path.is_dir():
            # Check for insiders.csv first
            csv_path = path / "insiders.csv"
            if csv_path.exists():
                self._parse_insiders_file(csv_path)
            else:
                # Search for any csv or txt files in answers directory
                for subfile in sorted(path.glob("*.csv")):
                    self._parse_insiders_file(subfile)

        # Build index structures
        self._reindex()
        logger.info(f"Loaded {len(self.incidents)} ground-truth insider incidents across {len(self._malicious_users)} users.")
        return len(self.incidents)

    def _parse_insiders_file(self, file_path: Path) -> None:
        """Parse standard CERT r4.2 insiders.csv file."""
        with open(file_path, mode="r", encoding="utf-8-sig", errors="replace") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                return

            header_lower = [h.strip().lower() for h in header]
            
            # Identify column indices
            dataset_idx = self._find_col(header_lower, ["dataset", "version", "release"])
            scenario_idx = self._find_col(header_lower, ["scenario", "scenario_id", "threat"])
            user_idx = self._find_col(header_lower, ["user", "user_id", "insider", "actor"])
            start_idx = self._find_col(header_lower, ["start", "start_time", "start_date"])
            end_idx = self._find_col(header_lower, ["end", "end_time", "end_date"])
            desc_idx = self._find_col(header_lower, ["details", "description", "notes"])

            if user_idx is None or start_idx is None or end_idx is None:
                # Try fallback column positions: scenario, details, user, start, end
                if len(header) >= 5:
                    scenario_idx, desc_idx, user_idx, start_idx, end_idx = 0, 1, 2, 3, 4
                else:
                    logger.warning(f"Skipping {file_path}: Unable to identify required columns in {header}")
                    return

            for row in reader:
                if not row or len(row) <= max(filter(lambda x: x is not None, [user_idx, start_idx, end_idx])):
                    continue
                try:
                    if dataset_idx is not None and dataset_idx < len(row):
                        ds_val = row[dataset_idx].strip()
                        if ds_val and ds_val not in ("4.2", "r4.2"):
                            continue
                    user_id = row[user_idx].strip()
                    if not user_id:
                        continue
                    start_dt = self._parse_datetime(row[start_idx])
                    end_dt = self._parse_datetime(row[end_idx])
                    
                    scen_val = 1
                    if scenario_idx is not None and scenario_idx < len(row):
                        scen_raw = "".join(filter(str.isdigit, row[scenario_idx]))
                        if scen_raw:
                            scen_val = int(scen_raw)

                    desc = row[desc_idx].strip() if desc_idx is not None and desc_idx < len(row) else ""

                    incident = InsiderIncident(
                        scenario_id=scen_val,
                        user_id=user_id,
                        start_time=start_dt,
                        end_time=end_dt,
                        description=desc,
                    )
                    self.incidents.append(incident)
                except Exception as e:
                    logger.debug(f"Row parsing warning in {file_path}: {e}")

    @staticmethod
    def _find_col(header: List[str], candidates: List[str]) -> Optional[int]:
        for idx, col in enumerate(header):
            for cand in candidates:
                if cand in col:
                    return idx
        return None

    def _reindex(self) -> None:
        """Rebuild quick lookup indexes by user."""
        self._user_incident_map.clear()
        self._malicious_users.clear()
        for inc in self.incidents:
            self._malicious_users.add(inc.user_id)
            if inc.user_id not in self._user_incident_map:
                self._user_incident_map[inc.user_id] = []
            self._user_incident_map[inc.user_id].append(inc)

    @property
    def malicious_users(self) -> Set[str]:
        """Set of all user IDs implicated in ground truth incidents."""
        return set(self._malicious_users)

    def is_malicious(self, user_id: str, date_or_dt) -> Tuple[bool, Optional[int]]:
        """
        Check if a given user activity on a specific date/datetime is ground-truth malicious.
        
        Args:
            user_id: Target user ID
            date_or_dt: String 'YYYY-MM-DD' or datetime object
            
        Returns:
            Tuple of (is_malicious: bool, scenario_id: Optional[int])
        """
        if user_id not in self._user_incident_map:
            return False, None

        if isinstance(date_or_dt, str):
            for inc in self._user_incident_map[user_id]:
                if inc.contains_date_str(date_or_dt):
                    return True, inc.scenario_id
        elif isinstance(date_or_dt, datetime):
            for inc in self._user_incident_map[user_id]:
                if inc.contains_timestamp(date_or_dt):
                    return True, inc.scenario_id
        elif hasattr(date_or_dt, "year"):  # date object
            target_date = date_or_dt
            for inc in self._user_incident_map[user_id]:
                if inc.start_time.date() <= target_date <= inc.end_time.date():
                    return True, inc.scenario_id

        return False, None

    def get_incidents_for_user(self, user_id: str) -> List[InsiderIncident]:
        """Return all incident intervals for a specific user."""
        return self._user_incident_map.get(user_id, [])
