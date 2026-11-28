"""
User-Day Aggregator for Enterprise Activity Logs.

Transforms raw chronological streams of UnifiedEvents into structured daily feature vectors 
v_{u, t} in R^D per user-day. In enterprise UEBA, the user-day is the standard operational unit 
of analysis used by Security Operations Centers (SOCs) for risk triage and alert investigations.
"""

from collections import defaultdict
from datetime import date, datetime
from typing import Dict, Iterator, List, Optional, Set, Tuple
import pandas as pd

from src.ingestion.ldap_parser import LdapDirectory
from src.ingestion.schemas import (
    DeviceActivity,
    LogonActivity,
    LogSource,
    UnifiedEvent,
    UserDayActivitySummary,
)
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class UserDayExtractor:
    """
    Aggregates atomic events into structured user-day feature vectors.
    
    Attributes:
        ldap_directory: Optional LdapDirectory instance for enriching user-days 
                        with time-aware roles and departments.
        work_start_hour: Start of standard business hours (default 08:00).
        work_end_hour: End of standard business hours (default 18:00).
    """

    def __init__(
        self,
        ldap_directory: Optional[LdapDirectory] = None,
        work_start_hour: int = 8,
        work_end_hour: int = 18
    ):
        self.ldap_directory = ldap_directory
        self.work_start_hour = work_start_hour
        self.work_end_hour = work_end_hour

    def process_events(
        self,
        events: Iterator[UnifiedEvent]
    ) -> pd.DataFrame:
        """
        Consumes an iterator of UnifiedEvents and returns a structured pandas DataFrame 
        where each row represents exactly one user-day (u, t).
        """
        # Intermediate accumulator keyed by (user_id, calendar_date)
        # Using defaultdict to avoid key existence checks in hot loops
        records: Dict[Tuple[str, date], Dict[str, Any]] = defaultdict(
            lambda: {
                "logon_count": 0,
                "logoff_count": 0,
                "after_hours_logon_count": 0,
                "after_hours_activity_count": 0,
                "usb_connect_count": 0,
                "usb_disconnect_count": 0,
                "file_access_count": 0,
                "email_internal_count": 0,
                "email_external_count": 0,
                "email_attachment_count": 0,
                "email_total_bytes": 0,
                "http_request_count": 0,
                "pcs_used": set(),
                "usb_devices_used": set()
            }
        )

        event_counter = 0
        for event in events:
            event_counter += 1
            cal_date = event.timestamp.date()
            key = (event.user_id, cal_date)
            row = records[key]

            # Track unique workstations touched
            if event.pc_id:
                row["pcs_used"].add(event.pc_id)

            # Check for after-hours activity (weekends or outside 8 AM - 6 PM)
            is_after_hours = event.is_after_hours(self.work_start_hour, self.work_end_hour)
            if is_after_hours:
                row["after_hours_activity_count"] += 1

            # Dispatch by log source
            if event.source == LogSource.LOGON:
                if event.activity_type == LogonActivity.LOGON.value:
                    row["logon_count"] += 1
                    if is_after_hours:
                        row["after_hours_logon_count"] += 1
                elif event.activity_type == LogonActivity.LOGOFF.value:
                    row["logoff_count"] += 1

            elif event.source == LogSource.DEVICE:
                if event.activity_type == DeviceActivity.CONNECT.value:
                    row["usb_connect_count"] += 1
                elif event.activity_type == DeviceActivity.DISCONNECT.value:
                    row["usb_disconnect_count"] += 1
                # Track USB device ID if provided in metadata
                usb_id = event.metadata.get("device_id") or event.pc_id
                row["usb_devices_used"].add(usb_id)

            elif event.source == LogSource.FILE:
                row["file_access_count"] += 1

            elif event.source == LogSource.EMAIL:
                is_ext = event.metadata.get("is_external", False)
                if is_ext:
                    row["email_external_count"] += 1
                else:
                    row["email_internal_count"] += 1
                
                row["email_attachment_count"] += event.metadata.get("attachment_count", 0)
                row["email_total_bytes"] += event.metadata.get("size_bytes", 0)

            elif event.source == LogSource.HTTP:
                row["http_request_count"] += 1

        logger.info("Processed %d atomic events into %d distinct user-day buckets.", event_counter, len(records))

        # Flatten accumulator into final tabular format
        rows = []
        for (user_id, cal_date), data in records.items():
            ref_dt = datetime.combine(cal_date, datetime.min.time())
            
            # Resolve role and department from LDAP snapshot if available
            role = "Unknown"
            dept = "Unknown"
            if self.ldap_directory:
                ldap_record = self.ldap_directory.get_user_record(user_id, ref_dt)
                if ldap_record:
                    role = ldap_record.role
                    dept = ldap_record.department

            row_dict = {
                "user_id": user_id,
                "date": cal_date,
                "role": role,
                "department": dept,
                "logon_count": data["logon_count"],
                "logoff_count": data["logoff_count"],
                "after_hours_logon_count": data["after_hours_logon_count"],
                "after_hours_activity_count": data["after_hours_activity_count"],
                "usb_connect_count": data["usb_connect_count"],
                "usb_disconnect_count": data["usb_disconnect_count"],
                "file_access_count": data["file_access_count"],
                "email_internal_count": data["email_internal_count"],
                "email_external_count": data["email_external_count"],
                "email_attachment_count": data["email_attachment_count"],
                "email_total_bytes": data["email_total_bytes"],
                "http_request_count": data["http_request_count"],
                "unique_pcs_used": len(data["pcs_used"]),
                "unique_usb_devices": len(data["usb_devices_used"])
            }
            rows.append(row_dict)

        df = pd.DataFrame(rows)
        if not df.empty:
            # Sort chronologically, then by user
            df.sort_values(by=["date", "user_id"], inplace=True)
            df.reset_index(drop=True, inplace=True)

        return df
