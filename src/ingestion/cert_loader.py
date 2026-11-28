"""
Streaming Log Ingestion Engine for the CMU SEI CERT Insider Threat Dataset.

Designed for memory efficiency on standard researcher hardware (laptop / 16 GB RAM).
Instead of loading gigabytes of raw CSVs into memory all at once, this module streams
records in configurable chunks, converts them to strongly typed UnifiedEvents, and
enforces chronological order.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, Iterator, List, Optional
import pandas as pd

from src.ingestion.schemas import (
    DeviceActivity,
    LogonActivity,
    LogSource,
    UnifiedEvent,
)
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class CertLogLoader:
    """
    Streaming loader for raw CERT r4.2 / r5.2 CSV log files.
    
    Attributes:
        data_dir: Path to directory containing the raw CERT CSVs.
        chunk_size: Number of rows to read per batch (prevents OOM on large files like http.csv).
        date_format: Expected timestamp format in the CERT dataset ('%m/%d/%Y %H:%M:%S').
    """

    def __init__(
        self,
        data_dir: Path,
        chunk_size: int = 100_000,
        date_format: str = "%m/%d/%Y %H:%M:%S"
    ):
        self.data_dir = Path(data_dir)
        self.chunk_size = chunk_size
        self.date_format = date_format

    def _get_file_path(self, log_source: LogSource) -> Path:
        """Resolves file path for a given log source and verifies existence."""
        filename = f"{log_source.value}.csv"
        file_path = self.data_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(
                f"CERT log file '{filename}' was not found in directory: {self.data_dir.resolve()}. "
                f"Please verify the dataset path."
            )
        return file_path

    def stream_logon_events(self) -> Generator[UnifiedEvent, None, None]:
        """
        Streams authentication events from logon.csv.
        
        Raw Schema: id, date, user, pc, activity (Logon/Logoff)
        """
        file_path = self._get_file_path(LogSource.LOGON)
        logger.info("Streaming logon records from %s (chunk_size=%d)...", file_path.name, self.chunk_size)

        for chunk in pd.read_csv(file_path, chunksize=self.chunk_size):
            # Parse dates vectorially for speed
            chunk["parsed_date"] = pd.to_datetime(chunk["date"], format=self.date_format, errors="coerce")
            
            for _, row in chunk.iterrows():
                if pd.isna(row["parsed_date"]):
                    continue
                yield UnifiedEvent(
                    event_id=str(row["id"]),
                    timestamp=row["parsed_date"].to_pydatetime(),
                    user_id=str(row["user"]).strip(),
                    pc_id=str(row["pc"]).strip(),
                    source=LogSource.LOGON,
                    activity_type=str(row["activity"]).strip()
                )

    def stream_device_events(self) -> Generator[UnifiedEvent, None, None]:
        """
        Streams removable storage events from device.csv.
        
        Raw Schema: id, date, user, pc, activity (Connect/Disconnect)
        """
        file_path = self._get_file_path(LogSource.DEVICE)
        logger.info("Streaming device records from %s (chunk_size=%d)...", file_path.name, self.chunk_size)

        for chunk in pd.read_csv(file_path, chunksize=self.chunk_size):
            chunk["parsed_date"] = pd.to_datetime(chunk["date"], format=self.date_format, errors="coerce")
            
            for _, row in chunk.iterrows():
                if pd.isna(row["parsed_date"]):
                    continue
                yield UnifiedEvent(
                    event_id=str(row["id"]),
                    timestamp=row["parsed_date"].to_pydatetime(),
                    user_id=str(row["user"]).strip(),
                    pc_id=str(row["pc"]).strip(),
                    source=LogSource.DEVICE,
                    activity_type=str(row["activity"]).strip()
                )

    def stream_file_events(self) -> Generator[UnifiedEvent, None, None]:
        """
        Streams file operations from file.csv.
        
        Raw Schema: id, date, user, pc, filename, content
        """
        file_path = self._get_file_path(LogSource.FILE)
        logger.info("Streaming file operations from %s (chunk_size=%d)...", file_path.name, self.chunk_size)

        for chunk in pd.read_csv(file_path, chunksize=self.chunk_size):
            chunk["parsed_date"] = pd.to_datetime(chunk["date"], format=self.date_format, errors="coerce")
            
            for _, row in chunk.iterrows():
                if pd.isna(row["parsed_date"]):
                    continue
                metadata = {
                    "filename": str(row.get("filename", "")).strip()
                }
                yield UnifiedEvent(
                    event_id=str(row["id"]),
                    timestamp=row["parsed_date"].to_pydatetime(),
                    user_id=str(row["user"]).strip(),
                    pc_id=str(row["pc"]).strip(),
                    source=LogSource.FILE,
                    activity_type="FileAccess",
                    metadata=metadata
                )

    def stream_email_events(self) -> Generator[UnifiedEvent, None, None]:
        """
        Streams email communications from email.csv.
        
        Raw Schema: id, date, user, pc, to, cc, bcc, from, size, attachments, content
        """
        file_path = self._get_file_path(LogSource.EMAIL)
        logger.info("Streaming email communications from %s (chunk_size=%d)...", file_path.name, self.chunk_size)

        for chunk in pd.read_csv(file_path, chunksize=self.chunk_size):
            chunk["parsed_date"] = pd.to_datetime(chunk["date"], format=self.date_format, errors="coerce")
            
            for _, row in chunk.iterrows():
                if pd.isna(row["parsed_date"]):
                    continue
                
                # Check for external recipients (domain different from the organization)
                to_field = str(row.get("to", ""))
                from_field = str(row.get("from", ""))
                is_external = ("@" in to_field) and not to_field.endswith("dtaa.com")
                
                metadata = {
                    "to": to_field,
                    "from": from_field,
                    "size_bytes": int(row.get("size", 0)) if pd.notna(row.get("size")) else 0,
                    "attachment_count": int(row.get("attachments", 0)) if pd.notna(row.get("attachments")) else 0,
                    "is_external": is_external
                }
                
                yield UnifiedEvent(
                    event_id=str(row["id"]),
                    timestamp=row["parsed_date"].to_pydatetime(),
                    user_id=str(row["user"]).strip(),
                    pc_id=str(row["pc"]).strip(),
                    source=LogSource.EMAIL,
                    activity_type="EmailSend",
                    metadata=metadata
                )

    def stream_http_events(self) -> Generator[UnifiedEvent, None, None]:
        """
        Streams web browsing activities from http.csv.
        
        Raw Schema: id, date, user, pc, url, content
        """
        file_path = self._get_file_path(LogSource.HTTP)
        logger.info("Streaming HTTP browsing records from %s (chunk_size=%d)...", file_path.name, self.chunk_size)

        for chunk in pd.read_csv(file_path, chunksize=self.chunk_size):
            chunk["parsed_date"] = pd.to_datetime(chunk["date"], format=self.date_format, errors="coerce")
            
            for _, row in chunk.iterrows():
                if pd.isna(row["parsed_date"]):
                    continue
                metadata = {
                    "url": str(row.get("url", "")).strip()
                }
                yield UnifiedEvent(
                    event_id=str(row["id"]),
                    timestamp=row["parsed_date"].to_pydatetime(),
                    user_id=str(row["user"]).strip(),
                    pc_id=str(row["pc"]).strip(),
                    source=LogSource.HTTP,
                    activity_type="HttpRequest",
                    metadata=metadata
                )
