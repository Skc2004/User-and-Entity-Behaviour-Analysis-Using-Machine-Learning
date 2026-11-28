"""
Temporal Splitter enforcing strict zero-leakage chronological boundaries.

In cybersecurity UEBA research, random k-fold cross-validation is a fatal scientific flaw 
because it allows future behavioral observations to inform past baselines.
This module enforces an irreversible chronological boundary (T_split):
- Baseline Window [T_start, T_split): Used strictly for unsupervised profile building.
- Evaluation Window [T_split, T_end): Evaluated sequentially day-by-day.
"""

from datetime import datetime
from typing import Generator, Iterator, List, Optional, Tuple
import pandas as pd

from src.ingestion.schemas import UnifiedEvent
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class ChronologicalSplitter:
    """
    Enforces strict temporal boundaries on log streams and feature matrices.
    
    Attributes:
        split_date: Datetime marking the boundary between baseline training and test evaluation.
        train_start_date: Optional lower bound for the training window.
        test_end_date: Optional upper bound for the testing window.
    """

    def __init__(
        self,
        split_date: datetime,
        train_start_date: Optional[datetime] = None,
        test_end_date: Optional[datetime] = None
    ):
        self.split_date = split_date
        self.train_start_date = train_start_date
        self.test_end_date = test_end_date

        if train_start_date and train_start_date >= split_date:
            raise ValueError(f"train_start_date ({train_start_date}) must be strictly before split_date ({split_date}).")
        if test_end_date and test_end_date <= split_date:
            raise ValueError(f"test_end_date ({test_end_date}) must be strictly after split_date ({split_date}).")

    def split_dataframe(
        self,
        df: pd.DataFrame,
        timestamp_col: str = "date"
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Splits a DataFrame chronologically based on a timestamp column.
        
        Args:
            df: DataFrame to split.
            timestamp_col: Name of column containing datetime objects.
            
        Returns:
            Tuple of (train_df, test_df).
        """
        if timestamp_col not in df.columns:
            raise KeyError(f"Timestamp column '{timestamp_col}' not found in DataFrame.")

        # Ensure datetime typing
        series = pd.to_datetime(df[timestamp_col])

        train_mask = series < self.split_date
        if self.train_start_date:
            train_mask = train_mask & (series >= self.train_start_date)

        test_mask = series >= self.split_date
        if self.test_end_date:
            test_mask = test_mask & (series <= self.test_end_date)

        train_df = df[train_mask].copy()
        test_df = df[test_mask].copy()

        logger.info(
            "Chronological split complete: Train=%d records [min=%s, max=%s], Test=%d records [min=%s, max=%s].",
            len(train_df),
            train_df[timestamp_col].min() if not train_df.empty else "N/A",
            train_df[timestamp_col].max() if not train_df.empty else "N/A",
            len(test_df),
            test_df[timestamp_col].min() if not test_df.empty else "N/A",
            test_df[timestamp_col].max() if not test_df.empty else "N/A",
        )

        # Scientific integrity check: Assert zero overlap
        if not train_df.empty and not test_df.empty:
            assert train_df[timestamp_col].max() < test_df[timestamp_col].min(), (
                "Data Leakage Violation: Maximum training timestamp must be strictly less "
                "than minimum test timestamp."
            )

        return train_df, test_df

    def split_event_stream(
        self,
        events: Iterator[UnifiedEvent]
    ) -> Tuple[List[UnifiedEvent], List[UnifiedEvent]]:
        """
        Partitions an iterator of UnifiedEvents into train and test collections.
        """
        train_events: List[UnifiedEvent] = []
        test_events: List[UnifiedEvent] = []

        for event in events:
            t = event.timestamp
            if self.train_start_date and t < self.train_start_date:
                continue
            if self.test_end_date and t > self.test_end_date:
                continue

            if t < self.split_date:
                train_events.append(event)
            else:
                test_events.append(event)

        return train_events, test_events
