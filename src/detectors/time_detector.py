"""
Sub-Detector 1: Hierarchical Circular Temporal Modeling (von Mises KDE).

Mathematical Formulation:
Standard Euclidean distance metrics fail on timestamps due to circular topology 
(23:59 and 00:01 are separated by 2 minutes, not 24 hours).
This module projects continuous event timestamps onto the unit circle S^1:
    theta_i = 2 * pi * (hour + minute/60 + second/3600) / 24

Profiles user activity using a circular von Mises Kernel Density Estimator (KDE):
    f_hat(theta) = (1 / (N * 2 * pi * I_0(kappa))) * sum_{j=1}^N exp( kappa * cos(theta - theta_j) )

Addresses the cold-start problem (new hires or employees with few historical records) 
using a Hierarchical Bayesian Prior that blends individual history with their LDAP peer-group:
    P(theta | u) = (1 - lambda_u) * f_hat_u(theta) + lambda_u * f_hat_{g(u)}(theta)
where lambda_u = exp(-eta * N_u) dynamically decays as individual observations grow.
"""

from collections import defaultdict
from datetime import datetime
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import scipy.special as sp

from src.ingestion.ldap_parser import LdapDirectory
from src.ingestion.schemas import UnifiedEvent
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def timestamp_to_radians(dt: datetime) -> float:
    """
    Maps a datetime timestamp to an angle theta in [0, 2*pi) radians on the 24-hour circle.
    """
    total_seconds = dt.hour * 3600 + dt.minute * 60 + dt.second + dt.microsecond / 1e6
    theta = 2.0 * math.pi * (total_seconds / 86400.0)
    return theta


class CircularVonMisesKDE:
    """
    Circular Kernel Density Estimator using the von Mises distribution kernel.
    
    Attributes:
        kappa: Concentration parameter (analogous to 1 / bandwidth^2).
               Higher kappa = tighter peak around observed times. Default kappa=10.0
               corresponds to an effective window of ~1.5 hours.
    """

    def __init__(self, kappa: float = 10.0):
        self.kappa = float(kappa)
        self.i0_kappa = float(sp.i0(self.kappa))
        self.sample_angles: np.ndarray = np.empty((0,), dtype=np.float64)

    def fit(self, angles: List[float]) -> "CircularVonMisesKDE":
        """Stores historical radian angles for non-parametric density estimation."""
        if angles:
            self.sample_angles = np.array(angles, dtype=np.float64)
        else:
            self.sample_angles = np.empty((0,), dtype=np.float64)
        return self

    def density(self, theta: float) -> float:
        """
        Computes f_hat(theta) probability density at a given evaluation angle theta.
        """
        N = len(self.sample_angles)
        if N == 0:
            # Uniform circular distribution when no historical observations exist: 1 / (2*pi)
            return 1.0 / (2.0 * math.pi)

        # Vectorized von Mises kernel computation: exp(kappa * cos(theta - theta_j))
        cos_diff = np.cos(theta - self.sample_angles)
        kernel_vals = np.exp(self.kappa * cos_diff)
        norm_const = 2.0 * math.pi * self.i0_kappa
        prob_density = float(np.sum(kernel_vals) / (N * norm_const))
        return max(1e-12, prob_density)


class TimeAnomalyDetector:
    """
    Hierarchical circular temporal anomaly detector.
    
    Attributes:
        ldap_directory: Optional LdapDirectory for looking up peer-group roles.
        kappa: von Mises concentration parameter.
        eta: Decay rate for peer-group blending (default eta=0.05).
        alpha: Weight balancing max single-event anomaly vs daily mean anomaly.
    """

    def __init__(
        self,
        ldap_directory: Optional[LdapDirectory] = None,
        kappa: float = 10.0,
        eta: float = 0.05,
        alpha: float = 0.7
    ):
        self.ldap_directory = ldap_directory
        self.kappa = kappa
        self.eta = eta
        self.alpha = alpha

        # User baselines: user_id -> {'weekday': KDE, 'weekend': KDE, 'count': N}
        self._user_models: Dict[str, Dict[str, Any]] = {}
        # Peer-group baselines: role -> {'weekday': KDE, 'weekend': KDE, 'count': N}
        self._role_models: Dict[str, Dict[str, Any]] = {}

        self._min_nll: float = 0.0
        self._max_nll: float = 15.0
        self.is_fitted: bool = False

    def fit_historical_events(self, events: List[UnifiedEvent]) -> "TimeAnomalyDetector":
        """
        Fits personal and peer-group temporal distributions strictly on historical baseline events.
        """
        logger.info("Fitting Hierarchical Circular Temporal Detector on %d historical events...", len(events))
        
        user_angles_weekday = defaultdict(list)
        user_angles_weekend = defaultdict(list)
        role_angles_weekday = defaultdict(list)
        role_angles_weekend = defaultdict(list)

        for ev in events:
            theta = timestamp_to_radians(ev.timestamp)
            is_weekend = ev.timestamp.weekday() >= 5
            
            # Resolve role from LDAP if directory exists
            role = "Unknown"
            if self.ldap_directory:
                rec = self.ldap_directory.get_user_record(ev.user_id, ev.timestamp)
                if rec:
                    role = rec.role

            if is_weekend:
                user_angles_weekend[ev.user_id].append(theta)
                role_angles_weekend[role].append(theta)
            else:
                user_angles_weekday[ev.user_id].append(theta)
                role_angles_weekday[role].append(theta)

        # Fit user-level models
        all_users = set(user_angles_weekday.keys()).union(set(user_angles_weekend.keys()))
        for u in all_users:
            wday_kde = CircularVonMisesKDE(kappa=self.kappa).fit(user_angles_weekday[u])
            wend_kde = CircularVonMisesKDE(kappa=self.kappa).fit(user_angles_weekend[u])
            total_n = len(user_angles_weekday[u]) + len(user_angles_weekend[u])
            self._user_models[u] = {
                "weekday": wday_kde,
                "weekend": wend_kde,
                "count": total_n
            }

        # Fit role-level peer models
        all_roles = set(role_angles_weekday.keys()).union(set(role_angles_weekend.keys()))
        for r in all_roles:
            wday_kde = CircularVonMisesKDE(kappa=self.kappa).fit(role_angles_weekday[r])
            wend_kde = CircularVonMisesKDE(kappa=self.kappa).fit(role_angles_weekend[r])
            total_n = len(role_angles_weekday[r]) + len(role_angles_weekend[r])
            self._role_models[r] = {
                "weekday": wday_kde,
                "weekend": wend_kde,
                "count": total_n
            }

        self.is_fitted = True
        logger.info(
            "Temporal models fitted: %d individual profiles, %d role peer profiles.",
            len(self._user_models),
            len(self._role_models)
        )
        return self

    def evaluate_event_nll(self, event: UnifiedEvent) -> float:
        """
        Computes Negative Log-Likelihood (NLL) of a single event under the hierarchical prior:
            NLL = -log( P(theta | u, role) )
        """
        theta = timestamp_to_radians(event.timestamp)
        is_weekend = event.timestamp.weekday() >= 5
        day_type = "weekend" if is_weekend else "weekday"

        # 1. Individual density
        user_info = self._user_models.get(event.user_id)
        if user_info:
            f_user = user_info[day_type].density(theta)
            n_obs = user_info["count"]
        else:
            f_user = 1.0 / (2.0 * math.pi)
            n_obs = 0

        # 2. Peer-group density
        role = "Unknown"
        if self.ldap_directory:
            rec = self.ldap_directory.get_user_record(event.user_id, event.timestamp)
            if rec:
                role = rec.role

        role_info = self._role_models.get(role)
        if role_info:
            f_role = role_info[day_type].density(theta)
        else:
            f_role = 1.0 / (2.0 * math.pi)

        # 3. Hierarchical Bayesian blending: lambda = exp(-eta * N_u)
        lambda_u = math.exp(-self.eta * n_obs)
        blended_prob = (1.0 - lambda_u) * f_user + lambda_u * f_role

        nll = -math.log(max(1e-12, blended_prob))
        return nll

    def score_user_day(self, daily_events: List[UnifiedEvent]) -> Tuple[float, Optional[UnifiedEvent]]:
        """
        Scores an entire user-day based on the events performed on that day.
        
        Returns:
            Tuple of:
            - Normalized temporal anomaly score in [0, 1]
            - The most anomalous event responsible for the peak score (for SOC explainability drilldown)
        """
        if not daily_events:
            return 0.0, None

        nlls = [self.evaluate_event_nll(ev) for ev in daily_events]
        max_idx = int(np.argmax(nlls))
        max_nll = nlls[max_idx]
        mean_nll = float(np.mean(nlls))

        # Composite score balancing peak anomaly vs sustained off-hours presence
        composite_nll = self.alpha * max_nll + (1.0 - self.alpha) * mean_nll

        # Min-max normalization bounded to [0, 1]
        denom = max(1e-6, self._max_nll - self._min_nll)
        norm_score = (composite_nll - self._min_nll) / denom
        norm_score = float(np.clip(norm_score, 0.0, 1.0))

        worst_event = daily_events[max_idx]
        return norm_score, worst_event
