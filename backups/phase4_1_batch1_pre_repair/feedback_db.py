"""
SiliconPilot AI - Feedback Learning Database Module
Stores simulation-validated candidate results in a persistent SQLite database,
providing a controlled mechanism to curate high-confidence observations for ML retraining.
"""

import os
import json
import sqlite3
from datetime import datetime
from typing import Dict, Any, List, Optional
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger("src.simulation.feedback_db")

DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "data",
    "simulation_results.db"
)


class FeedbackDatabase:
    """
    Persistent SQLite storage for SPICE-in-the-loop simulation runs and ML validation errors.
    Strictly separates genuine physical simulation observations from synthetic proxies.
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or DEFAULT_DB_PATH
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Returns SQLite database connection with row factory."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Initializes database tables if they do not exist."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS simulation_history (
                    record_id TEXT PRIMARY KEY,
                    circuit_id TEXT NOT NULL,
                    topology TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    simulation_status TEXT NOT NULL,
                    model_version TEXT,
                    parameters_json TEXT NOT NULL,
                    ml_predictions_json TEXT NOT NULL,
                    spice_results_json TEXT NOT NULL,
                    errors_json TEXT NOT NULL,
                    mean_relative_error REAL,
                    verified_for_training INTEGER DEFAULT 0,
                    notes TEXT
                )
            """)
            conn.commit()

    def record_simulation(
        self,
        circuit_id: str,
        topology: str,
        parameters: Dict[str, Any],
        ml_predictions: Dict[str, Any],
        spice_results: Dict[str, Any],
        errors: Dict[str, Any],
        simulation_status: str = "Converged",
        model_version: str = "v1.0.0",
        notes: str = "",
        verified_for_training: bool = False,
    ) -> str:
        """
        Inserts a new SPICE simulation validation record into the database.

        Returns:
            Unique record_id string.
        """
        timestamp = datetime.now().isoformat()
        record_id = f"SIM_{int(datetime.now().timestamp()*1000)}"

        mean_err = errors.get("mean_relative_error_pct", 0.0)

        # Enforce rule: only genuinely Converged simulations can be verified for retraining
        is_eligible = (simulation_status == "Converged") and bool(verified_for_training)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO simulation_history (
                    record_id, circuit_id, topology, timestamp,
                    simulation_status, model_version, parameters_json,
                    ml_predictions_json, spice_results_json, errors_json,
                    mean_relative_error, verified_for_training, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record_id,
                circuit_id,
                topology,
                timestamp,
                simulation_status,
                model_version,
                json.dumps(parameters, default=str),
                json.dumps(ml_predictions, default=str),
                json.dumps(spice_results, default=str),
                json.dumps(errors, default=str),
                float(mean_err) if mean_err is not None else None,
                1 if is_eligible else 0,
                notes,
            ))
            conn.commit()

        logger.info(f"Recorded simulation run {record_id} for circuit {circuit_id} (status: {simulation_status}, verified: {is_eligible})")
        return record_id

    def get_all_records(self) -> pd.DataFrame:
        """Returns all simulation records as a pandas DataFrame."""
        conn = self._get_connection()
        try:
            query = "SELECT * FROM simulation_history ORDER BY timestamp DESC"
            df = pd.read_sql_query(query, conn)
        finally:
            conn.close()
        return df

    def get_verified_records_for_retraining(self) -> pd.DataFrame:
        """
        Retrieves ONLY verified, converged physical simulation records suitable for model retraining.
        Guarantees that unverified or failed simulations are never fed into ML training datasets.
        """
        conn = self._get_connection()
        try:
            query = """
                SELECT * FROM simulation_history 
                WHERE verified_for_training = 1 AND simulation_status = 'Converged'
                ORDER BY timestamp ASC
            """
            df = pd.read_sql_query(query, conn)
        finally:
            conn.close()
        return df

    def mark_as_verified(self, record_id: str, verified: bool = True) -> bool:
        """
        Updates the verification status of a simulation record.
        Strictly prevents marking failed or un-converged simulations as verified for retraining.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if verified:
                cursor.execute(
                    "SELECT simulation_status FROM simulation_history WHERE record_id = ?",
                    (record_id,)
                )
                row = cursor.fetchone()
                if not row or row["simulation_status"] != "Converged":
                    logger.warning(f"Cannot mark un-converged simulation {record_id} as verified for retraining.")
                    return False

            cursor.execute(
                "UPDATE simulation_history SET verified_for_training = ? WHERE record_id = ?",
                (1 if verified else 0, record_id)
            )
            conn.commit()
            return cursor.rowcount > 0

    def export_to_csv(self, output_path: str) -> bool:
        """Exports database records to a CSV file."""
        df = self.get_all_records()
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        return True
