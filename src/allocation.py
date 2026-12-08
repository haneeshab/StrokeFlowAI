"""
allocation.py
--------------
Resource allocation logic for hospital beds, based on predicted
stroke risk scores.

Contains two versions:
1. simple_priority_allocation  -> rule-based, easy to understand first
2. optimized_allocation         -> uses linear programming (PuLP)

Usage:
    from allocation import simple_priority_allocation, optimized_allocation
"""

import pandas as pd
import pulp


def simple_priority_allocation(patients: pd.DataFrame, available_beds: int) -> pd.DataFrame:
    """
    Rule-based allocation: sort patients by risk_score (highest first),
    assign beds until they run out.

    patients: DataFrame with columns ['patient_id', 'risk_score']
    available_beds: int, number of beds available today

    Returns the same DataFrame with an added 'allocated' column (True/False).
    """
    patients = patients.copy()
    patients = patients.sort_values("risk_score", ascending=False).reset_index(drop=True)

    patients["allocated"] = False
    patients.loc[: available_beds - 1, "allocated"] = True

    return patients


def optimized_allocation(
    patients: pd.DataFrame, available_beds: int, staff_hours: int, staff_hours_per_patient: int = 4
) -> pd.DataFrame:
    """
    Linear programming allocation using PuLP.

    Maximizes total risk_score covered, subject to:
    - number of beds available
    - total staff hours available

    patients: DataFrame with columns ['patient_id', 'risk_score']
    available_beds: int
    staff_hours: total staff hours available today
    staff_hours_per_patient: hours needed to care for one patient

    Returns the same DataFrame with an added 'allocated' column (True/False).
    """
    patients = patients.copy()
    problem = pulp.LpProblem("Bed_Allocation", pulp.LpMaximize)

    # One binary decision variable per patient: 1 = allocated, 0 = not
    decision_vars = {
        row.patient_id: pulp.LpVariable(f"assign_{row.patient_id}", cat="Binary")
        for row in patients.itertuples()
    }

    # Objective: maximize total risk score covered (treat highest-risk patients)
    problem += pulp.lpSum(
        decision_vars[row.patient_id] * row.risk_score for row in patients.itertuples()
    )

    # Constraint 1: don't exceed available beds
    problem += pulp.lpSum(decision_vars.values()) <= available_beds

    # Constraint 2: don't exceed available staff hours
    problem += (
        pulp.lpSum(decision_vars.values()) * staff_hours_per_patient <= staff_hours
    )

    problem.solve(pulp.PULP_CBC_CMD(msg=0))

    patients["allocated"] = patients["patient_id"].apply(
        lambda pid: bool(decision_vars[pid].value())
    )

    return patients


if __name__ == "__main__":
    # Quick manual test
    sample = pd.DataFrame(
        {
            "patient_id": [1, 2, 3, 4, 5],
            "risk_score": [0.9, 0.4, 0.8, 0.6, 0.3],
        }
    )

    print("Simple allocation:")
    print(simple_priority_allocation(sample, available_beds=3))

    print("\nOptimized allocation:")
    print(optimized_allocation(sample, available_beds=3, staff_hours=12))
