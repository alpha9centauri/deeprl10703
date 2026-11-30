"""Invariants for the counterfactual reward and the information available at decision time."""
import unittest
import numpy as np
from scipy.optimize import linprog

from policies import decide, fit_policy
from score_branches import bank_report, oracle


class AnalysisTests(unittest.TestCase):
    def test_screen_keeps_all_paired_ids_with_partial_restart_coverage(self):
        rows = []
        for y in (1, 0):
            arms = {arm: {"y": y, "cost": cost} for arm, cost in
                    (("direct3", 2), ("direct7", 10), ("stay", 2), ("switch", 8))}
            rows.append({"subject": "Algebra", "level": 1, "eligible": True,
                         "stay_exact_match": True, "arms": arms})
        rows[0]["arms"]["restart"] = {"y": 0, "cost": 7}
        for order in (rows, rows[::-1]):
            report = bank_report(order, resamples=20)
            self.assertEqual(report["n"], 2)
            self.assertEqual(report["arms"]["restart"]["n"], 1)
            self.assertEqual(report["arms"]["direct7"]["accuracy"], .5)
            self.assertEqual(report["hindsight_gap_at_80pct"], 0)

    def test_hindsight_bound_with_cheaper_switches_and_fractional_budget(self):
        # Switching can repair an answer, harm it, or save tokens on an equally good answer.
        a = np.array([[0,1,1,0,0],[5,8,4,2,9]])
        b = np.array([[1,0,1,1,0],[3,2,1,8,2]])
        for budget in (1,2.5,3.3,4.2,6,15):
            res = linprog(-(b[0]-a[0]), A_ub=[b[1]-a[1]],
                          b_ub=[5*budget-a[1].sum()],bounds=(0,1))
            if res.success:
                self.assertAlmostEqual(oracle(a,b,budget),(a[0].sum()-res.fun)/5)
            else:
                self.assertIsNone(oracle(a,b,budget))

    def test_gate_never_sees_sibling_outcomes_and_preserves_early_answers(self):
        rows = [{"question":f"What is {i} squared?","prefix":str(i),"prefix_lp":[-.2,-.1],
                 "eligible":True,"arms":{"direct7":{"y":1,"cost":100},
                 "stay":{"y":i%2,"cost":20},"switch":{"y":1,"cost":50}}} for i in range(8)]
        model = fit_policy(rows,"B")
        visible = [{k:v for k,v in r.items() if k!="arms"} for r in rows]
        np.testing.assert_array_equal(decide(model,rows,.3),decide(model,visible,.3))
        for rule in ("first","second",.3):
            self.assertFalse(decide(model,[{"eligible":False}],rule)[0])


if __name__ == "__main__":
    unittest.main()
