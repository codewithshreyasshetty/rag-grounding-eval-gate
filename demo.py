"""Demo: grounded answers, abstention, and injection quarantine."""
from groundcheck.evaluate import build_gate, run_eval

gate = build_gate()
for q in [
    "How many days of paid annual leave do employees get?",
    "How are vendor webhook payloads signed?",
    "What is the company stock price today?",
]:
    ans = gate.answer(q)
    print(f"\nQ: {q}")
    print(f"A: {ans.text}")
    print(f"   abstained={ans.abstained} faithfulness={ans.faithfulness:.2f} "
          f"quarantined={ans.quarantined}")
    if ans.reason:
        print(f"   reason: {ans.reason}")

print("\nEval:")
for k, v in run_eval(gate).items():
    print(f"  {k}: {v}")
