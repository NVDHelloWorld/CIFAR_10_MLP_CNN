import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
q1 = json.load(open(BASE / "results" / "q1_results.json"))
q2 = json.load(open(BASE / "results" / "q2_results.json"))

print("=== Q1(a) ===")
for k, v in q1["q1a"].items():
    print(
        f"{k}: params={v['params']:,}, best_ep={v['best_epoch']}, "
        f"val={v['best_val_acc']*100:.2f}%, test={v['test_acc']*100:.2f}%, test_loss={v['test_loss']:.4f}"
    )

print("\n=== Q1(b) key epochs ===")
h = q1["q1b"]["history"]
best_val_ep = max(range(len(h["val_acc"])), key=lambda i: h["val_acc"][i]) + 1
print(f"Peak val epoch: {best_val_ep}, val={h['val_acc'][best_val_ep-1]*100:.2f}%")
for ep in [1, 3, 5, 8, 10, 15, 20, 30, 40]:
    i = ep - 1
    print(
        f"ep {ep:2d}: clean_tr={h['clean_train_acc'][i]*100:.2f}%, "
        f"noisy_corrupt={h['noisy_train_acc'][i]*100:.2f}%, "
        f"noisy_true={h['noisy_train_true_acc'][i]*100:.2f}%, "
        f"val={h['val_acc'][i]*100:.2f}%, L2={h['weight_l2'][i]:.1f}"
    )
print(f"Final test acc: {q1['q1b']['final_test_acc']*100:.2f}%")

print("\n=== Q2 ===")
for cond in ["clean_reused_from_q1a", "permuted_q2b", "grayscale_q2c"]:
    print(f"[{cond}]")
    for m in ["MLP-Reg", "CNN-Matched"]:
        v = q2[cond][m]
        a = v["analysis"]
        print(
            f"  {m}: val={v['best_val_acc']*100:.2f}% (ep {v['best_epoch']}), "
            f"test={v['test_acc']*100:.2f}%, loss={v['test_loss']:.4f}, "
            f"conf_corr={a['mean_conf_correct']*100:.2f}%, conf_wrong={a['mean_conf_wrong']*100:.2f}%, "
            f"hi_err={a['high_conf_err_rate_among_errors']*100:.2f}%, ece={a['ece']*100:.2f}%"
        )

print("\n=== Q2(c) CNN Per-Class Clean vs Grayscale ===")
cc = q2["clean_reused_from_q1a"]["CNN-Matched"]["analysis"]["per_class_acc"]
cg = q2["grayscale_q2c"]["CNN-Matched"]["analysis"]["per_class_acc"]
for cls in cc:
    print(f"  {cls:10s}: clean={cc[cls]*100:.2f}%, gray={cg[cls]*100:.2f}%, diff={(cg[cls]-cc[cls])*100:+.2f}%")

print("\nTop confusions (CNN Clean):", q2["clean_reused_from_q1a"]["CNN-Matched"]["analysis"]["top_confusions"][:5])
print("Top confusions (CNN Permuted):", q2["permuted_q2b"]["CNN-Matched"]["analysis"]["top_confusions"][:5])
print("Top confusions (CNN Gray):", q2["grayscale_q2c"]["CNN-Matched"]["analysis"]["top_confusions"][:5])
