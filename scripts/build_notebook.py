"""Generate notebook.ipynb (then execute it with scripts/run_notebook.sh)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 🎬 Cinema Scheduler — จัดรอบฉายหนังด้วย AI
**2110477 Artificial Intelligence (1/2026) — Group Project**

โจทย์: โรงหนังมี 6 โรง หนัง 8 เรื่อง เปิด 10:00–24:00 ต้องจัดรอบฉายทั้งวันให้ **ได้รายได้มากที่สุด** โดยไม่ผิดกฎ

เทียบ 5 วิธี:
| วิธี | หัวข้อในวิชา |
|---|---|
| Greedy (เลือกเรื่องที่ทำเงินที่สุด ณ ตอนนั้น) | baseline แบบที่คนทั่วไปจัด |
| Backtracking + MRV + Forward Checking | Constraint Satisfaction Problem |
| Hill Climbing | Iterative Improvement / Local Search |
| Simulated Annealing | Iterative Improvement / Local Search |
| z3 Optimize | Logic / SMT solver |
""")

code(r"""
# ---- Setup (ใช้ได้ทั้ง Colab และเครื่องตัวเอง) ----
import os, sys
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    !pip -q install z3-solver
    !apt-get -qq install -y fonts-thai-tlwg > /dev/null
    if not os.path.exists("cinema-scheduler"):
        !git clone -q https://github.com/uunws/cinema-scheduler.git
    os.chdir("cinema-scheduler")
sys.path.insert(0, "src")
os.makedirs("results", exist_ok=True)

import time, statistics, json
import pandas as pd
import matplotlib.pyplot as plt
from cinema import *
from cinema.plots import gantt, setup_thai_font
print("Thai font:", setup_thai_font())
pd.set_option("display.width", 160)
""")

md(r"""
## 1. โจทย์

**เวลา** แบ่งเป็นช่องละ 15 นาที (56 ช่องต่อวัน) หลังฉายแต่ละรอบต้องทำความสะอาด 15 นาที

**Hard constraints (ห้ามผิด)**
- H1 หนังทุกเรื่องต้องได้ฉายอย่างน้อย 1 รอบ
- H2 หนัง 18+ ห้ามเริ่มก่อน 18:00
- H3 ต้องฉายจบก่อนปิด 24:00
- H4 หนึ่งโรงฉายได้ทีละเรื่อง + เว้นทำความสะอาด

**รายได้ (สิ่งที่อยากให้มากที่สุด)** — หนังแต่ละเรื่องมี "คนอยากดูต่อวัน" กระจายตามช่วงเวลา 2 ชม. (ช่วงเย็นคนเยอะ)
รอบที่ฉายเรื่องเดียวกันในช่วงเวลาเดียวกัน **แย่งคนดูกันเอง** → คนดูจริง = min(คนอยากดู, ที่นั่งที่เปิดขาย) × ราคาตั๋ว 200 บาท

ดังนั้น AI ต้องเรียนรู้เองว่า: หนังดังควรได้โรงใหญ่ + prime time, ไม่ควรฉายเรื่องเดียวกันพร้อมกันหลายโรง, และหนังเล็กใส่โรงเล็ก
""")

code(r"""
inst = default_instance()
pd.DataFrame([{"เรื่อง": m.title, "ความยาว (นาที)": m.duration_min, "คนอยากดู/วัน": m.demand,
               "18+": "✓" if m.adult else ""} for m in inst.movies])
""")
code(r"""
pd.DataFrame([{"โรง": s.name, "ที่นั่ง": s.seats} for s in inst.screens]).T
""")
code(r"""
print("ช่วงเวลา     :", BAND_LABELS)
print("น้ำหนักคนดู  :", BAND_WEIGHT)
print(f"รายได้สูงสุดในอุดมคติ (ทุกคนที่อยากดูได้ดูหมด) = {inst.upper_bound():,} บาท  <- ทำไม่ได้จริงเพราะที่นั่ง/เวลามีจำกัด")
""")

md(r"""
## 2. การทดลองหลัก: เทียบ 5 วิธีบนโจทย์หลัก
- Greedy, Backtracking เป็น deterministic รัน 1 ครั้ง
- Hill Climbing, Simulated Annealing สุ่ม → รัน 10 seeds (เริ่มจากคำตอบของ Backtracking เหมือนกัน)
- z3 ให้เวลา 60 วินาที
""")

code(r"""
SEEDS = range(10)
rows, runs = [], {}

def add(r, seed=None):
    e = r["eval"]
    rows.append({"method": r["name"].split(" (")[0] if r["name"].startswith("Simulated") else r["name"],
                 "seed": seed, "revenue": e["revenue"], "violations": e["violations"],
                 "shows": e["n_shows"], "occupancy": round(e["occupancy"], 3), "time_sec": round(r["time_sec"], 3)})

g = greedy(inst); add(g); runs["Greedy"] = g
bt = backtracking_csp(inst); add(bt); runs["Backtracking"] = bt
print(f"Backtracking: nodes={bt['nodes']}  backtracks={bt['backtracks']}")
start = bt["schedule"]
hcs = [hill_climbing(inst, start=start, seed=s) for s in SEEDS]
sas = [simulated_annealing(inst, start=start, seed=s) for s in SEEDS]
for s, r in zip(SEEDS, hcs): add(r, s)
for s, r in zip(SEEDS, sas): add(r, s)
z = z3_optimize(inst, timeout_sec=60); add(z); runs["z3"] = z
print("z3 status:", z["status"], "(sat = พิสูจน์แล้วว่า optimal, unknown = หมดเวลา ได้คำตอบที่ดีที่สุดเท่าที่หาได้)")
runs["HC"] = max(hcs, key=lambda r: r["eval"]["revenue"])
runs["SA"] = max(sas, key=lambda r: r["eval"]["revenue"])

df = pd.DataFrame(rows)
df.to_csv("results/main_runs.csv", index=False)
summary = df.groupby("method", sort=False).agg(
    revenue_mean=("revenue", "mean"), revenue_best=("revenue", "max"), revenue_std=("revenue", "std"),
    violations=("violations", "max"), shows=("shows", "mean"), occupancy=("occupancy", "mean"),
    time_sec=("time_sec", "mean")).round(2)
base = summary.loc["Greedy", "revenue_mean"]
summary["vs_greedy_%"] = ((summary["revenue_mean"] / base - 1) * 100).round(1)
summary.to_csv("results/main_comparison.csv")
summary
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 4.5))
order = list(summary.index)
short = {"Backtracking (MRV+FC) + Greedy fill": "Backtracking\n+ Greedy fill", "Simulated Annealing": "Simulated\nAnnealing",
         "Hill Climbing": "Hill\nClimbing", "z3 Optimize": "z3 Optimize\n(60 วินาที)"}
labels = [short.get(m, m) for m in order]
err = summary["revenue_std"].fillna(0) / 1000
ax.bar(labels, summary["revenue_mean"] / 1000, yerr=err,
       color=["#9e9e9e", "#7986cb", "#4db6ac", "#ef6c00", "#8d6e63"][:len(order)], capsize=4)
for i, (v, e) in enumerate(zip(summary["revenue_mean"], err)):
    ax.text(i, v / 1000 + e + 6, f"{v/1000:,.0f}k", ha="center", fontweight="bold")
ax.set_ylabel("รายได้ต่อวัน (พันบาท)")
ax.set_ylim(summary["revenue_mean"].min() / 1000 * 0.8, summary["revenue_mean"].max() / 1000 * 1.08)
ax.set_title("รายได้เฉลี่ยของแต่ละวิธี (HC/SA เฉลี่ย 10 seeds)")
plt.tight_layout(); plt.savefig("results/revenue_comparison.png", dpi=150); plt.show()
""")

md(r"""
## 3. ตารางที่ได้หน้าตาเป็นอย่างไร (Gantt chart)
แถบสีทอง = ช่วง prime time 18:00–21:00
""")
code(r"""
fig, axes = plt.subplots(2, 1, figsize=(13, 9))
gantt(inst, runs["Greedy"]["schedule"], "Greedy", ax=axes[0], show_legend=False)
gantt(inst, runs["SA"]["schedule"], "Simulated Annealing (ดีที่สุด)", ax=axes[1])
plt.tight_layout(); plt.savefig("results/gantt_greedy_vs_sa.png", dpi=150); plt.show()
""")
code(r"""
best = runs["SA"]
tbl = pd.DataFrame(schedule_table(inst, best["schedule"]))
tbl.to_csv("results/best_schedule.csv", index=False)
print("รอบฉายของหนังแต่ละเรื่อง (SA ดีที่สุด)")
tbl.groupby("movie").agg(รอบ=("start", "count"), คนดู=("attendance", "sum"), รายได้=("revenue", "sum")).sort_values("รายได้", ascending=False)
""")

md(r"""
## 4. ทำไม SA ดีกว่า Hill Climbing — กราฟ convergence
Hill Climbing รับเฉพาะการเปลี่ยนที่ไม่แย่ลง จึงติด **local optimum** เร็ว ส่วน SA ยอมรับการเปลี่ยนที่แย่ลงได้ตอนอุณหภูมิสูง จึงหลุดออกมาหาคำตอบที่ดีกว่าได้
""")
code(r"""
hc0 = hill_climbing(inst, start=start, seed=0, max_iters=60000, patience=60000)  # ไม่หยุดก่อน เพื่อให้เทียบจำนวนรอบเท่ากัน
sa0 = simulated_annealing(inst, start=start, seed=0)
fig, ax1 = plt.subplots(figsize=(10, 4.5))
x = [i * 100 for i in range(len(sa0["history"]))]
ax1.plot([i * 100 for i in range(len(hc0["history"]))], [v / 1000 for v in hc0["history"]], label="Hill Climbing", lw=2)
ax1.plot(x, [v / 1000 for v in sa0["history"]], label="Simulated Annealing", lw=2)
ax1.axhline(runs["Greedy"]["eval"]["revenue"] / 1000, ls="--", color="gray", label="Greedy")
ax1.set_xlabel("iteration"); ax1.set_ylabel("รายได้ที่ดีที่สุดที่เจอ (พันบาท)")
ax2 = ax1.twinx(); ax2.plot(x, sa0["temps"], color="red", alpha=0.3, label="อุณหภูมิ SA"); ax2.set_yscale("log"); ax2.set_ylabel("อุณหภูมิ (log)")
ax1.legend(loc="lower right"); ax1.set_title("Convergence: HC ติด local optimum, SA ไปต่อได้")
plt.tight_layout(); plt.savefig("results/convergence.png", dpi=150); plt.show()
print(f"HC สุดท้าย {hc0['eval']['revenue']:,}  |  SA สุดท้าย {sa0['eval']['revenue']:,}  |  SA ยอมรับคำตอบที่แย่ลง {sa0['accepted_worse']:,} ครั้ง")
""")

md(r"""
## 5. Cooling schedule ของ SA มีผลแค่ไหน
- geometric: ลดอุณหภูมิแบบเอ็กซ์โพเนนเชียล (ค่าเริ่มต้นของเรา)
- linear: ลดเป็นเส้นตรง (ร้อนนานกว่า)
- fast: เย็นลงภายใน 10% แรก แล้วที่เหลือเหมือน Hill Climbing
""")
code(r"""
cool = []
for c in ["geometric", "linear", "fast"]:
    for s in range(6):
        r = simulated_annealing(inst, start=start, seed=s, cooling=c)
        cool.append({"cooling": c, "seed": s, "revenue": r["eval"]["revenue"]})
cool = pd.DataFrame(cool); cool.to_csv("results/cooling.csv", index=False)
cs = cool.groupby("cooling", sort=False)["revenue"].agg(["mean", "max", "min", "std"]).round(0)
cs
""")
code(r"""
fig, ax = plt.subplots(figsize=(7, 4))
data = [cool[cool.cooling == c]["revenue"] / 1000 for c in cs.index]
ax.boxplot(data); ax.set_xticks(range(1, len(cs.index) + 1), list(cs.index))
ax.set_ylabel("รายได้ (พันบาท)"); ax.set_title("ผลของ cooling schedule (6 seeds)")
plt.tight_layout(); plt.savefig("results/cooling.png", dpi=150); plt.show()
""")

md(r"""
## 6. ขยายขนาดโจทย์ (Scaling)
โจทย์ขนาดต่าง ๆ (สุ่มสร้าง): z3 ให้เวลา 60 วินาทีเท่ากันทุกขนาด
""")
code(r"""
sizes = [(2, 3), (4, 6), (6, 8), (10, 15)]
sc = []
for S, M in sizes:
    I = default_instance() if (S, M) == (6, 8) else random_instance(S, M, seed=1)
    res = {"Greedy": greedy(I), "Backtracking": backtracking_csp(I)}
    st = res["Backtracking"]["schedule"]
    sa_runs = [simulated_annealing(I, start=st, seed=s) for s in range(3)]
    res["Simulated Annealing"] = max(sa_runs, key=lambda r: r["eval"]["revenue"])
    res["Simulated Annealing"]["time_sec"] = statistics.mean(r["time_sec"] for r in sa_runs)
    res["z3"] = z3_optimize(I, timeout_sec=60)
    for k, r in res.items():
        sc.append({"size": f"{S} โรง × {M} เรื่อง", "method": k, "revenue": r["eval"]["revenue"],
                   "violations": r["eval"]["violations"], "time_sec": round(r["time_sec"], 2),
                   "z3_status": r.get("status", "")})
sc = pd.DataFrame(sc)
sc["% of best"] = (sc["revenue"] / sc.groupby("size")["revenue"].transform("max") * 100).round(1)
sc.to_csv("results/scaling.csv", index=False)
sc.pivot(index="size", columns="method", values="% of best").loc[[f"{S} โรง × {M} เรื่อง" for S, M in sizes]]
""")
code(r"""
sc.pivot(index="size", columns="method", values="violations").loc[[f"{S} โรง × {M} เรื่อง" for S, M in sizes]]
""")
code(r"""
piv = sc.pivot(index="size", columns="method", values="% of best").loc[[f"{S} โรง × {M} เรื่อง" for S, M in sizes]]
ax = piv.plot(kind="bar", figsize=(10, 4.5), rot=0)
ax.set_ylabel("% ของคำตอบที่ดีที่สุดในขนาดนั้น"); ax.set_ylim(50, 105); ax.set_xlabel("")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, frameon=False)
ax.set_title("เมื่อโจทย์ใหญ่ขึ้น: z3 (60 วิ) ตามไม่ทัน, SA ยังดีที่สุด")
plt.tight_layout(); plt.savefig("results/scaling.png", dpi=150); plt.show()
""")

md(r"""
## 7. Export ให้ web demo
""")
code(r"""
inst.save_json("demo/instance.json")
with open("results/best_sa_schedule.json", "w") as f:
    json.dump(runs["SA"]["schedule"], f)
print("saved demo/instance.json")
""")

md(r"""
## 8. สรุป
ดูตัวเลขจริงจากตารางด้านบน — สรุปประเด็นหลักอยู่ใน `README.md` และ `video/script.md`
1. **Greedy** เร็วที่สุดแต่มองแค่ "ตอนนี้" — ใช้หนังดังจนรอบชนกันเองในช่วงเวลาเดียวกัน และในโจทย์ใหญ่ **ลืมฉายหนังเล็ก (ผิด H1)**
2. **Backtracking + MRV + FC** หาตารางที่ "ถูกกฎ" ได้ทันที (แทบไม่ต้อง backtrack) → บทเรียน: *หาคำตอบที่ถูกง่าย แต่หาคำตอบที่ดีที่สุดยาก*
3. **Hill Climbing** ปรับปรุงได้ แต่ติด local optimum
4. **Simulated Annealing** ดีที่สุดในโจทย์ขนาดกลาง–ใหญ่ เพราะยอมถอยเพื่อไปต่อ; cooling schedule มีผล
5. **z3** แม่นในโจทย์เล็ก แต่พื้นที่ค้นหาโตแบบระเบิดเมื่อโจทย์ใหญ่ขึ้น หมดเวลาก่อนเจอคำตอบที่ดี
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb["metadata"]["colab"] = {"provenance": []}
nbf.write(nb, "notebook.ipynb")
print("notebook.ipynb written")
