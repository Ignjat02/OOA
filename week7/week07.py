import math
import numpy as np
import time
import matplotlib.pyplot as plt

N = 20

factorial  = math.factorial(N)
result_a = factorial ** 3

print(result_a)

def opt_funct(xa,xb,xc,N):
    
    f_opt = (np.sqrt(xa) + np.sqrt(xb) + np.sqrt(xc) - 2*(np.sqrt(N))) ** 2
    f_max = np.max(f_opt)

    return f_max;

def tsp(xa, xb, xc, i, i_tot, d_max=4, d_min=1):
   
    arrays = [xa.copy(), xb.copy(), xc.copy()]

    d = int(round((d_min - d_max) / (i_tot - 1) * i + d_max))
    d = max(1, d)

    n = len(xa)
    for _ in range(d):
        #random array
        arr = arrays[np.random.randint(0, 3)]
        
        #random index of random array
        idx1 = np.random.randint(0, n)
        idx2 = np.random.randint(0, n)
        while idx2 == idx1:
            idx2 = np.random.randint(0, n)

        arr[idx1], arr[idx2] = arr[idx2], arr[idx1]

    return arrays[0], arrays[1], arrays[2]



def simulated_annealing(xa, xb, xc, N=20, i_tot=100000, T0=20.0, T_end=0.00001, d_max=4, d_min=1):
    # params
    xa, xb, xc = xa.copy(), xb.copy(), xc.copy()
    
    
    f_curr = opt_funct(xa, xb, xc, N)
    f_best = f_curr
    xa_best, xb_best, xc_best = xa.copy(), xb.copy(), xc.copy()
    
    a = (T_end / T0) ** (1 / i_tot)
    T = T0
    graph = np.zeros(i_tot)
    
    for i in range(i_tot):
        xa_new, xb_new, xc_new = tsp(xa, xb, xc, i, i_tot, d_max=d_max, d_min=d_min)
        f_new = opt_funct(xa_new, xb_new, xc_new, N)
        delta_E = f_new - f_curr
        
        if delta_E <= 0 or np.random.rand() < np.exp(-delta_E / T):
            xa, xb, xc = xa_new, xb_new, xc_new
            f_curr = f_new
            
        if f_curr < f_best:
            f_best = f_curr
            xa_best, xb_best, xc_best = xa.copy(), xb.copy(), xc.copy()
            
        graph[i] = f_curr
        T = a * T
        
    return xa_best, xb_best, xc_best, f_best, graph


def ten_annealings(xa,xb,xc):
    run_history= []
    for _ in range(10):

        xa,xb,xc,f_best,graph = simulated_annealing (xa,xb,xc)
        run_history.append(graph)
    
    full_history = np.concatenate(run_history)

    return xa,xb,xc,f_best,full_history

# 20 nezavisnih pokretanja ponovljenog kaljenja
num_runs = 20
all_histories = []

global_f_best = np.inf
xa_global, xb_global, xc_global = None, None, None

start_total = time.time()

for run in range(num_runs):
    start_run = time.time()

    xa_init = np.random.permutation(np.arange(1, 21))
    xb_init = np.random.permutation(np.arange(1, 21))
    xc_init = np.random.permutation(np.arange(1, 21))

    xa_res, xb_res, xc_res, f_res, history = ten_annealings(xa_init, xb_init, xc_init)
    all_histories.append(history)

    if f_res < global_f_best:
        global_f_best = f_res
        xa_global = xa_res.copy()
        xb_global = xb_res.copy()
        xc_global = xc_res.copy()

    run_time = time.time() - start_run
    elapsed = time.time() - start_total
    avg_time = elapsed / (run + 1)
    remaining = avg_time * (num_runs - (run + 1))

    print(f"Run {run + 1}/{num_runs}: f_best = {f_res:.6f} | "
          f"Trajanje: {run_time:.1f}s | Preostalo: ~{remaining / 60:.1f} min")

total_time = time.time() - start_total
print(f"\nGlobal f_best = {global_f_best} | Ukupno vreme: {total_time / 60:.1f} min")

# Matrica dimenzija (20, 1_000_000)
all_histories = np.array(all_histories)

# Kumulativni minimum za svako od 20 pokretanja
cum_mins = np.minimum.accumulate(all_histories, axis=1)

# Srednje najbolje resenje preko svih 20 pokretanja
mean_best = np.mean(cum_mins, axis=0)

# Osa iteracija (krece od 1 zbog log-log razmere)
iterations = np.arange(1, all_histories.shape[1] + 1)

# Grafik 1: Kumulativni minimum (20 krivih na istom grafiku u log-log razmeri)
plt.figure(figsize=(10, 6))
for run in range(num_runs):
    plt.loglog(iterations, cum_mins[run], alpha=0.7)
plt.title("Kumulativni minimum (20 pokretanja)")
plt.xlabel("Iteracija")
plt.ylabel("f(x)")
plt.grid(True, which="both", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("kumulativni_minimum.png", dpi=300)
plt.show()

# Grafik 2: Srednje najbolje resenje u log-log razmeri
plt.figure(figsize=(10, 6))
plt.loglog(iterations, mean_best, linewidth=2)
plt.title("Srednje najbolje resenje")
plt.xlabel("Iteracija")
plt.ylabel("Srednje f(x)")
plt.grid(True, which="both", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("srednje_najbolje.png", dpi=300)
plt.show()

# Upis u ASCII fajl
with open("rezultat.txt", "w", encoding="ascii") as f:
    f.write(f"{result_a}\n")
    f.write(" ".join(map(str, xa_global)) + "\n")
    f.write(" ".join(map(str, xb_global)) + "\n")
    f.write(" ".join(map(str, xc_global)) + "\n")
    f.write(f"{global_f_best}\n")
