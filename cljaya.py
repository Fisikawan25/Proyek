import numpy as np
import math
import matplotlib.pyplot as plt  # TAMBAHAN VISUALISASI: Memanggil library pembuat grafik

# ==========================================
# 1. PARAMETER RUANG PENCARIAN & ALGORITMA
# ==========================================
lb = np.array([0.0, 0.0, 10.0, 10.0])
ub = np.array([99.0, 99.0, 200.0, 200.0])
dim = 4

pop_size = 500
max_iter = 1000

# TAMBAHAN VISUALISASI: Membuat array kosong untuk menyimpan sejarah nilai terbaik
history_best = np.zeros(max_iter)

# ==========================================
# 2. FUNGSI OBJEKTIF & SISTEM PENALTI
# ==========================================
def fitness_function(x):
    x1, x2, x3, x4 = x[0], x[1], x[2], x[3]
    biaya = 0.6224*x1*x3*x4 + 1.7781*x2*(x3**2) + 3.1661*(x1**2)*x4 + 19.84*(x1**2)*x3
    
    g1 = -x1 + 0.0193*x3
    g2 = -x2 + 0.00954*x3
    g3 = -math.pi*(x3**2)*x4 - (4/3)*math.pi*(x3**3) + 1296000
    g4 = x4 - 240
    
    penalti = 0
    faktor_hukuman = 1e9
    
    if g1 > 0: penalti += faktor_hukuman * g1
    if g2 > 0: penalti += faktor_hukuman * g2
    if g3 > 0: penalti += faktor_hukuman * g3
    if g4 > 0: penalti += faktor_hukuman * g4
    
    return biaya + penalti

# ==========================================
# 3. INISIALISASI PASUKAN AGEN
# ==========================================
populasi = lb + np.random.rand(pop_size, dim) * (ub - lb)
fitness = np.zeros(pop_size)

for i in range(pop_size):
    fitness[i] = fitness_function(populasi[i])

X_best = np.copy(populasi[np.argmin(fitness)])
f_best = np.min(fitness)
X_worst = np.copy(populasi[np.argmax(fitness)])

print("Memulai Pencarian Optimasi Bejana Tekan...\n")

# ==========================================
# 4. LOOPING UTAMA ALGORITMA CLJAYA
# ==========================================
for iterasi in range(max_iter):
    for i in range(pop_size):
        X_i = populasi[i]
        P_switch = np.random.rand()
        
        # Memilih 1 teman acak untuk introspeksi, dan 2 untuk radar terminal
        kandidat_teman = [idx for idx in range(pop_size) if idx != i]
        a = np.random.choice(kandidat_teman, 1)[0]
        a_radar, b_radar = np.random.choice(kandidat_teman, 2, replace=False)
        
        r1 = np.random.rand(dim)
        r2 = np.random.rand(dim)
        r3 = np.random.rand(dim)
        
        # --- STRATEGI PERGERAKAN ---
        if P_switch <= 1/3:
            X_new = X_i + r1 * (X_best - np.abs(X_i)) - r2 * (X_worst - np.abs(X_i))
        elif P_switch <= 2/3:
            if fitness[a] < fitness[i]:
                X_new = X_i + r1 * (populasi[a] - np.abs(X_i))
            else:
                X_new = X_i - r1 * (populasi[a] - np.abs(X_i))
        else:
            X_new = X_i + r1 * (X_best - np.abs(X_i)) + r2 * (populasi[a] - np.abs(X_i)) - r3 * (X_worst - np.abs(X_i))
        
        # --- PEMERIKSAAN BATAS ---
        X_new = np.clip(X_new, lb, ub)
        
        # --- SELEKSI RAKUS ---
        f_new = fitness_function(X_new)
        if f_new < fitness[i]:
            populasi[i] = X_new
            fitness[i] = f_new
            
            if f_new < f_best:
                X_best = np.copy(X_new)
                f_best = f_new
                
    X_worst = np.copy(populasi[np.argmax(fitness)])
    
    # TAMBAHAN VISUALISASI: Menyimpan nilai terbaik di iterasi ini ke dalam array sejarah
    history_best[iterasi] = f_best

    if (iterasi + 1) % 50 == 0:
        jarak_diversitas = np.linalg.norm(populasi[a_radar] - populasi[b_radar])
        print(f"Iterasi {iterasi+1:3d}/{max_iter} | Biaya Terbaik: {f_best:12.2f} | Jarak Agen: {jarak_diversitas:.4f}")

# ==========================================
# 5. HASIL AKHIR & PLOTTING GRAFIK
# ==========================================
print("\n" + "="*45)
print("HASIL OPTIMASI AKHIR (CLJAYA)")
print("="*45)
print(f"Biaya Minimum (Cost)  : {f_best:.4f}")
print("Parameter Desain Optimal:")
print(f"x1 (Ketebalan Selongsong) : {X_best[0]:.4f}")
print(f"x2 (Ketebalan Kepala)     : {X_best[1]:.4f}")
print(f"x3 (Jari-jari Dalam)      : {X_best[2]:.4f}")
print(f"x4 (Panjang Bejana)       : {X_best[3]:.4f}")
print("="*45)

# TAMBAHAN VISUALISASI: Menggambar Kurva Konvergensi
plt.figure(figsize=(10, 6))
plt.plot(history_best, color='blue', linewidth=2, label='Biaya Minimum (f_best)')
plt.title('Kurva Konvergensi Algoritma CLJAYA', fontsize=14, fontweight='bold')
plt.xlabel('Iterasi', fontsize=12)
plt.ylabel('Nilai Fungsi Objektif (Biaya)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(fontsize=12)
plt.tight_layout()

# Menampilkan grafik ke layar
plt.show()
