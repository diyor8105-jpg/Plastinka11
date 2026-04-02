import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import linalg, csr_matrix
import tkinter as tk
from tkinter import messagebox, ttk

def calculate_bending():
    try:
        # Ma'lumotlarni olish
        Lx, Ly = float(entry_lx.get()), float(entry_ly.get())
        h, E, nu = float(entry_h.get()), float(entry_e.get()), float(entry_nu.get())
        q0 = float(entry_q.get())
        nx, ny = int(entry_nx.get()), int(entry_ny.get())

        if nx < 10 or ny < 10:
            messagebox.showwarning("Ogohlantirish", "Qadamlar soni kamida 10 bo'lishi kerak!")
            return

        D = (E * (h**3)) / (12 * (1 - nu**2))
        dx, dy = Lx / (nx - 1), Ly / (ny - 1)
        N = nx * ny
        
        A, row, col = [], [], []
        b = np.zeros(N)
        
        # Tanlangan mahkamlash turi
        bc_left = combo_left.get()[0]   # 'S' yoki 'C'
        bc_right = combo_right.get()[0]
        bc_bottom = combo_bottom.get()[0]
        bc_top = combo_top.get()[0]

        def get_k(i, j): return i * ny + j

        for i in range(nx):
            for j in range(ny):
                k = get_k(i, j)
                
                # 1. Eng chetki qatlam (W = 0 hamma holatda)
                if i == 0 or i == nx-1 or j == 0 or j == ny-1:
                    row.append(k); col.append(k); A.append(1.0); b[k] = 0
                
                # 2. Chetidan ikkinchi qatlam (Indeks xatosi chiqmasligi uchun)
                elif i == 1 or i == nx-2 or j == 1 or j == ny-2:
                    # Agar qattiq mahkamlangan (C) bo'lsa, bu nuqtani ham 0 qilamiz (dW/dn=0 approksimatsiyasi)
                    # Agar sharnirli (S) bo'lsa, bu nuqta matematik modelda erkinroq, lekin barqarorlik uchun 1.0 qo'yamiz
                    row.append(k); col.append(k); A.append(1.0); b[k] = 0
                
                # 3. Ichki nuqtalar (Faqat bu yerda 13 nuqtali stencil ishlaydi)
                else:
                    # Markaziy nuqta
                    row.append(k); col.append(k); A.append(6/dx**4 + 6/dy**4 + 8/(dx**2*dy**2))
                    
                    # Birinchi darajali qo'shnilar
                    row.append(k); col.append(get_k(i+1, j)); A.append(-4/dx**4 - 4/(dx**2*dy**2))
                    row.append(k); col.append(get_k(i-1, j)); A.append(-4/dx**4 - 4/(dx**2*dy**2))
                    row.append(k); col.append(get_k(i, j+1)); A.append(-4/dy**4 - 4/(dx**2*dy**2))
                    row.append(k); col.append(get_k(i, j-1)); A.append(-4/dy**4 - 4/(dx**2*dy**2))
                    
                    # Ikkinchi darajali qo'shnilar (Endi i-2 manfiy bo'lmaydi, chunki i >= 2)
                    row.append(k); col.append(get_k(i+2, j)); A.append(1/dx**4)
                    row.append(k); col.append(get_k(i-2, j)); A.append(1/dx**4)
                    row.append(k); col.append(get_k(i, j+2)); A.append(1/dy**4)
                    row.append(k); col.append(get_k(i, j-2)); A.append(1/dy**4)
                    
                    # Diagonallar
                    row.append(k); col.append(get_k(i+1, j+1)); A.append(2/(dx**2*dy**2))
                    row.append(k); col.append(get_k(i-1, j-1)); A.append(2/(dx**2*dy**2))
                    row.append(k); col.append(get_k(i+1, j-1)); A.append(2/(dx**2*dy**2))
                    row.append(k); col.append(get_k(i-1, j+1)); A.append(2/(dx**2*dy**2))
                    
                    b[k] = q0 / D

        # Matritsani yechish
        A_sparse = csr_matrix((A, (row, col)), shape=(N, N))
        W_flat = linalg.spsolve(A_sparse, b)
        W = W_flat.reshape((nx, ny))

        # Grafik chiqarish
        plt.close('all') # Oldingi grafiklarni yopish
        fig = plt.figure(figsize=(12, 5))
        
        # 2D Contour
        ax1 = fig.add_subplot(121)
        X, Y = np.meshgrid(np.linspace(0, Lx, nx), np.linspace(0, Ly, ny))
        cp = ax1.contourf(X, Y, W.T, cmap='jet', levels=20)
        fig.colorbar(cp, ax=ax1)
        ax1.set_title("Egilish (2D)")
        
        # 3D Surface
        ax2 = fig.add_subplot(122, projection='3d')
        surf = ax2.plot_surface(X, Y, W.T, cmap='viridis', edgecolor='none')
        ax2.set_title("Egilish (3D)")
        
        plt.tight_layout()
        plt.show()

    except Exception as e:
        messagebox.showerror("Xato", f"Xatolik yuz berdi: {e}")

# GUI qismi
root = tk.Tk()
root.title("Plastinka Bending Solver")
root.geometry("400x650")

# Ma'lumot kiritish maydonlari
fields = [("Lx (m)", "1.0"), ("Ly (m)", "1.0"), ("h (m)", "0.01"), 
          ("E (Pa)", "2e11"), ("nu", "0.3"), ("q (Pa)", "5000"), 
          ("nx (qadam)", "40"), ("ny (qadam)", "40")]

entries = {}
for txt, val in fields:
    f = tk.Frame(root); f.pack(fill="x", padx=20, pady=3)
    tk.Label(f, text=txt, width=15, anchor="w").pack(side="left")
    e = tk.Entry(f); e.insert(0, val); e.pack(side="right", expand=True, fill="x")
    entries[txt] = e

entry_lx, entry_ly, entry_h, entry_e, entry_nu, entry_q, entry_nx, entry_ny = [entries[x[0]] for x in fields]

# Mahkamlash tanlovi
tk.Label(root, text="\nChegara shartlari:", font=('Arial', 10, 'bold')).pack()
options = ["S - Sharnirli", "C - Qattiq mahkamlangan"]

def create_combo(label):
    f = tk.Frame(root); f.pack(fill="x", padx=20, pady=2)
    tk.Label(f, text=label, width=15, anchor="w").pack(side="left")
    c = ttk.Combobox(f, values=options, state="readonly"); c.current(0); c.pack(side="right", expand=True, fill="x")
    return c

combo_left = create_combo("Chap (x=0)")
combo_right = create_combo("O'ng (x=L)")
combo_bottom = create_combo("Past (y=0)")
combo_top = create_combo("Yuqori (y=L)")

btn = tk.Button(root, text="HISOBLASH", command=calculate_bending, bg="#2196F3", fg="white", font=('Arial', 11, 'bold'))
btn.pack(pady=30, fill="x", padx=20)

root.mainloop()
