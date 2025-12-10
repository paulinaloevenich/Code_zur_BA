"""
In dieser Datei werden die Funktionen zum Plotten der Grafiken gesammelt.
"""

import numpy as np
import math
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
import matplotlib.patches as mpatches
from matplotlib.colorbar import ColorbarBase
from matplotlib.gridspec import GridSpec
import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1 import make_axes_locatable

# Plotfunktion für die Gittergrafiken 
def plot_change_A(N, agents_df, t_max, A, title, component=0):
    t_values = [0.25, 0.5, 0.75, 1.0]
    time_cols = []
    for frac in t_values:
        t_idx = int(np.floor(frac * t_max))
        col_name = f"eᵢ({t_idx})"
        if col_name not in agents_df.columns:
            col_name = "eᵢ(0)"
        time_cols.append(col_name)

    plot_cols = ["rᵢ", "eᵢ(0)"] + time_cols

    width = math.floor(np.sqrt(N))
    height = math.ceil(N / width)

    # Globale Min/Max für Farbskala
    all_values = []
    for col in plot_cols:
        for r_val in agents_df[col]:
            if isinstance(r_val, (list, np.ndarray)):
                if len(r_val) > component:
                    r_val = r_val[component]
                else:
                    r_val = np.nan

            if not (r_val is None or (isinstance(r_val, float) and np.isnan(r_val))):
                all_values.append(r_val)

    if all_values:
        global_min = min(all_values)
        global_max = max(all_values)
        if global_min == global_max:
            global_min -= 0.05
            global_max += 0.05
    else:
        global_min, global_max = 0, 1

    viridis = plt.cm.viridis
    norm = Normalize(vmin=global_min, vmax=global_max)

    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(
    title,
    fontsize=20,
    fontweight="bold",
    y=1.02
)
    gs = GridSpec(2, 4, figure=fig, width_ratios=[1, 1, 1, 0.2], wspace=0.3, hspace=0.3)
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]

    for ax, col in zip(axes, plot_cols):

        value_grid = np.full((height, width), np.nan)
        mask_grid = np.zeros((height, width), dtype=int)

        for _, row in agents_df.iterrows():
            # Position
            x, y = map(int, row["xᵢ"][:2])  #immer nur die ersten beiden Werte aus xᵢ

            # Wert extrahieren
            r_val = row[col]
            if isinstance(r_val, (list, np.ndarray)):
                if len(r_val) > component:
                    r_val = r_val[component]
                else:
                    r_val = np.nan

            # Maskierung
            if r_val is None or (isinstance(r_val, float) and np.isnan(r_val)):
                mask_grid[y, x] = 1
            else:
                mask_grid[y, x] = 2
                value_grid[y, x] = float(r_val)

        rgb_image = np.zeros((*value_grid.shape, 4))
        rgb_image[mask_grid == 0] = (1, 1, 1, 1)
        rgb_image[mask_grid == 1] = (0, 0, 0, 1)
        rgb_image[mask_grid == 2] = viridis(norm(value_grid[mask_grid == 2]))

        ax.imshow(rgb_image, origin='upper')
        ax.grid(True, color="gray", linewidth=0.5)

        # Titel
        if col == "rᵢ":
            ax.set_title("rᵢ", fontsize=22)
        elif col.startswith("eᵢ("):
            t_num = col[col.find("(")+1 : col.rfind(")")]
            ax.set_title(f"eᵢ({t_num})", fontsize=22)

    # Legende
    legend_ax = fig.add_subplot(gs[:, 3])
    legend_ax.axis('off')

    white_patch = mpatches.Patch(facecolor='white', edgecolor='black', label='Kein Agent')
    black_patch = mpatches.Patch(facecolor='black', label='NaN')
    legend_ax.legend(handles=[white_patch, black_patch], loc='upper center', frameon=True, fontsize=18)

    bbox = legend_ax.get_position()
    cax = fig.add_axes([bbox.x0, bbox.y0 + 0.05, bbox.width, bbox.height*0.6])
    cb = ColorbarBase(cax, cmap=viridis, norm=norm, orientation='vertical')

    if len(A) > component:
        A_val = A[component]
        if global_min <= A_val <= global_max:
            cax.hlines(A_val, xmin=0, xmax=1, colors='red', linewidth=2)
            cax.text(-0.8, A_val, f"A={A_val}", color='red', va='center')

    plt.show()
    
# Plotfuntion für den Anteil der NaN-Einträge
def plot_nan(all_logs, t_values, r, title):

    all_runs_array = np.array(all_logs)   # shape = (r, t_max+1)
    mean_values = np.mean(all_runs_array, axis=0)
    t_values = np.arange(all_runs_array.shape[1])
    # Colormap für Runs
    colors = plt.cm.plasma(np.linspace(0, 1, r))
    plt.figure(figsize=(10, 6))
    # Einzelne Läufe
    for i in range(r):
        plt.plot(
            t_values,
            all_logs[i],
            label=f'Durchgang {i+1}',
            color=colors[i],
            linewidth=1
        )
    # Mittelwert-Kurve
    plt.plot(
        t_values,
        mean_values,
        label='Mittelwert',
        color='black',
        linewidth=3,
        alpha=0.5
    )
    # Achsenbeschriftungen & Layout
    plt.xlabel('Zeit t', fontsize=15)
    plt.ylabel('Anteil der NaN-Einträge in den eᵢ aller Agenten', fontsize=15)
    plt.title(title)
    plt.grid(True)
    plt.ylim(0, 1)          # <<--- feste y-Achse von 0 bis 1
    plt.xlim(0, t_values[-1])
    plt.legend()
    plt.tight_layout()
    plt.show(block=False)

# Plotfunktion für die Darstellung der durchschnittlichen rho
def plot_rho_e_i_A(all_distances_runs, t_max, title):
    import numpy as np
    import matplotlib.pyplot as plt

    r = len(all_distances_runs)
    rho_means, rho_stds = [], []

    for run_idx, run_list in enumerate(all_distances_runs):
        if len(run_list) == 0:
            print(f"Run {run_idx+1} ist leer und wird übersprungen.")
            continue

        rho_time_vectors = []

        for t_idx, arr in enumerate(run_list):
            arr = np.asarray(arr)

            # Leeres Array abfangen
            if arr.size == 0:
                rho_vec = np.array([np.nan])
            # 1D numeric
            elif arr.ndim == 1 and np.issubdtype(arr.dtype, np.number):
                rho_vec = arr.astype(float)
            else:
                try:
                    rho_vec = np.array(
                        [x[2] if (x is not None and len(x) > 2) else np.nan for x in arr],
                        dtype=float
                    )
                except Exception:
                    try:
                        rho_vec = arr.reshape(arr.shape[0], -1)[:, 0].astype(float)
                    except Exception:
                        rho_vec = np.full(arr.shape[0], np.nan)

            rho_time_vectors.append(rho_vec)

        # Stacken
        try:
            run_array = np.vstack(rho_time_vectors)
        except ValueError:
            max_agents = max(v.size for v in rho_time_vectors)
            padded = []
            for v in rho_time_vectors:
                if v.size < max_agents:
                    pad = np.full(max_agents - v.size, np.nan)
                    padded.append(np.concatenate([v, pad]))
                else:
                    padded.append(v)
            run_array = np.vstack(padded)

        # agents x time
        rho_array = run_array.T

        rho_mean = np.nanmean(rho_array, axis=0)
        rho_std = np.nanstd(rho_array, axis=0)

        valid_counts = np.sum(~np.isnan(rho_array), axis=0)
        more_than_one = np.where(valid_counts > 1)[0]
        zeros = np.where(valid_counts == 0)[0]

        if more_than_one.size > 0:
            last_more_than_one = int(more_than_one[-1])
            t_only_one_start = last_more_than_one + 1
        else:
            t_only_one_start = None

        first_invalid = int(zeros[0]) if zeros.size > 0 else None
        last_t = len(valid_counts) - 1
        last_valid = int(valid_counts[last_t]) if valid_counts.size > 0 else 0

        # Informationen zu den Durchläufen printen
        if t_only_one_start is not None and t_only_one_start <= last_t and (first_invalid is None or t_only_one_start < first_invalid):
            print(f"Ab t={t_only_one_start} kann nur noch ein ρ im Run {run_idx+1} berechnet werden.")
        else:
            if last_valid > 1:
                print(f"Zum letzten Zeitschritt t={last_t} konnten noch {last_valid} ρ-Werte im Run {run_idx+1} berechnet werden.")
            elif last_valid == 1:
                print(f"Zum letzten Zeitschritt t={last_t} konnte noch ein ρ-Wert im Run {run_idx+1} berechnet werden.")
            else:
                print(f"Am letzten Zeitschritt t={last_t} gab es keine gültigen ρ-Werte im Run {run_idx+1}.")

        if first_invalid is not None:
            print(f"Ab t={first_invalid} gibt es für ρ keine reellen Einträge im Run {run_idx+1}.")
            rho_mean = rho_mean[:first_invalid]
            rho_std = rho_std[:first_invalid]
        else:
            print(f"Im Run {run_idx+1} gibt es bis zum Ende mindestens einen reellen ρ-Wert.")

        rho_means.append(rho_mean)
        rho_stds.append(rho_std)

    min_len = min(len(arr) for arr in rho_means) if rho_means else 0
    if min_len == 0:
        print("Keine Daten zum Plotten vorhanden.")
        return

    t_avg = np.arange(min_len)
    rho_avg = np.nanmean(np.array([arr[:min_len] for arr in rho_means]), axis=0)  # ohne global STD

    # ----------------------
    #       PLOT
    # ----------------------
    plt.figure(figsize=(12, 7))
    colors = plt.cm.plasma(np.linspace(0, 1, r))

    for i in range(r):
        t_run = np.arange(len(rho_means[i]))

        # Hauptteil
        plt.plot(t_run[:min_len], rho_means[i][:min_len],
                 color=colors[i], linewidth=1.5, label=f'Durchgang {i+1}')
        plt.fill_between(t_run[:min_len],
                         rho_means[i][:min_len] - rho_stds[i][:min_len],
                         rho_means[i][:min_len] + rho_stds[i][:min_len],
                         color=colors[i], alpha=0.20)

        # Verlängerung
        if len(rho_means[i]) > min_len:
            plt.plot(t_run[min_len - 1:], rho_means[i][min_len - 1:],
                     color=colors[i], linestyle='--', alpha=0.6)
            plt.fill_between(t_run[min_len - 1:],
                             rho_means[i][min_len - 1:] - rho_stds[i][min_len - 1:],
                             rho_means[i][min_len - 1:] + rho_stds[i][min_len - 1:],
                             color=colors[i], alpha=0.10)

    # Globaler Mittelwert: nur Linie
    plt.plot(t_avg, rho_avg, color='black', linewidth=2, label='Mittelwert über Runs')

    plt.xlim(0, t_max)
    plt.xlabel('Zeit t', fontsize=18)
    plt.ylabel('Durchschnitt von ρ', fontsize=18)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show(block=False)

# Plotfunktion für die Darstellung der kappa/delta
def plot_kappa_o_delta_e_i_A(all_distances_runs, A, tupel_index, title):
    # Anzahl Agenten und Zeitpunkte bestimmen
    N = len(all_distances_runs[0][0])        # Länge des ersten Arrays
    T = len(all_distances_runs[0])           # Anzahl an Zeitpunkten
    t_values = list(range(T))
    max_value = len(A)

    counts_runs = []

    for run in all_distances_runs:
        # run ist eine Liste von Arrays, run[t][i] = (kappa, delta, rho)
        counts = np.zeros((max_value+1, T))

        for t in range(T):
            tuples = run[t]   # Array von Tupeln
            for k in range(max_value+1):
                counts[k, t] = np.sum([1 if tup[tupel_index] == k else 0
                                      for tup in tuples]) / N

        counts_runs.append(counts)
        
    # Tabelle nur für den letzten Zeitpunkt und Informationen zum Durchgang
    last_t_index = T - 1 
    last_counts = np.zeros((max_value+1, len(all_distances_runs))) 
    for run_idx, counts in enumerate(counts_runs): 
        last_counts[:, run_idx] = counts[:, last_t_index] 
    df_last = pd.DataFrame(np.flipud(last_counts), 
                           index=[f'{k}' for k in reversed(range(max_value+1))], 
                           columns=[f'Run {i+1}' for i in range(len(all_distances_runs))]) 
    greek = r'\kappa' if tupel_index == 0 else r'\delta' 
    print(f"\nAnteil der Agenten zum letzten Zeitpunkt t={last_t_index} für \"{greek}\":") 
    print(df_last)

    # Mittelwert über alle Läufe
    mean_counts = np.mean(np.array(counts_runs), axis=0)

    # Farbkarte
    colors = plt.cm.coolwarm(np.linspace(0, 1, max_value+1))

    # Symbol
    greek = r'\kappa' if tupel_index == 0 else r'\delta'

    plt.figure(figsize=(10, 6))

    # Einzelläufe
    for counts in counts_runs:
        bottom = np.zeros(T)
        for k in range(max_value+1):
            plt.plot(t_values, bottom + counts[k],
                     color=colors[k], alpha=0.5)
            bottom += counts[k]

    # Mittelwert als Stackplot
    plt.stackplot(t_values, mean_counts,
                  labels=[f'${greek}={k}$' for k in range(max_value+1)],
                  colors=colors, alpha=0.7)

    plt.xlabel('Zeit t', fontsize=14)
    plt.ylabel('Anteil der Agenten', fontsize=14)
    plt.title(title)

    # Legende umgekehrt (0 unten)
    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles[::-1], labels[::-1], loc='upper right')

    plt.xlim(0, T-1)
    plt.ylim(0, 1)
    plt.show(block=False)