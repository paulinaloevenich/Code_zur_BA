"""
Paulina Lövenich
Bachelorarbeit: Erinnerungsagenten. Entwicklung eines agentenbasierten Modells zur Untersuchung sozialer Gedächtnisse.

Diese Datei enthält den Code zur Steuerung der Simulationen. 
Damit der Code ausgeführt werden kann, 
sollten die Dateien Agenten.py, Phase1.py, Phase2.py plots.py und Hilfsfunktionen.py 
heruntergeladen im gleichen Ordner wie main.py gespeichert werden.
Außerdem sind die Hinweise zu den Parametereinstellungen und der Auswahl der Funktionen zu beachten
"""
import pandas as pd
import numpy as np

# -----------------------------
# Parameter
# -----------------------------
# deterministische Parameter: wähle natrürliche Zahlen größer als Null
r = 5 # Nummer der Durchläufe
N = 100 # Anzahl der Agenten
t_max = 50 # Annzahl der Zeitschritte
g_max = 10 # Nummer der Gruppen

# stochastische Parameter: wähle Werte größergleich Null und kleinergleich eins
mu = 0.1 # Wahrscheinlichkeit mit der ein Teilaspekt von A nicht reflextiert wird
nu = 0.5 # Wahrscheinlichkeit mit der sich ein Teilaspekt von A in der Reflexion ändert
theta = 0.1 # Vergesslichkeit der Agenten
iota = 0.5 # Unsicherheit in der Erinnerung der Agenten
sigma = 0.5 # Standardabweichung in der Unsicherheit der Agenten
tau = 0.2 # Vertrauen der Agenten
eta = 0.2 # Kontaktfreudigkeit der Agenten einer Gruppe

# Ereignis A
A = np.array([1], dtype=float)

# -----------------------------
# Importe
# -----------------------------
from Agenten import create_agents_2d, create_agents_2d_g
from Phase1 import assign_r_basic, assign_r_advanced
from Phase2 import initialize_e_i, basic_individual_update_e_i, basic_random_social_update_e_i1, basic_random_social_update_e_i2, basic_social_group_update_e_i
from plots import plot_change_A, plot_nan, plot_rho_e_i_A, plot_kappa_o_delta_e_i_A
from Hilfsfunktionen import d_e_i_A, calculate_nan_fraction_now, preview_df

# -----------------------------
# Code für die Simulation
# -----------------------------

t_values = list(range(t_max))
all_nan_fractions = []
all_distances_runs = []

for run in range(r):
    # Agenteninitialisierung - wähle zwischen create_agents_2d und create_agents_2d_g
    agents_df = create_agents_2d(N) # ODER create_agents_2d_g
    #agents_df = create_agents_2d_g(N, g_max) # ODER create_agents_2d
    
    # Phase 1 - wähle zwischen assign_r_basic und assign_r_advanced
    agents_df = assign_r_basic(agents_df, A, mu, nu) # ODER assign_r_advanced
    #agents_df = assign_r_advanced(agents_df, A, mu, nu)# ODER assign_r_basic
    
    # Phase 2
    agents_df = initialize_e_i(agents_df)
    # Listen zur Spreicherung der Ergebnisse
    new_cols = {}
    nan_fractions = []
    nan_fraction_0 = calculate_nan_fraction_now(agents_df, 0)
    nan_fractions.append(nan_fraction_0)
    distances_over_time = []
    distances_over_time.append(
        d_e_i_A(agents_df, A, -1)['d'].to_numpy()
    )

    for t in range(t_max):
        source = f"eᵢ({t})"
        target = f"eᵢ({t+1})"
        # IMMER basic_individual_update_e_i durchführen
        agents_df = basic_individual_update_e_i(agents_df, source, target, theta, iota, sigma)
        agents_df = basic_random_social_update_e_i1(agents_df, target, tau) # ODER basic_random_social_update_e_i2
        #agents_df = basic_random_social_update_e_i2(agents_df, target, tau) # ODER basic_random_social_update_e_i1
        agents_df = basic_social_group_update_e_i(agents_df, target, eta)
        
        # Nan-Fraktion berechnen
        nan_fraction = calculate_nan_fraction_now(agents_df, t+1)
        nan_fractions.append(nan_fraction)
        
        # Abstände berechnen
        distances_over_time.append(
            d_e_i_A(agents_df, A, t)['d'].to_numpy()
        )
    
    # Ergebnisse speichern
    all_nan_fractions.append(nan_fractions)
    all_distances_runs.append(distances_over_time)
    distances_df = pd.DataFrame(
        distances_over_time,
        index=[f"t={t}" for t in range(t_max+1)]
    ).T

    print(f"\nDurchlauf {run+1}")
    preview_df(agents_df)
    print(f"\nd(A, eᵢ(t)) für Durchlauf {run+1}:")
    preview_df(distances_df)
    
    # Plot für 
    for comp in range(len(A)):
        plot_change_A(N, agents_df, t_max, A, 
            title=f'Veränderung von Komponente "{comp+1}" von A für die Agenten im Durchlauf {run+1}',
            component=comp
        )

# Plots über alle Durchläufe
plot_nan(all_nan_fractions, t_values, r,
         title=f'Anteil der NaN-Einträge über {r} Läufe mit {N} Agenten an allen Einträgen der eᵢ(t)')

# Weitere Analysen und Plots
plot_rho_e_i_A(all_distances_runs, t_max,
               title=f'Darstellung von ρ(A,eᵢ(t)) im Mittelwert aus {r} Durchgängen')
plot_kappa_o_delta_e_i_A(all_distances_runs, A, 0,
                         title=f'Verteilung der Agenten auf die Zustände von kappa(A,eᵢ(t)) über die Zeit')  # 0 wählt kappa aus
