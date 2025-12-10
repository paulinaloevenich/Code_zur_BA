"""
In dieser Datei befinden sich die zwei Funktionen zur Agenteninitialisierung:
    - create_agents_2d (verwendet in Szenario 1 und 2)
    - create_agents_2d_g (verwendet in Szenario 3)
"""

import pandas as pd
import numpy as np
import math

# Agenten auf einem Gitter (zwei Einträge in x_i)
def create_agents_2d(N):
    grid_size = math.floor(np.sqrt(N)) # number of collumns 
   
    x_i = [] # list for the positions
    
    for i in range(N):
        x = i % grid_size # position - collumn
        y = i // grid_size # position - row
        x_i.append(np.array([x,y]))
    
    return pd.DataFrame({
       'i': range(N), #agentnummer from 1 to n 
       'xᵢ': x_i #sorted 2D-position for every agent
    }).set_index('i')

# Agenten auf einem Gitter und Zuordnung auf die Gruppen (drei Einträge in x_i)
def create_agents_2d_g(N, g_max):
    grid_size = math.floor(np.sqrt(N)) # number of columns
    x_i = []  # list for positions + group info

    for i in range(N):
        x = i % grid_size
        y = i // grid_size
        # Gruppe berechnen proportional zur Position von i
        gruppe = int(i * g_max / N) + 1  # +1, damit Gruppen von 1 bis g_max nummeriert werden
        x_i.append(np.array([x, y, gruppe]))

    return pd.DataFrame({
        'i': range(N),
        'xᵢ': x_i
    }).set_index('i')
