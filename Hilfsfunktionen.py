"""
Diese Datei enthält den Code für Funktion, die bei unterschiedlichen Berechungen helfen
"""

import numpy as np
import math
import pandas as pd

# Abstand d
def d(a, b):
    if len(a) != len(b):
        raise ValueError("Vektoren sind nicht gleich lang")
    
    a = np.array(a, dtype=float) 
    b = np.array(b, dtype=float) 

    missing_a = np.isnan(a)
    missing_b = np.isnan(b)

    kappa = np.sum(np.logical_xor(missing_a, missing_b))
    delta = abs(np.sum(missing_a) - np.sum(missing_b))

    mask = ~missing_a & ~missing_b 
    if np.any(mask):
        rho = math.sqrt(np.sum((a[mask] - b[mask])**2))
    else:
        rho = float('nan')

    return kappa, delta, rho

# Berechnet d(A, e_i) für alle Agenten und gibt einen DataFrame zurück.
def d_e_i_A(agents_df, A, t):
    # intern um 1 verschieben:
    t_adjusted = t + 1
    
    col_name = f"eᵢ({t_adjusted})"
    if col_name not in agents_df.columns:
        raise ValueError(f"Spalte '{col_name}' existiert nicht in agents_df")

    distances = [d(A, agents_df.loc[i, col_name]) for i in range(len(agents_df))]
    return pd.DataFrame({'d': distances})

# Anteil von NaN-Einträgen in der aktuellen eᵢ(t)-Spalte
def calculate_nan_fraction_now(df, t):
    col = f"eᵢ({t})"
    
    if col not in df.columns:
        return np.nan  # Sicherheit, falls Spalte noch nicht existiert

    total = 0
    nan_count = 0
    
    for entry in df[col]:
        if isinstance(entry, (list, np.ndarray)):
            arr = np.asarray(entry, dtype=float)
            total += arr.size
            nan_count += np.isnan(arr).sum()
    
    return nan_count / total if total > 0 else np.nan

# Anzeige von Dataframes 
def preview_df(df):

    # Anzeigeoptionen
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_colwidth", None)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")

    # Funktion zum Runden innerhalb von Listen / Arrays
    def round_nested(x):
        if isinstance(x, (list, tuple, np.ndarray)):
            return [round(float(v), 3) if pd.notna(v) else np.nan for v in x]
        return round(float(x), 3) if isinstance(x, (int, float)) else x

    # Nur für die Anzeige runden (DataFrame bleibt unverändert)
    df_rounded = df.map(round_nested)

    # Erste 3 + letzte 2 Spalten
    if df.shape[1] > 6:
        cols = list(df.columns[:4]) + list(df.columns[-2:])
    else:
        cols = df.columns

    # Erste 3 + letzte 3 Zeilen
    if df.shape[0] > 6:
        rows = pd.concat([df_rounded.head(3), df_rounded.tail(3)])
    else:
        rows = df_rounded

    print(rows[cols])