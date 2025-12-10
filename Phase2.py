"""
In dieser Datei werden verschiedene Varianten gesammelt, wie die Agenten ihrer Erinnerung e_i(t) 
in Abhängigkeit von t entwickeln.
    - initialize_e_i und basic_individual_update_e_i (werden immer verwendet)
    - basic_random_social_update_e_i1 (Szenario 2 und 3)
    - basic_random_social_update_e_i2 (Szenario 2)
    - basic_social_goup_update_e_i (Szenario 3)
"""

import numpy as np

# Kopieren der r_i für e_i(0)
def initialize_e_i(agents_df): 
    agents_df['eᵢ(0)'] = agents_df['rᵢ'].apply(lambda w: np.copy(w))
    return agents_df

# Individuelles mit Vergessen (theta) und Unsicherheit (iota und sigma)
def basic_individual_update_e_i(agents_df, source_col, target_col, theta, iota, sigma):
    new_e = []

    for e_i in agents_df[source_col]:
        vals = []
        for val in e_i:
            if np.isnan(val):
                vals.append(np.nan)
            elif np.random.rand() < theta:
                vals.append(np.nan)
            elif np.random.rand() < iota:
                vals.append(round(np.random.normal(val, sigma), 4))
            else:
                vals.append(round(val, 4))
        new_e.append(np.array(vals, float))

    agents_df[target_col] = new_e
    return agents_df

# zufälliges soziales Update mit einseitiger Beeinflussung (in Abhängigkeit von tau)
def basic_random_social_update_e_i1(agents_df, target, tau):
    n_agents = len(agents_df)
    
    # Paare bilden und aktualisieren
    partner_indices = np.random.randint(0, n_agents, n_agents)
    new_e = []

    for idx, e_i in enumerate(agents_df[target]):
        partner_e = agents_df.loc[partner_indices[idx], target]
        updated_vals = []

        for val_self, val_partner in zip(e_i, partner_e):
            if np.isnan(val_self):
                if not np.isnan(val_partner) and np.random.rand() < tau:
                    updated_vals.append(val_partner)
                else:
                    updated_vals.append(np.nan)
            else:
                if not np.isnan(val_partner):
                    updated_vals.append(round((1 - tau*0.5) * val_self + tau*0.5 * val_partner, 4))
                else:
                    updated_vals.append(val_self)

        new_e.append(np.array(updated_vals, float))

    agents_df[target] = new_e
    return agents_df

# zufälliges soziales Update mit gegenseitiger Beeinflussung (in Abhängigkeit von tau)
def basic_random_social_update_e_i2(agents_df, target, tau):
    n_agents = len(agents_df)
    new_e = [None] * n_agents

    # zufällige Permutation der Indizes
    shuffled_indices = np.random.permutation(n_agents)

    # Paare bilden und aktualisieren
    for i in range(0, n_agents - 1, 2):
        idx1 = shuffled_indices[i]
        idx2 = shuffled_indices[i + 1]
        e1 = agents_df[target][idx1]
        e2 = agents_df[target][idx2]
    
        updated_e1 = []
        updated_e2 = []
    
        for val1, val2 in zip(e1, e2):
            if np.isnan(val1) and np.isnan(val2):
                updated_e1.append(np.nan)
                updated_e2.append(np.nan)
            elif np.isnan(val1):
                if np.random.rand() < tau:
                    updated_e1.append(val2)
                else:
                    updated_e1.append(np.nan)
                updated_e2.append(val2)
            elif np.isnan(val2):
                if np.random.rand() < tau:
                    updated_e2.append(val1)
                else:
                    updated_e2.append(np.nan)
                updated_e1.append(val1)
            else:
                updated_e1.append(round((1 - tau*0.5) * val1 + tau*0.5 * val2, 4))
                updated_e2.append(round((1 - tau*0.5) * val2 + tau*0.5 * val1, 4))
    
        new_e[idx1] = np.array(updated_e1, float)
        new_e[idx2] = np.array(updated_e2, float)

    # Falls ungerade Anzahl von Agenten, letzter behält seine alten Werte
    if n_agents % 2 == 1:
        last_idx = shuffled_indices[-1]
        new_e[last_idx] = agents_df[target][last_idx]

    agents_df[target] = new_e
    return agents_df

# Gruppenupdate in Abhängigkeit von eta
def basic_social_group_update_e_i(agents_df, target, eta):
    # Ausgangsliste (eᵢ(t+1)) holen
    current_e = agents_df[target].to_list()
    # Prüfen, ob xᵢ mindestens 3 Elemente hat
    if agents_df["xᵢ"].apply(len).min() < 3:
        # Weniger als 3 Elemente → keine Änderung, df unverändert zurückgeben
        return agents_df
    # Gruppenzugehörigkeit aus der ditten Komponente von xᵢ
    group_ids = agents_df["xᵢ"].apply(lambda x: x[2])
    unique_groups = group_ids.unique()
    # Neue eᵢ-Liste, die später df-Spalte ersetzt
    new_e = current_e.copy()

    # Durch alle Gruppen iterieren
    for group in unique_groups:
        group_idx = agents_df.index[group_ids == group].to_list()
        # Update in Abhängigkeit von eta
        if np.random.rand() >= eta:
            continue

        # aktuelle eᵢ dieser Gruppe extrahieren
        group_values = [current_e[i] for i in group_idx]
        d = len(group_values[0])
        updated_group_e = []

        # Für jede Komponente einzeln
        for k in range(d):
            component_vals = [vec[k] for vec in group_values]

            # auf NaN-Einträge prüfen
            if all(np.isnan(v) for v in component_vals):
                new_val = np.nan
            else:
                # Mittelwert über reelle Werte
                real_vals = [v for v in component_vals if not np.isnan(v)]
                new_val = float(np.mean(real_vals))

            updated_group_e.append(new_val)

        # Ergebnis auf alle Agenten der Gruppe anwenden
        for i in group_idx:
            new_e[i] = np.array(updated_group_e, float)

    agents_df[target] = new_e
    return agents_df
