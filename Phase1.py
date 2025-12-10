"""
In dieser Datei werden die Funktionen zur Zuordnung der Reflexionen r_i gesammelt:
    - assign_r_basic (verwendet in Szenario 1 und 2)
    - assign_r_advanced (verwendet in Szenario 3)
"""

import numpy as np

# zufälliges Zuordnen der rᵢ (Änderungen durch mu und nu beschrieben)
def assign_r_basic(agents_df, A, mu, nu):
    def perturb_vec(vec, x_i):
        new_vec = vec.copy()

        for i in range(len(vec)):
            if np.random.rand() < mu:
                new_vec[i] = np.nan
            elif np.random.rand() < nu:
                # Abweichung gesteckt durch den entsprechenden Teilaspekt von A
                std = A[i]
                deviation = (np.random.rand() - 0.5) * std
                new_vec[i] += deviation
                
        return new_vec

    agents_df['rᵢ'] = [perturb_vec(A, row['xᵢ']) for _, row in agents_df.iterrows()]

    return agents_df

# Zuordnen der rᵢ in Abhängigkeit der Position und der Gruppe (Änderungen durch mu und nu beschrieben)
def assign_r_advanced(agents_df, A, mu, nu):
    def perturb_vec(vec, x_i):
        new_vec = vec.copy()

        # pos_length wird aus der Positon auf dem Gitter berechnet (erste beiden Komponenten von x_i)
        pos_length = np.linalg.norm(x_i[:2])

        # Prüfen ob Gruppen (g) zugeordnet wurden
        has_g = len(x_i) >= 3
        g = x_i[2] if has_g else None

        for i in range(len(vec)):
            if np.random.rand() < mu:
                new_vec[i] = np.nan

            elif np.random.rand() < nu:
                std = A[i]

                if not has_g:
                    # falls keine Gruppen zugeordnet wurden (x_i mit zwei Komponenten)
                    deviation = (np.random.rand() - 0.5) * std * pos_length

                else:
                    # Gitterposition bestimmt die Stärke und die Gruppe die Richtung der Abweichung
                    deviation = (np.random.rand() * ((-1) ** g)) * std * pos_length

                new_vec[i] += deviation

        return new_vec

    agents_df['rᵢ'] = [
        perturb_vec(A, row['xᵢ']) for _, row in agents_df.iterrows()
    ]
    return agents_df
